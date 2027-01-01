"""Launch UniMate Studio inside Google Colab or locally with optional tunneling.

Supported tunnel providers:
  - gradio      (uses gradio.networking.setup_tunnel -> *.gradio.live)
  - ngrok       (uses pyngrok with NGROK_AUTHTOKEN env var)
  - cloudflared (uses cloudflared quick tunnel -> *.trycloudflare.com)
  - localtunnel (uses npx localtunnel -> *.loca.lt)
  - none        (bind locally only)
"""

from __future__ import annotations

import argparse
import inspect
import os
import platform
import re
import secrets
import shutil
import stat
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _ensure_sys_path() -> None:
    root_str = str(PROJECT_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def _wait_for_server(port: int, timeout_s: float = 30.0) -> bool:
    url = f"http://127.0.0.1:{port}/api/health"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.35)
    return False


def _start_gradio_tunnel(port: int) -> str:
    try:
        from gradio import networking  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "gradio is not installed. Run: pip install -r backend/requirements-colab.txt"
        ) from exc

    fn = getattr(networking, "setup_tunnel", None)
    if not callable(fn):
        raise RuntimeError("Installed gradio version does not expose networking.setup_tunnel.")

    sig = inspect.signature(fn)
    params = list(sig.parameters.keys())
    share_token = secrets.token_urlsafe(32)
    kwargs: dict[str, object] = {}

    if "local_host" in params:
        kwargs["local_host"] = "127.0.0.1"
    if "local_port" in params:
        kwargs["local_port"] = port
    if "share_token" in params:
        kwargs["share_token"] = share_token
    if "share_server_address" in params:
        kwargs["share_server_address"] = None
    if "share_server_tls_certificate" in params:
        kwargs["share_server_tls_certificate"] = None

    tunnel_url = fn(**kwargs)
    return str(tunnel_url)


def _ensure_cloudflared() -> str:
    """Locate cloudflared on PATH or auto-download the official Linux binary (for Colab)."""
    existing = shutil.which("cloudflared")
    if existing:
        return existing

    if not sys.platform.startswith("linux"):
        raise RuntimeError(
            "cloudflared binary not found on PATH. Install it (e.g. `brew install cloudflared`) "
            "or choose another tunnel provider."
        )

    machine = platform.machine().lower()
    if machine in {"x86_64", "amd64"}:
        arch = "amd64"
    elif machine in {"aarch64", "arm64"}:
        arch = "arm64"
    else:
        raise RuntimeError(f"Unsupported Linux architecture '{machine}' for cloudflared auto-install.")

    url = f"https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-{arch}"
    target = Path("/usr/local/bin/cloudflared")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        test_write = target.parent / ".cloudflared_write_test"
        test_write.touch()
        test_write.unlink()
    except OSError:
        target = Path.home() / ".local" / "bin" / "cloudflared"
        target.parent.mkdir(parents=True, exist_ok=True)

    print(f"[tunnel] cloudflared not found — downloading official binary to {target} ...", flush=True)
    tmp_target = target.with_suffix(".tmp")
    try:
        urllib.request.urlretrieve(url, tmp_target)
        tmp_target.chmod(tmp_target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        tmp_target.replace(target)
    except Exception as exc:
        if tmp_target.exists():
            tmp_target.unlink()
        raise RuntimeError(f"Failed to download cloudflared from {url}: {exc}") from exc

    return str(target)


def _start_ngrok_tunnel(port: int) -> str:
    try:
        from pyngrok import ngrok  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "pyngrok is not installed. Run: pip install pyngrok"
        ) from exc

    token = os.getenv("NGROK_AUTHTOKEN", "").strip()
    if token:
        ngrok.set_auth_token(token)

    public_tunnel = ngrok.connect(addr=port, proto="http")
    return str(public_tunnel.public_url)


def _drain_stream(stream) -> None:
    try:
        for _ in stream:
            pass
    except Exception:
        pass


def _start_subprocess_tunnel(cmd: list[str], url_regex: str) -> tuple[str, subprocess.Popen[str]]:
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    pattern = re.compile(url_regex)
    assert proc.stdout is not None
    deadline = time.monotonic() + 35.0
    recent_lines: list[str] = []
    for line in proc.stdout:
        cleaned = line.rstrip()
        recent_lines.append(cleaned)
        if len(recent_lines) > 20:
            recent_lines.pop(0)
        print(f"[tunnel] {cleaned}", flush=True)
        match = pattern.search(cleaned)
        if match:
            # Keep draining stdout in background so the OS pipe buffer never stalls the tunnel
            threading.Thread(
                target=_drain_stream,
                args=(proc.stdout,),
                name="unimate-tunnel-drain",
                daemon=True,
            ).start()
            return match.group(0), proc
        if time.monotonic() > deadline:
            break
    proc.terminate()
    tail = "\n".join(recent_lines[-8:])
    raise RuntimeError(f"Timed out waiting for tunnel URL from: {' '.join(cmd)}\n{tail}")


def launch(args: argparse.Namespace) -> None:
    _ensure_sys_path()

    os.environ["UNIMATE_MODE"] = args.mode
    os.environ["UNIMATE_PRECISION"] = args.precision
    if args.weights_dir:
        os.environ["UNIMATE_WEIGHTS_DIR"] = str(Path(args.weights_dir).resolve())
    if args.repo_dir:
        os.environ["UNIMATE_REPO_DIR"] = str(Path(args.repo_dir).resolve())
    os.environ["HOST"] = args.host
    os.environ["PORT"] = str(args.port)

    import uvicorn
    from backend.config import Settings
    from backend.main import create_app

    settings = Settings.from_env()
    if not (settings.static_dist_dir / "index.html").exists():
        print(
            "[warn] frontend/dist/index.html not found. Build the UI with:\n"
            "       npm install --prefix frontend && npm run build --prefix frontend",
            flush=True,
        )

    app = create_app(settings)
    config = uvicorn.Config(app, host=args.host, port=args.port, log_level="info")
    server = uvicorn.Server(config)

    server_thread = threading.Thread(target=server.run, name="unimate-uvicorn", daemon=True)
    server_thread.start()

    if not _wait_for_server(args.port):
        raise RuntimeError(f"Backend did not become healthy on port {args.port}.")

    print(
        f"\nUniMate Studio running locally at: http://127.0.0.1:{args.port} "
        f"(mode={settings.mode}, precision={settings.precision})",
        flush=True,
    )

    tunnel_proc: subprocess.Popen[str] | None = None
    public_url: str | None = None

    try:
        if args.tunnel == "gradio":
            public_url = _start_gradio_tunnel(args.port)
        elif args.tunnel == "ngrok":
            public_url = _start_ngrok_tunnel(args.port)
        elif args.tunnel == "cloudflared":
            cloudflared_bin = _ensure_cloudflared()
            public_url, tunnel_proc = _start_subprocess_tunnel(
                [cloudflared_bin, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{args.port}"],
                r"https://[a-zA-Z0-9-]+\.trycloudflare\.com",
            )
        elif args.tunnel == "localtunnel":
            if shutil.which("npx") is None:
                raise RuntimeError("npx (Node.js) is required for localtunnel.")
            public_url, tunnel_proc = _start_subprocess_tunnel(
                ["npx", "--yes", "localtunnel", "--port", str(args.port)],
                r"https://[a-zA-Z0-9-]+\.loca\.lt",
            )

        if public_url:
            print(f"\n>>> Public UniMate Studio URL: {public_url}\n", flush=True)

        print("Press Ctrl+C (or stop the Colab cell) to shut down.", flush=True)
        while server_thread.is_alive():
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nShutting down UniMate Studio...", flush=True)
    finally:
        server.should_exit = True
        if tunnel_proc is not None and tunnel_proc.poll() is None:
            tunnel_proc.terminate()
        server_thread.join(timeout=5.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch UniMate Studio backend and tunnel.")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument(
        "--mode",
        choices=["auto", "mock", "real"],
        default="auto",
        help="Inference mode: auto, mock, or real (default: auto)",
    )
    parser.add_argument(
        "--precision",
        choices=["auto", "bf16", "fp16", "fp32"],
        default="auto",
        help="Precision for CUDA inference (default: auto)",
    )
    parser.add_argument(
        "--tunnel",
        choices=["gradio", "ngrok", "cloudflared", "localtunnel", "none"],
        default="gradio",
        help="Tunnel provider for public Colab access (default: gradio)",
    )
    parser.add_argument("--weights-dir", default="", help="Path to UniMate checkpoint directory")
    parser.add_argument("--repo-dir", default="", help="Path to cloned Friedrich-M/UniMate repo")
    return parser.parse_args()


if __name__ == "__main__":
    launch(parse_args())
