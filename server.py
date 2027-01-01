"""UniMate UI server — Python stdlib only (no Gradio/Streamlit overhead).

    python server.py            # local:  http://localhost:8000
    import server; server.colab()   # Colab: opens the UI in an output iframe

Plug your model in by replacing `generate_motion` (or assigning server.generate_motion = fn).
It must return joint positions shaped [T][22][3] (metres, Y-up, facing +Z, SMPL/HumanML3D order).
numpy arrays / torch tensors (.cpu()) are accepted.
"""
import json
import math
import os
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.abspath(__file__))

MODELS = [
    {"id": "unimate-2.5-fast", "label": "UniMate 2.5 Fast", "hint": "T4 · fp16"},
    {"id": "unimate-2.5", "label": "UniMate 2.5", "hint": "quality"},
]
RIGS = [
    {"id": "humanoid", "label": "Humanoid", "hint": "SMPL 22"},
    {"id": "mixamo", "label": "Mixamo", "hint": "65 bones"},
]

PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
REST = [(0, .95, 0), (.09, .88, 0), (-.09, .88, 0), (0, 1.05, 0), (.1, .5, 0), (-.1, .5, 0), (0, 1.18, 0),
        (.1, .08, -.02), (-.1, .08, -.02), (0, 1.3, 0), (.1, .02, .1), (-.1, .02, .1), (0, 1.48, 0),
        (.07, 1.42, 0), (-.07, 1.42, 0), (0, 1.62, 0), (.18, 1.42, 0), (-.18, 1.42, 0),
        (.2, 1.15, 0), (-.2, 1.15, 0), (.21, .9, .02), (-.21, .9, .02)]


# ─────────────────────────── model hook ───────────────────────────
def generate_motion(prompt, model="unimate-2.5-fast", rig="humanoid", frames=60, fps=20):
    """Replace with real UniMate inference, e.g.
        with torch.inference_mode(), torch.autocast('cuda', torch.float16):
            return net.sample(prompt, frames)      # (T, 22, 3)
    """
    return demo_motion(prompt, frames)


# ─────────────────── procedural placeholder (FK) ───────────────────
def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return ((1, 0, 0), (0, c, -s), (0, s, c))


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return ((c, -s, 0), (s, c, 0), (0, 0, 1))


def _mm(A, B):
    return tuple(tuple(sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)) for i in range(3))


def _mv(A, v):
    return tuple(sum(A[i][k] * v[k] for k in range(3)) for i in range(3))


OFF = [REST[i] if p < 0 else tuple(REST[i][k] - REST[p][k] for k in range(3)) for i, p in enumerate(PARENTS)]


def _fk(root, rot):
    R, P = [None] * 22, [None] * 22
    for i, p in enumerate(PARENTS):
        rx, rz = rot.get(i, (0, 0))
        L = _mm(_rz(rz), _rx(rx))
        if p < 0:
            R[i], P[i] = L, root
        else:
            R[i] = _mm(R[p], L)
            o = _mv(R[p], OFF[i])
            P[i] = (P[p][0] + o[0], P[p][1] + o[1], P[p][2] + o[2])
    return P


def _pose(kind, f, n):
    sin, cos, pi = math.sin, math.cos, math.pi
    if kind in ("walk", "run"):
        run = kind == "run"
        p = 2 * pi * f / (n / (3 if run else 2))
        s, A = sin(p), (0.8 if run else 0.45)
        rot = {1: (-A * s, 0), 2: (A * s, 0),
               4: (0.15 + (1.3 if run else .6) * max(0, sin(p + 1.2)), 0),
               5: (0.15 + (1.3 if run else .6) * max(0, sin(p + 1.2 + pi)), 0),
               3: (0.2 if run else 0.03, 0),
               16: ((.7 if run else .35) * s, .08), 17: (-(.7 if run else .35) * s, -.08),
               18: (-1.3 if run else -.25, 0), 19: (-1.3 if run else -.25, 0)}
        z = -0.9 + (2.2 if run else 1.6) * f / n
        return (0, .95 + (.05 if run else .025) * cos(2 * p), z), rot
    if kind == "wave":
        p = 2 * pi * f / n
        rot = {17: (0, -2.5), 19: (0, -.3 - .45 * sin(3 * p)), 16: (0, .08), 18: (-.1, 0), 12: (0, .08 * sin(p))}
        return (.02 * sin(p), .95, 0), rot
    if kind == "jump":
        u = (f % (n // 2)) / (n // 2)
        c = sin(pi * u / .3) if u < .3 else (.7 * sin(pi * (u - .7) / .3) if u >= .7 else 0)
        a = sin(pi * (u - .3) / .4) if .3 <= u < .7 else 0
        rot = {1: (-.9 * c, .04), 2: (-.9 * c, -.04), 4: (1.6 * c, 0), 5: (1.6 * c, 0),
               7: (-.7 * c, 0), 8: (-.7 * c, 0), 3: (.35 * c, 0),
               16: (.6 * c - 2.6 * a, .1), 17: (.6 * c - 2.6 * a, -.1), 18: (-.3, 0), 19: (-.3, 0)}
        return (0, .95 - .24 * c + .45 * a, 0), rot
    # idle / dance
    p = 2 * pi * f / n * 2
    s = sin(p)
    rot = {3: (0, -.08 * s), 9: (.05 * sin(2 * p), 0), 12: (.1 * sin(2 * p), 0),
           16: (.3 * s, .35 + .25 * sin(2 * p)), 17: (-.3 * s, -.35 - .25 * sin(2 * p)),
           18: (-.6, 0), 19: (-.6, 0),
           1: (-.2 * max(0, s), 0), 4: (.4 * max(0, s), 0), 2: (-.2 * max(0, -s), 0), 5: (.4 * max(0, -s), 0)}
    return (.06 * s, .95 + .02 * cos(2 * p), 0), rot


def demo_motion(prompt, frames=60):
    t = prompt.lower()
    kind = next((k for k, words in (("wave", ("wave", "hello", "greet", "hi ")), ("run", ("run", "jog", "sprint")),
                                    ("walk", ("walk", "step", "stroll")), ("jump", ("jump", "hop", "leap")))
                 if any(w in t for w in words)), "dance")
    seq = [_fk(*_pose(kind, f, frames)) for f in range(frames)]
    dy = .02 - min(j[1] for fr in seq for j in (fr[7], fr[8], fr[10], fr[11]))
    return [[(x, y + dy, z) for x, y, z in fr] for fr in seq]


# ─────────────────────────── progress state ───────────────────────────
_prog_lock = threading.Lock()
_prog = {"active": False, "stage": "", "pct": 0.0, "eta": None, "t0": 0.0, "last_duration": None, "error": None}


def set_progress(stage, pct=None, eta=None):
    """Report live generation stage/progress (0..100) to the UI polling /api/progress."""
    with _prog_lock:
        _prog["stage"] = str(stage)
        if pct is not None:
            _prog["pct"] = float(pct)
        if eta is not None:
            _prog["eta"] = float(eta)


def get_progress():
    with _prog_lock:
        now = time.perf_counter()
        elapsed = (now - _prog["t0"]) if _prog["active"] and _prog["t0"] else 0.0
        est = _prog["last_duration"] or (15.0 if DEVICE and DEVICE != "CPU" else 0.8)
        eta = _prog["eta"]
        if eta is None and _prog["active"]:
            eta = max(0.0, est - elapsed)
        return {
            "active": _prog["active"],
            "stage": _prog["stage"],
            "pct": _prog["pct"],
            "elapsed": round(elapsed, 2),
            "eta": round(eta, 2) if eta is not None else None,
            "error": _prog["error"],
        }


# ─────────────────────────── HTTP ───────────────────────────
def _device():
    try:
        import torch
        return torch.cuda.get_device_name(0).replace("NVIDIA ", "").split()[0] if torch.cuda.is_available() else "CPU"
    except Exception:
        return ""


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=ROOT, **k)

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        data = json.dumps(obj, separators=(",", ":")).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        p = self.path.split("?", 1)[0].rstrip("/")
        if p.endswith("/api/health"):
            with _prog_lock:
                est = _prog["last_duration"] or (15.0 if DEVICE and DEVICE != "CPU" else 0.8)
            return self._json({"ok": True, "device": DEVICE, "models": MODELS, "rigs": RIGS, "estimated_seconds": round(est, 2)})
        if p.endswith("/api/progress"):
            return self._json(get_progress())
        return super().do_GET()

    def do_POST(self):
        if not self.path.split("?", 1)[0].rstrip("/").endswith("/api/generate"):
            return self.send_error(404)
        t0 = time.perf_counter()
        with _prog_lock:
            _prog.update(active=True, stage="Preparing prompt…", pct=6.0, eta=None, t0=t0, error=None)
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            fps, frames = int(req.get("fps", 30)), int(req.get("frames", 60))
            set_progress("Generating 3D motion…", 20.0)
            out = generate_motion(req.get("prompt", ""), req.get("model"), req.get("rig"), frames=frames, fps=fps)
            set_progress("Formatting joint data…", 94.0, eta=0.3)
            parents = PARENTS
            if isinstance(out, dict):
                parents = list(out.get("parents", PARENTS))
                fps = int(out.get("fps", fps))
                out = out["joints"]
            if hasattr(out, "tolist"):
                out = out.tolist()
            joints = [[[round(float(v), 4) for v in j] for j in fr] for fr in out]
            dur = time.perf_counter() - t0
            with _prog_lock:
                _prog.update(active=False, stage="Done", pct=100.0, eta=0.0, last_duration=dur)
            self._json({"fps": fps, "frames": len(joints), "parents": parents, "joints": joints, "duration": round(dur, 2)})
        except ValueError as e:
            msg = str(e)
            with _prog_lock:
                _prog.update(active=False, stage="", pct=0.0, eta=None, error=msg)
            self._json({"error": msg}, 400)
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            with _prog_lock:
                _prog.update(active=False, stage="", pct=0.0, eta=None, error=msg)
            self._json({"error": msg}, 500)


DEVICE = _device()


def serve(port=8000, background=False):
    httpd = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    if background:
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        return httpd
    print(f"UniMate UI → http://localhost:{port}")
    httpd.serve_forever()


def colab(port=8000, height=760, window=False):
    """Start in background and show the UI via Cloudflare Quick Tunnel (reliable in Colab)."""
    return colab_tunnel(port=port)


def colab_tunnel(port=8000, timeout=30):
    """Start server + Cloudflare Quick Tunnel (trycloudflare.com) and print a clickable URL."""
    import re
    import shutil
    import subprocess
    import time
    import urllib.request

    httpd = serve(port, background=True)
    # Wait until local server responds
    for _ in range(20):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1)
            break
        except Exception:
            time.sleep(0.25)

    cf = shutil.which("cloudflared") or "/usr/local/bin/cloudflared"
    if not os.path.exists(cf):
        print("Downloading cloudflared...")
        urllib.request.urlretrieve(
            "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
            cf,
        )
        os.chmod(cf, 0o755)

    proc = subprocess.Popen(
        [cf, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    url = None
    t0 = time.time()
    while time.time() - t0 < timeout:
        line = proc.stdout.readline()
        if not line:
            break
        m = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", line)
        if m:
            url = m.group(0)
            break

    if url:
        # Keep draining stdout in background so cloudflared never stalls on a full pipe
        def _drain():
            for _ in proc.stdout:
                pass
        threading.Thread(target=_drain, daemon=True).start()
        print(f"\n✅ UnimateUI is LIVE:\n   {url}\n")
        try:
            from IPython.display import HTML, display
            display(HTML(
                f'<div style="padding:12px 16px;border-radius:12px;background:#0e1318;border:1px solid #2b3540;display:inline-block">'
                f'<b style="color:#e8edf2">UnimateUI is live:</b> '
                f'<a href="{url}" target="_blank" style="color:#86d6ff;font-size:15px;font-weight:600">{url}</a></div>'
            ))
        except Exception:
            pass
    else:
        print("⚠️ Could not get trycloudflare URL. Trying Google Colab proxyPort...")
        try:
            from google.colab.output import eval_js
            url = eval_js(f"google.colab.kernel.proxyPort({port})")
            print(f"\n✅ UnimateUI (Colab proxy):\n   {url}\n")
        except Exception as e:
            print(f"Fallback failed: {e}")
    return httpd, proc, url


if __name__ == "__main__":
    serve(int(os.environ.get("PORT", 8000)))
