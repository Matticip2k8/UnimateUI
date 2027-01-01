"""Real UniMate inference engine wrapper with lazy loading, fp16/bf16, and VRAM hygiene."""

from __future__ import annotations

import importlib
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from backend.config import Settings
from backend.gpu_monitor import purge_vram, resolve_precision
from backend.inference.base import (
    CancellationToken,
    CudaOOMError,
    InferenceEngine,
    JobCancelledError,
    MissingDependencyError,
    ProgressCallback,
    WeightsNotFoundError,
)
from backend.rig.adapter import RigAdapter, slugify_prompt, wxyz_to_xyzw
from backend.rig.presets import MODEL_BY_ID
from backend.schemas import GenerateRequest, MotionPayload


def _try_import_torch():
    try:
        import torch  # type: ignore[import-not-found]

        return torch
    except ImportError:
        return None


class RealUniMateEngine(InferenceEngine):
    """Wraps upstream Friedrich-M/UniMate inference with Colab GPU memory controls."""

    mode = "real"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._active_model_id: str | None = None
        self._loaded_model: Any = None

    @property
    def active_model_id(self) -> str | None:
        return self._active_model_id

    def is_ready(self, model_id: str | None = None) -> bool:
        """Check whether torch, UniMate package, and at least one checkpoint exist."""
        torch = _try_import_torch()
        if torch is None:
            return False
        if not self._has_unimate_module():
            return False
        if model_id is not None:
            return self._resolve_checkpoint_dir(model_id).exists()
        return any(self._resolve_checkpoint_dir(mid).exists() for mid in MODEL_BY_ID)

    def _has_unimate_module(self) -> bool:
        repo_str = str(self._settings.repo_dir)
        if self._settings.repo_dir.exists() and repo_str not in sys.path:
            sys.path.insert(0, repo_str)
        try:
            importlib.import_module("unimate.inference.sample")
            return True
        except Exception:
            return (self._settings.repo_dir / "unimate" / "inference" / "sample.py").exists()

    def _resolve_checkpoint_dir(self, model_id: str) -> Path:
        return self._settings.weights_dir / model_id

    def _ensure_dependencies(self, model_id: str) -> Path:
        torch = _try_import_torch()
        if torch is None:
            raise MissingDependencyError(
                "PyTorch is not installed in this Python environment.",
                recovery_hints=[
                    "Switch UNIMATE_MODE=mock to preview the UI without a GPU.",
                    "In Google Colab, install PyTorch and run backend/requirements-colab.txt.",
                ],
            )

        if not self._has_unimate_module():
            raise MissingDependencyError(
                f"Upstream UniMate repository not found at '{self._settings.repo_dir}'.",
                recovery_hints=[
                    "Clone https://github.com/Friedrich-M/UniMate and set UNIMATE_REPO_DIR.",
                    "Or set UNIMATE_MODE=mock for procedural preview mode.",
                ],
            )

        ckpt_dir = self._resolve_checkpoint_dir(model_id)
        if not ckpt_dir.exists():
            if self._settings.auto_download and model_id in MODEL_BY_ID:
                self._download_checkpoint(model_id)
            else:
                raise WeightsNotFoundError(
                    f"Checkpoint directory '{ckpt_dir}' was not found for model '{model_id}'.",
                    recovery_hints=[
                        f"Download Linzhan/UniMate '{model_id}' into UNIMATE_WEIGHTS_DIR.",
                        "Or enable UNIMATE_AUTO_DOWNLOAD=true with huggingface_hub installed.",
                        "Or set UNIMATE_MODE=mock to test without downloading weights.",
                    ],
                )
        return ckpt_dir

    def _download_checkpoint(self, model_id: str) -> None:
        spec = MODEL_BY_ID[model_id]
        try:
            from huggingface_hub import snapshot_download  # type: ignore[import-not-found]
        except ImportError as exc:
            raise MissingDependencyError(
                "huggingface_hub is required for UNIMATE_AUTO_DOWNLOAD=true.",
                recovery_hints=["Install huggingface_hub or download checkpoints manually."],
            ) from exc

        self._settings.weights_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=spec.hf_repo,
            local_dir=str(self._settings.weights_dir),
            allow_patterns=[
                "config.json",
                f"{model_id}/*.json",
                f"{model_id}/*.npy",
                spec.checkpoint_relpath,
            ],
        )

    def unload(self) -> None:
        if self._loaded_model is not None:
            del self._loaded_model
            self._loaded_model = None
        self._active_model_id = None
        purge_vram()

    def generate(
        self,
        request: GenerateRequest,
        cancel_token: CancellationToken,
        on_progress: ProgressCallback | None = None,
    ) -> MotionPayload:
        meta = request.skeleton_metadata
        RigAdapter.validate_skeleton(meta)

        if self._active_model_id is not None and self._active_model_id != request.model_id:
            self.unload()

        if on_progress is not None:
            on_progress(0.08, "Checking UniMate environment")
        ckpt_dir = self._ensure_dependencies(request.model_id)
        cancel_token.raise_if_cancelled()

        torch = _try_import_torch()
        precision = resolve_precision(self._settings.precision)
        use_cuda = torch is not None and torch.cuda.is_available()

        if on_progress is not None:
            on_progress(0.18, "Preparing skeleton conditioning")

        cond = RigAdapter.build_unimate_cond(meta)
        cond_entry = next(iter(cond.values()))
        bfs_joint_names: list[str] = list(cond_entry["joint_names"])
        self._active_model_id = request.model_id

        try:
            with tempfile.TemporaryDirectory(prefix="unimate_job_") as tmp_dir_str:
                tmp_dir = Path(tmp_dir_str)
                asset_dir = tmp_dir / "asset"
                out_dir = tmp_dir / "out"
                asset_dir.mkdir(parents=True, exist_ok=True)
                out_dir.mkdir(parents=True, exist_ok=True)

                # Write single-entry cond.npy `{object_type: entry}` directly from skeleton_metadata
                np.save(asset_dir / "cond.npy", cond, allow_pickle=True)

                if on_progress is not None:
                    on_progress(0.32, f"Running UniMate ({precision})")

                payload = self._run_via_python_or_subprocess(
                    torch=torch,
                    use_cuda=use_cuda,
                    precision=precision,
                    ckpt_dir=ckpt_dir,
                    asset_dir=asset_dir,
                    out_dir=out_dir,
                    bfs_joint_names=bfs_joint_names,
                    request=request,
                    cancel_token=cancel_token,
                    on_progress=on_progress,
                )
                return payload
        except JobCancelledError:
            purge_vram()
            raise
        except Exception as exc:
            msg = str(exc)
            if "out of memory" in msg.lower() or type(exc).__name__ == "OutOfMemoryError":
                self.unload()
                raise CudaOOMError(
                    "GPU ran out of memory while running UniMate inference.",
                    recovery_hints=[
                        "Switch UNIMATE_PRECISION to fp16 or bf16.",
                        "Click Clear VRAM in the GPU status popover.",
                        "Reduce frame count to 60 or choose a 48M v2 checkpoint.",
                    ],
                ) from exc
            if isinstance(exc, (MissingDependencyError, WeightsNotFoundError, CudaOOMError)):
                raise
            raise RuntimeError(f"UniMate inference failed: {msg}") from exc
        finally:
            purge_vram()

    def _run_via_python_or_subprocess(
        self,
        *,
        torch: Any,
        use_cuda: bool,
        precision: str,
        ckpt_dir: Path,
        asset_dir: Path,
        out_dir: Path,
        bfs_joint_names: list[str],
        request: GenerateRequest,
        cancel_token: CancellationToken,
        on_progress: ProgressCallback | None,
    ) -> MotionPayload:
        # Attempt direct Python hook first if upstream module exposes generate_motion/sample_motion
        sample_mod = None
        try:
            sample_mod = importlib.import_module("unimate.inference.sample")
        except Exception:
            sample_mod = None

        direct_fn = getattr(sample_mod, "sample_motion", None) if sample_mod is not None else None
        if callable(direct_fn) and torch is not None:
            dtype = torch.float32
            if use_cuda and precision == "bf16":
                dtype = torch.bfloat16
            elif use_cuda and precision == "fp16":
                dtype = torch.float16
            with torch.inference_mode():
                ctx = (
                    torch.autocast(device_type="cuda", dtype=dtype)
                    if use_cuda and dtype != torch.float32
                    else torch.no_grad()
                )
                with ctx:
                    cancel_token.raise_if_cancelled()
                    raw_out = direct_fn(
                        exp_dir=str(ckpt_dir),
                        asset=str(asset_dir),
                        prompt=request.prompt,
                        num_frames=request.rig_config.num_frames,
                        output_dir=str(out_dir),
                    )
            if isinstance(raw_out, dict):
                return self._pack_motion_dict(raw_out, request, precision, bfs_joint_names)

        # Fallback to cancellable CLI subprocess matching upstream `python -m unimate.inference.sample`
        cmd = [
            sys.executable,
            "-m",
            "unimate.inference.sample",
            "--exp_dir",
            str(ckpt_dir),
            "--asset",
            str(asset_dir),
            "--prompt",
            request.prompt,
            "--num_repetitions",
            "1",
            "--output_dir",
            str(out_dir),
        ]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(self._settings.repo_dir) if self._settings.repo_dir.exists() else None,
        )
        start = time.monotonic()
        while proc.poll() is None:
            if cancel_token.wait(0.15):
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                cancel_token.raise_if_cancelled()
            if on_progress is not None:
                elapsed = time.monotonic() - start
                est_progress = min(0.88, 0.35 + elapsed * 0.03)
                on_progress(est_progress, "Denoising motion sequence")

        stdout, stderr = proc.communicate()
        if proc.returncode != 0:
            detail = (stderr or stdout or "unknown error").strip()
            if "out of memory" in detail.lower():
                raise CudaOOMError(
                    "CUDA out of memory reported by UniMate subprocess.",
                    recovery_hints=[
                        "Switch UNIMATE_PRECISION to fp16.",
                        "Click Clear VRAM in the GPU status popover.",
                        "Try a smaller checkpoint (unimate_mixamo_f60_v2 or unimate_truebones_f60_v2).",
                    ],
                )
            missing_match = re.search(r"ModuleNotFoundError:\s+No module named ['\"]([^'\"]+)['\"]", detail)
            if missing_match:
                missing_pkg = missing_match.group(1)
                raise MissingDependencyError(
                    f"Missing Python dependency '{missing_pkg}' required by UniMate inference.",
                    recovery_hints=[
                        "Run: pip install -r backend/requirements-unimate-colab.txt",
                        f"Or install directly: pip install {missing_pkg}",
                        "In Colab, re-run Cell 4 with ENABLE_REAL_UNIMATE=True and restart Cell 5.",
                    ],
                )
            raise RuntimeError(f"UniMate sampler exited with code {proc.returncode}: {detail[-600:]}")

        if on_progress is not None:
            on_progress(0.92, "Parsing generated motion arrays")

        motion_files = sorted(out_dir.rglob("*.npz")) + sorted(out_dir.rglob("motion*.npy"))
        if not motion_files:
            motion_files = sorted(out_dir.rglob("*.npy"))
        if not motion_files:
            raise RuntimeError("UniMate sampler finished without emitting a motion .npy/.npz file.")

        return self._load_motion_file(motion_files[0], request, precision, bfs_joint_names)

    def _load_motion_file(
        self,
        path: Path,
        request: GenerateRequest,
        precision: str,
        bfs_joint_names: list[str],
    ) -> MotionPayload:
        if path.suffix.lower() == ".npz":
            data = dict(np.load(path, allow_pickle=True))
        else:
            raw = np.load(path, allow_pickle=True)
            if isinstance(raw, np.ndarray) and raw.dtype == object and raw.shape == ():
                item = raw.item()
                if isinstance(item, dict):
                    data = dict(item)
                else:
                    data = {"rotations": item}
            else:
                data = {"rotations": raw}
        # Unwrap single-entry nested dict (e.g. `{sample_id: {...}}`) if present
        if len(data) == 1:
            sole_val = next(iter(data.values()))
            if isinstance(sole_val, dict):
                data = dict(sole_val)
        return self._pack_motion_dict(data, request, precision, bfs_joint_names)

    def _pack_motion_dict(
        self,
        data: dict[str, Any],
        request: GenerateRequest,
        precision: str,
        bfs_joint_names: list[str],
    ) -> MotionPayload:
        meta = request.skeleton_metadata
        rot_key = next(
            (
                k
                for k in (
                    "local_rotations",
                    "rotations",
                    "local_quats",
                    "quats",
                    "rotations_local",
                    "q",
                )
                if k in data
            ),
            None,
        )
        if rot_key is None:
            raise RuntimeError(f"Unsupported UniMate motion output keys: {list(data.keys())}")

        raw_rot = np.asarray(data[rot_key], dtype=np.float64)
        if raw_rot.ndim == 4:
            raw_rot = raw_rot[0]
        if raw_rot.ndim != 3 or raw_rot.shape[-1] != 4:
            raise RuntimeError(f"Expected rotations with shape (T, J, 4), got {raw_rot.shape}.")

        ordered_names = bfs_joint_names if len(bfs_joint_names) == len(meta.joint_names) else list(meta.joint_names)
        num_frames = int(raw_rot.shape[0])
        num_joints = min(int(raw_rot.shape[1]), len(ordered_names))
        quats_xyzw = wxyz_to_xyzw(raw_rot[:, :num_joints, :])

        fps = int(request.rig_config.fps)
        duration = round((num_frames - 1) / float(fps), 5) if num_frames > 1 else 0.0
        times = [float(round(i / float(fps), 5)) for i in range(num_frames)]

        pos_key = next(
            (
                k
                for k in (
                    "root_positions",
                    "root_pos",
                    "root_translation",
                    "trans",
                    "positions",
                )
                if k in data
            ),
            None,
        )
        if pos_key is not None:
            raw_pos = np.asarray(data[pos_key], dtype=np.float64)
            if raw_pos.ndim == 3:
                raw_pos = raw_pos[:, 0, :] if raw_pos.shape[1] >= 1 else raw_pos[0]
            root_pos = raw_pos[:num_frames, :3]
        else:
            root_pos = np.zeros((num_frames, 3), dtype=np.float64)

        rotations_payload: dict[str, list[float]] = {}
        for j_idx in range(num_joints):
            name = ordered_names[j_idx]
            rotations_payload[name] = [float(round(v, 5)) for v in quats_xyzw[:, j_idx, :].reshape(-1).tolist()]

        return MotionPayload(
            clip_name=slugify_prompt(request.prompt),
            fps=fps,
            num_frames=num_frames,
            duration=duration,
            model_id=request.model_id,
            backend_mode="real",
            rotation_space="local",
            root_joint=ordered_names[0] if ordered_names else meta.root_joint,
            joint_names=list(ordered_names[:num_joints]),
            times=times,
            root_positions=[float(round(v, 5)) for v in root_pos.reshape(-1).tolist()],
            rotations=rotations_payload,
            metadata={
                "precision": precision,
                "detected_convention": meta.detected_convention,
                "bone_count": meta.bone_count,
            },
        )
