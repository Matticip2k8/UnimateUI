"""Lazy GPU status inspection and VRAM cleanup utilities."""

from __future__ import annotations

import gc
import platform
from typing import Literal

from backend.schemas import GpuStatusResponse


def _try_import_torch():
    try:
        import torch  # type: ignore[import-not-found]

        return torch
    except ImportError:
        return None


def resolve_precision(requested: str = "auto") -> str:
    """Resolve optimal precision for the active compute device."""
    req = requested.strip().lower()
    if req in {"bf16", "fp16", "fp32"}:
        return req

    torch = _try_import_torch()
    if torch is not None and torch.cuda.is_available():
        try:
            major, _ = torch.cuda.get_device_capability(0)
            if major >= 8:
                return "bf16"
            if major >= 7:
                return "fp16"
        except Exception:
            return "fp16"
    return "fp32"


def get_gpu_status(
    *,
    requested_precision: str = "auto",
    active_model_id: str | None = None,
    engine_mode: Literal["mock", "real"] = "mock",
    real_engine_ready: bool = False,
) -> GpuStatusResponse:
    """Return current compute device and VRAM metrics without crashing if torch is absent."""
    torch = _try_import_torch()
    precision = resolve_precision(requested_precision)

    if torch is not None and torch.cuda.is_available():
        try:
            props = torch.cuda.get_device_properties(0)
            total_mb = float(props.total_memory) / (1024 * 1024)
            alloc_mb = float(torch.cuda.memory_allocated(0)) / (1024 * 1024)
            reserved_mb = float(torch.cuda.memory_reserved(0)) / (1024 * 1024)
            util = min(100.0, round((reserved_mb / total_mb) * 100.0, 1)) if total_mb > 0 else 0.0
            return GpuStatusResponse(
                available=True,
                backend_type="cuda",
                device_name=str(torch.cuda.get_device_name(0)),
                vram_allocated_mb=round(alloc_mb, 1),
                vram_reserved_mb=round(reserved_mb, 1),
                vram_total_mb=round(total_mb, 1),
                utilization_pct=util,
                precision=precision,
                active_model_id=active_model_id,
                engine_mode=engine_mode,
                real_engine_ready=real_engine_ready,
            )
        except Exception:
            pass

    if torch is not None and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return GpuStatusResponse(
            available=True,
            backend_type="mps",
            device_name="Apple Silicon MPS",
            vram_allocated_mb=0.0,
            vram_reserved_mb=0.0,
            vram_total_mb=0.0,
            utilization_pct=0.0,
            precision=precision,
            active_model_id=active_model_id,
            engine_mode=engine_mode,
            real_engine_ready=real_engine_ready,
        )

    arch = platform.machine() or "CPU"
    return GpuStatusResponse(
        available=False,
        backend_type="cpu",
        device_name=f"CPU ({arch})",
        vram_allocated_mb=0.0,
        vram_reserved_mb=0.0,
        vram_total_mb=0.0,
        utilization_pct=0.0,
        precision="fp32",
        active_model_id=active_model_id,
        engine_mode=engine_mode,
        real_engine_ready=real_engine_ready,
    )


def purge_vram() -> None:
    """Release Python garbage and CUDA allocator caches safely."""
    gc.collect()
    torch = _try_import_torch()
    if torch is not None and torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
        except Exception:
            pass
