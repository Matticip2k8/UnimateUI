"""Environment-driven configuration for the UniMate Studio backend."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_origins(raw: str | None) -> list[str]:
    if not raw or raw.strip() == "*":
        return ["*"]
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


@dataclass(slots=True)
class Settings:
    mode: str = "auto"
    precision: str = "auto"
    weights_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "weights")
    repo_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "UniMate")
    auto_download: bool = False
    default_fps: int = 30
    default_frames: int = 60
    max_frames: int = 240
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: list[str] = field(default_factory=lambda: ["*"])
    static_dist_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "frontend" / "dist")
    max_job_history: int = 32

    @classmethod
    def from_env(cls) -> "Settings":
        mode = os.getenv("UNIMATE_MODE", "auto").strip().lower()
        if mode not in {"auto", "mock", "real"}:
            mode = "auto"

        precision = os.getenv("UNIMATE_PRECISION", "auto").strip().lower()
        if precision not in {"auto", "bf16", "fp16", "fp32"}:
            precision = "auto"

        raw_weights = os.getenv("UNIMATE_WEIGHTS_DIR", "./weights").strip()
        raw_repo = os.getenv("UNIMATE_REPO_DIR", "./UniMate").strip()
        raw_static = os.getenv("UNIMATE_STATIC_DIR", "").strip()

        weights_dir = Path(raw_weights)
        if not weights_dir.is_absolute():
            weights_dir = (PROJECT_ROOT / weights_dir).resolve()

        repo_dir = Path(raw_repo)
        if not repo_dir.is_absolute():
            repo_dir = (PROJECT_ROOT / repo_dir).resolve()

        static_dist_dir = Path(raw_static).resolve() if raw_static else (PROJECT_ROOT / "frontend" / "dist")

        try:
            port = int(os.getenv("PORT", "8000"))
        except ValueError:
            port = 8000

        return cls(
            mode=mode,
            precision=precision,
            weights_dir=weights_dir,
            repo_dir=repo_dir,
            auto_download=_parse_bool(os.getenv("UNIMATE_AUTO_DOWNLOAD"), False),
            host=os.getenv("HOST", "0.0.0.0").strip() or "0.0.0.0",
            port=port,
            cors_origins=_parse_origins(os.getenv("CORS_ORIGINS", "*")),
            static_dist_dir=static_dist_dir,
        )
