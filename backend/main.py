"""FastAPI entrypoint serving the UniMate Studio API and optional built frontend."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend import __version__
from backend.config import Settings
from backend.gpu_monitor import get_gpu_status
from backend.inference.base import UniMateError
from backend.inference.manager import InferenceJobManager
from backend.rig.presets import MODEL_CATALOG, RIG_PRESETS
from backend.schemas import (
    ErrorDetail,
    GenerateRequest,
    GpuStatusResponse,
    HealthResponse,
    JobStatusResponse,
    ModelSpec,
    MotionPayload,
    RigPresetSpec,
)


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings.from_env()
    manager = InferenceJobManager(cfg)

    app = FastAPI(
        title="UniMate Studio API",
        version=__version__,
        description="Lightweight GPU-efficient inference bridge for UniMate 3D animation.",
    )
    app.state.settings = cfg
    app.state.manager = manager

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(UniMateError)
    async def _unimate_error_handler(_request: Request, exc: UniMateError) -> JSONResponse:
        detail = ErrorDetail(
            code=exc.code,
            message=exc.message,
            recovery_hints=exc.recovery_hints,
        )
        return JSONResponse(status_code=exc.http_status, content={"detail": detail.model_dump()})

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            mode=manager.effective_mode,
            configured_mode=cfg.mode,
            real_engine_ready=manager.real_engine_ready,
            version=__version__,
        )

    @app.get("/api/gpu", response_model=GpuStatusResponse)
    def gpu_status() -> GpuStatusResponse:
        return get_gpu_status(
            requested_precision=cfg.precision,
            active_model_id=manager.active_model_id,
            engine_mode=manager.effective_mode,
            real_engine_ready=manager.real_engine_ready,
        )

    @app.post("/api/gpu/purge", response_model=GpuStatusResponse)
    def gpu_purge() -> GpuStatusResponse:
        manager.purge_gpu()
        return get_gpu_status(
            requested_precision=cfg.precision,
            active_model_id=manager.active_model_id,
            engine_mode=manager.effective_mode,
            real_engine_ready=manager.real_engine_ready,
        )

    @app.get("/api/models", response_model=list[ModelSpec])
    def list_models() -> list[ModelSpec]:
        return MODEL_CATALOG

    @app.get("/api/rigs", response_model=list[RigPresetSpec])
    def list_rigs() -> list[RigPresetSpec]:
        return RIG_PRESETS

    @app.post("/api/generate", response_model=MotionPayload)
    def generate_sync(request: GenerateRequest) -> MotionPayload:
        return manager.generate_sync(request)

    @app.post("/api/jobs/generate", response_model=JobStatusResponse, status_code=202)
    def submit_job(request: GenerateRequest) -> JobStatusResponse:
        return manager.submit_job(request)

    @app.get("/api/jobs/{job_id}", response_model=JobStatusResponse)
    def get_job(job_id: str) -> JobStatusResponse:
        job = manager.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return job

    @app.post("/api/jobs/{job_id}/cancel", response_model=JobStatusResponse)
    def cancel_job(job_id: str) -> JobStatusResponse:
        job = manager.cancel_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return job

    # Serve built Vite SPA when frontend/dist exists (single-port Colab deployment)
    dist_dir: Path = cfg.static_dist_dir
    index_file = dist_dir / "index.html"
    if index_file.exists():
        assets_dir = dist_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str) -> FileResponse:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API endpoint not found.")
            candidate = (dist_dir / full_path).resolve()
            if (
                full_path
                and candidate.is_file()
                and dist_dir.resolve() in candidate.parents
            ):
                return FileResponse(str(candidate))
            return FileResponse(str(index_file))

    return app


app = create_app()
