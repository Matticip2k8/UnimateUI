"""Single-GPU-safe background job queue and engine selector."""

from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Literal

from backend.config import Settings
from backend.gpu_monitor import purge_vram
from backend.inference.base import (
    CancellationToken,
    InferenceEngine,
    InvalidRigError,
    JobCancelledError,
    UniMateError,
)
from backend.inference.mock_engine import MockInferenceEngine
from backend.inference.unimate_engine import RealUniMateEngine
from backend.rig.adapter import RigAdapter
from backend.rig.presets import MODEL_BY_ID
from backend.schemas import ErrorDetail, GenerateRequest, JobStatusResponse, MotionPayload


@dataclass
class _JobRecord:
    job_id: str
    status: Literal["queued", "running", "completed", "cancelled", "failed"] = "queued"
    progress: float = 0.0
    stage: str = "Queued"
    created_at: float = field(default_factory=time.monotonic)
    finished_at: float | None = None
    result: MotionPayload | None = None
    error: ErrorDetail | None = None
    cancel_token: CancellationToken = field(default_factory=CancellationToken)

    def to_response(self) -> JobStatusResponse:
        end_t = self.finished_at if self.finished_at is not None else time.monotonic()
        elapsed_ms = int(max(0.0, (end_t - self.created_at) * 1000.0))
        return JobStatusResponse(
            job_id=self.job_id,
            status=self.status,
            progress=round(min(1.0, max(0.0, self.progress)), 3),
            stage=self.stage,
            elapsed_ms=elapsed_ms,
            result=self.result,
            error=self.error,
        )


class InferenceJobManager:
    """Serializes inference jobs to avoid overlapping VRAM spikes on Colab GPUs."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._mock_engine = MockInferenceEngine()
        self._real_engine = RealUniMateEngine(settings)
        self._jobs: OrderedDict[str, _JobRecord] = OrderedDict()
        self._lock = threading.Lock()
        self._gpu_lock = threading.Lock()

    @property
    def real_engine_ready(self) -> bool:
        return self._real_engine.is_ready()

    @property
    def effective_mode(self) -> Literal["mock", "real"]:
        if self._settings.mode == "mock":
            return "mock"
        if self._settings.mode == "real":
            return "real"
        return "real" if self._real_engine.is_ready() else "mock"

    @property
    def active_engine(self) -> InferenceEngine:
        return self._real_engine if self.effective_mode == "real" else self._mock_engine

    @property
    def active_model_id(self) -> str | None:
        return self.active_engine.active_model_id

    def purge_gpu(self) -> None:
        self._real_engine.unload()
        self._mock_engine.unload()
        purge_vram()

    def validate_request(self, request: GenerateRequest) -> None:
        if request.model_id not in MODEL_BY_ID:
            valid = ", ".join(MODEL_BY_ID.keys())
            raise InvalidRigError(
                f"Unknown model_id '{request.model_id}'. Valid options: {valid}.",
                code="UNKNOWN_MODEL",
                recovery_hints=["Select one of the listed UniMate checkpoints in the prompt dock."],
            )
        try:
            RigAdapter.validate_skeleton(request.skeleton_metadata)
        except ValueError as exc:
            raise InvalidRigError(
                str(exc),
                recovery_hints=[
                    "Import a rigged .glb, .gltf, or .fbx with at least 2 connected bones.",
                    "Or click 'Load Demo Humanoid' to restore the built-in character.",
                ],
            ) from exc

    def generate_sync(self, request: GenerateRequest) -> MotionPayload:
        self.validate_request(request)
        token = CancellationToken()
        with self._gpu_lock:
            return self.active_engine.generate(request, token)

    def submit_job(self, request: GenerateRequest) -> JobStatusResponse:
        self.validate_request(request)
        job_id = uuid.uuid4().hex[:12]
        record = _JobRecord(job_id=job_id)

        with self._lock:
            self._jobs[job_id] = record
            while len(self._jobs) > self._settings.max_job_history:
                self._jobs.popitem(last=False)

        worker = threading.Thread(
            target=self._run_job,
            args=(record, request),
            name=f"unimate-job-{job_id}",
            daemon=True,
        )
        worker.start()
        return record.to_response()

    def get_job(self, job_id: str) -> JobStatusResponse | None:
        with self._lock:
            record = self._jobs.get(job_id)
            return record.to_response() if record is not None else None

    def cancel_job(self, job_id: str) -> JobStatusResponse | None:
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return None
            record.cancel_token.cancel()
            if record.status in {"queued", "running"}:
                record.status = "cancelled"
                record.stage = "Cancelled"
                record.finished_at = time.monotonic()
            return record.to_response()

    def _run_job(self, record: _JobRecord, request: GenerateRequest) -> None:
        def on_progress(progress: float, stage: str) -> None:
            with self._lock:
                if record.status == "cancelled":
                    return
                record.progress = progress
                record.stage = stage

        with self._gpu_lock:
            with self._lock:
                if record.cancel_token.is_cancelled or record.status == "cancelled":
                    record.status = "cancelled"
                    record.stage = "Cancelled"
                    record.finished_at = time.monotonic()
                    return
                record.status = "running"
                record.stage = "Starting inference"
                record.progress = 0.05

            try:
                result = self.active_engine.generate(request, record.cancel_token, on_progress)
            except JobCancelledError:
                with self._lock:
                    record.status = "cancelled"
                    record.stage = "Cancelled"
                    record.finished_at = time.monotonic()
                return
            except UniMateError as exc:
                with self._lock:
                    record.status = "failed"
                    record.stage = "Failed"
                    record.finished_at = time.monotonic()
                    record.error = ErrorDetail(
                        code=exc.code,
                        message=exc.message,
                        recovery_hints=exc.recovery_hints,
                    )
                return
            except Exception as exc:
                with self._lock:
                    record.status = "failed"
                    record.stage = "Failed"
                    record.finished_at = time.monotonic()
                    record.error = ErrorDetail(
                        code="INTERNAL_ERROR",
                        message=str(exc),
                        recovery_hints=["Check backend logs or switch to UNIMATE_MODE=mock."],
                    )
                return

            with self._lock:
                if record.cancel_token.is_cancelled or record.status == "cancelled":
                    record.status = "cancelled"
                    record.stage = "Cancelled"
                    record.finished_at = time.monotonic()
                    return
                record.result = result
                record.progress = 1.0
                record.stage = "Complete"
                record.status = "completed"
                record.finished_at = time.monotonic()
