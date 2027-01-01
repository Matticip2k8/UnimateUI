"""Base inference engine interfaces, cancellation token, and typed errors."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import Callable

from backend.schemas import GenerateRequest, MotionPayload

ProgressCallback = Callable[[float, str], None]


class UniMateError(RuntimeError):
    """Structured domain error surfaced cleanly to the web UI."""

    http_status: int = 500
    code: str = "INFERENCE_ERROR"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        http_status: int | None = None,
        recovery_hints: list[str] | None = None,
    ) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code
        if http_status is not None:
            self.http_status = http_status
        self.message = message
        self.recovery_hints = recovery_hints or []


class InvalidRigError(UniMateError):
    http_status = 422
    code = "INVALID_RIG"


class JobCancelledError(UniMateError):
    http_status = 499
    code = "JOB_CANCELLED"


class CudaOOMError(UniMateError):
    http_status = 507
    code = "CUDA_OOM"


class MissingDependencyError(UniMateError):
    http_status = 503
    code = "MISSING_DEPENDENCY"


class WeightsNotFoundError(UniMateError):
    http_status = 503
    code = "WEIGHTS_NOT_FOUND"


class CancellationToken:
    """Thread-safe cooperative cancellation token for inference jobs."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def wait(self, timeout: float) -> bool:
        return self._event.wait(timeout)

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise JobCancelledError(
                "Generation cancelled by user.",
                recovery_hints=["Submit a new prompt when ready."],
            )


class InferenceEngine(ABC):
    """Abstract interface shared by mock and real UniMate runners."""

    mode: str = "mock"

    @property
    @abstractmethod
    def active_model_id(self) -> str | None:
        """Return the currently loaded checkpoint ID, if any."""

    @abstractmethod
    def generate(
        self,
        request: GenerateRequest,
        cancel_token: CancellationToken,
        on_progress: ProgressCallback | None = None,
    ) -> MotionPayload:
        """Generate a retargetable MotionPayload for the given request."""

    @abstractmethod
    def unload(self) -> None:
        """Release model weights and temporary memory."""
