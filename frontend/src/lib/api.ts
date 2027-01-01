import type {
  ErrorDetail,
  GenerateRequest,
  GpuStatusResponse,
  HealthResponse,
  JobStatusResponse,
  ModelSpec,
  RigPresetSpec,
} from "../types/unimate";

const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/+$/, "");

export class ApiError extends Error {
  readonly code: string;
  readonly status: number;
  readonly recoveryHints: string[];

  constructor(message: string, status: number, code = "API_ERROR", recoveryHints: string[] = []) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.recoveryHints = recoveryHints;
  }
}

async function parseError(res: Response): Promise<ApiError> {
  try {
    const body = (await res.json()) as { detail?: ErrorDetail | string };
    if (body.detail && typeof body.detail === "object") {
      return new ApiError(
        body.detail.message || `Request failed (${res.status})`,
        res.status,
        body.detail.code || "API_ERROR",
        body.detail.recovery_hints || [],
      );
    }
    if (typeof body.detail === "string") {
      return new ApiError(body.detail, res.status);
    }
  } catch {
    // Ignore JSON decode errors
  }
  return new ApiError(`Request failed with status ${res.status}`, res.status);
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    throw await parseError(res);
  }
  return (await res.json()) as T;
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/api/health");
}

export function fetchGpuStatus(): Promise<GpuStatusResponse> {
  return requestJson<GpuStatusResponse>("/api/gpu");
}

export function purgeGpuVram(): Promise<GpuStatusResponse> {
  return requestJson<GpuStatusResponse>("/api/gpu/purge", { method: "POST" });
}

export function fetchModels(): Promise<ModelSpec[]> {
  return requestJson<ModelSpec[]>("/api/models");
}

export function fetchRigs(): Promise<RigPresetSpec[]> {
  return requestJson<RigPresetSpec[]>("/api/rigs");
}

export function submitGenerationJob(payload: GenerateRequest): Promise<JobStatusResponse> {
  return requestJson<JobStatusResponse>("/api/jobs/generate", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function fetchJobStatus(jobId: string, signal?: AbortSignal): Promise<JobStatusResponse> {
  return requestJson<JobStatusResponse>(`/api/jobs/${encodeURIComponent(jobId)}`, { signal });
}

export function cancelJob(jobId: string): Promise<JobStatusResponse> {
  return requestJson<JobStatusResponse>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
    method: "POST",
  });
}

export async function pollJobUntilDone(
  jobId: string,
  onUpdate: (status: JobStatusResponse) => void,
  signal: AbortSignal,
): Promise<JobStatusResponse> {
  while (!signal.aborted) {
    const status = await fetchJobStatus(jobId, signal);
    onUpdate(status);
    if (
      status.status === "completed" ||
      status.status === "cancelled" ||
      status.status === "failed"
    ) {
      return status;
    }
    await new Promise<void>((resolve, reject) => {
      const timer = window.setTimeout(() => {
        signal.removeEventListener("abort", onAbort);
        resolve();
      }, 140);
      const onAbort = () => {
        window.clearTimeout(timer);
        reject(new DOMException("Polling aborted", "AbortError"));
      };
      signal.addEventListener("abort", onAbort, { once: true });
    });
  }
  throw new DOMException("Polling aborted", "AbortError");
}
