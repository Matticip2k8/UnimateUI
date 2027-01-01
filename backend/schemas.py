"""Pydantic data models for the UniMate Studio API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class SkeletonMetadata(BaseModel):
    asset_name: str = "untitled"
    source_format: Literal["glb", "gltf", "fbx", "builtin"] = "builtin"
    bone_count: int = Field(..., ge=0)
    root_joint: str = ""
    detected_convention: str = "generic_rigged"
    scale_factor: float = Field(default=1.0, gt=0.0)
    joint_names: list[str] = Field(default_factory=list)
    parents: list[int] = Field(default_factory=list)
    rest_positions: list[list[float]] = Field(default_factory=list)
    rest_local_positions: list[list[float]] = Field(default_factory=list)
    rest_local_quaternions: list[list[float]] = Field(default_factory=list)


class RigConfig(BaseModel):
    preset: Literal[
        "auto",
        "humanoid_mixamo",
        "humanoid_vrm",
        "quadruped",
        "avian",
        "arbitrary",
    ] = "auto"
    detected_convention: str = "generic_rigged"
    fps: int = Field(default=30, ge=15, le=60)
    num_frames: int = Field(default=60, ge=15, le=240)
    guidance_scale: float = Field(default=3.5, ge=0.0, le=15.0)
    seed: int | None = None


class GenerateRequest(BaseModel):
    model_id: str = Field(..., min_length=1, max_length=128)
    rig_config: RigConfig = Field(default_factory=RigConfig)
    prompt: str = Field(..., min_length=1, max_length=500)
    skeleton_metadata: SkeletonMetadata

    @field_validator("prompt")
    @classmethod
    def _strip_prompt(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Motion prompt cannot be empty.")
        return cleaned


class MotionPayload(BaseModel):
    clip_name: str
    fps: int
    num_frames: int
    duration: float
    model_id: str
    backend_mode: Literal["mock", "real"]
    rotation_space: Literal["delta", "local"]
    root_joint: str
    joint_names: list[str]
    times: list[float]
    root_positions: list[float]
    rotations: dict[str, list[float]]
    metadata: dict[str, Any] = Field(default_factory=dict)


class ErrorDetail(BaseModel):
    code: str
    message: str
    recovery_hints: list[str] = Field(default_factory=list)


class JobStatusResponse(BaseModel):
    job_id: str
    status: Literal["queued", "running", "completed", "cancelled", "failed"]
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    stage: str = "Queued"
    elapsed_ms: int = 0
    result: MotionPayload | None = None
    error: ErrorDetail | None = None


class GpuStatusResponse(BaseModel):
    available: bool
    backend_type: Literal["cuda", "mps", "cpu"]
    device_name: str
    vram_allocated_mb: float
    vram_reserved_mb: float
    vram_total_mb: float
    utilization_pct: float
    precision: str
    active_model_id: str | None = None
    engine_mode: Literal["mock", "real"]
    real_engine_ready: bool


class ModelSpec(BaseModel):
    id: str
    label: str
    short_label: str
    params: str
    vram_gb: float
    recommended: bool = False
    topologies: list[str]
    hf_repo: str
    checkpoint_relpath: str
    description: str


class RigPresetSpec(BaseModel):
    id: Literal[
        "auto",
        "humanoid_mixamo",
        "humanoid_vrm",
        "quadruped",
        "avian",
        "arbitrary",
    ]
    label: str
    short_label: str
    description: str


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    mode: Literal["mock", "real"]
    configured_mode: str
    real_engine_ready: bool
    version: str
