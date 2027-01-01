export type ViewportDisplayMode = "clay" | "hybrid" | "rig";
export type ThemeMode = "dark" | "light";
export type RigPresetId =
  | "auto"
  | "humanoid_mixamo"
  | "humanoid_vrm"
  | "quadruped"
  | "avian"
  | "arbitrary";

export interface SkeletonMetadata {
  asset_name: string;
  source_format: "glb" | "gltf" | "fbx" | "builtin";
  bone_count: number;
  root_joint: string;
  detected_convention: string;
  scale_factor: number;
  joint_names: string[];
  parents: number[];
  rest_positions: number[][];
  rest_local_positions: number[][];
  rest_local_quaternions: number[][];
}

export interface RigConfig {
  preset: RigPresetId;
  detected_convention: string;
  fps: number;
  num_frames: number;
  guidance_scale: number;
  seed?: number | null;
}

export interface GenerateRequest {
  model_id: string;
  rig_config: RigConfig;
  prompt: string;
  skeleton_metadata: SkeletonMetadata;
}

export interface MotionPayload {
  clip_name: string;
  fps: number;
  num_frames: number;
  duration: number;
  model_id: string;
  backend_mode: "mock" | "real";
  rotation_space: "delta" | "local";
  root_joint: string;
  joint_names: string[];
  times: number[];
  root_positions: number[];
  rotations: Record<string, number[]>;
  metadata: Record<string, unknown>;
}

export interface ErrorDetail {
  code: string;
  message: string;
  recovery_hints: string[];
}

export interface JobStatusResponse {
  job_id: string;
  status: "queued" | "running" | "completed" | "cancelled" | "failed";
  progress: number;
  stage: string;
  elapsed_ms: number;
  result: MotionPayload | null;
  error: ErrorDetail | null;
}

export interface GpuStatusResponse {
  available: boolean;
  backend_type: "cuda" | "mps" | "cpu";
  device_name: string;
  vram_allocated_mb: number;
  vram_reserved_mb: number;
  vram_total_mb: number;
  utilization_pct: number;
  precision: string;
  active_model_id: string | null;
  engine_mode: "mock" | "real";
  real_engine_ready: boolean;
}

export interface HealthResponse {
  status: "ok";
  mode: "mock" | "real";
  configured_mode: string;
  real_engine_ready: boolean;
  version: string;
}

export interface ModelSpec {
  id: string;
  label: string;
  short_label: string;
  params: string;
  vram_gb: number;
  recommended: boolean;
  topologies: string[];
  hf_repo: string;
  checkpoint_relpath: string;
  description: string;
}

export interface RigPresetSpec {
  id: RigPresetId;
  label: string;
  short_label: string;
  description: string;
}

export interface BoneNodeSummary {
  index: number;
  name: string;
  parentIndex: number;
  depth: number;
}

export interface RigValidationResult {
  isRigged: boolean;
  boneCount: number;
  meshCount: number;
  triangleCount: number;
  rootJoint: string;
  detectedConvention: string;
  conventionLabel: string;
  recommendedPreset: RigPresetId;
  warning: string | null;
  bonesTree: BoneNodeSummary[];
}

export interface PlaybackState {
  isPlaying: boolean;
  currentTime: number;
  duration: number;
  fps: number;
  totalFrames: number;
  loop: boolean;
  renderFps: number;
  hasClip: boolean;
  clipName: string | null;
}

export interface ToastItem {
  id: string;
  kind: "info" | "success" | "warning" | "error";
  title: string;
  message: string;
  hints?: string[];
}
