import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiError,
  cancelJob,
  fetchGpuStatus,
  fetchHealth,
  fetchModels,
  fetchRigs,
  pollJobUntilDone,
  purgeGpuVram,
  submitGenerationJob,
} from "./lib/api";
import { exportBakedGlb } from "./lib/bakedExporter";
import {
  createDemoHumanoidAsset,
  loadModelFromFile,
  type LoadedModelAsset,
} from "./lib/modelLoader";
import { buildAnimationClip } from "./lib/motionRetargeter";
import { PlaybackBar } from "./components/PlaybackBar";
import { PromptDock } from "./components/PromptDock";
import { ToastStack } from "./components/ToastStack";
import { TopBar } from "./components/TopBar";
import { UnriggedBanner } from "./components/UnriggedBanner";
import { Viewport3D, type Viewport3DHandle } from "./components/Viewport3D";
import type {
  GpuStatusResponse,
  ModelSpec,
  PlaybackState,
  RigPresetId,
  RigPresetSpec,
  ThemeMode,
  ToastItem,
  ViewportDisplayMode,
} from "./types/unimate";

const DEFAULT_MODELS: ModelSpec[] = [
  {
    id: "unimate_uniml3d_f60_v3",
    label: "UniMate v3 · Universal",
    short_label: "UniMate v3",
    params: "74M",
    vram_gb: 3.8,
    recommended: true,
    topologies: ["arbitrary", "humanoid_mixamo", "humanoid_vrm", "quadruped", "avian"],
    hf_repo: "Linzhan/UniMate",
    checkpoint_relpath: "unimate_uniml3d_f60_v3/checkpoints/checkpoint_step_150000.pt",
    description: "Graph-aware attention bias + AdaLN text conditioning trained on UniML3D.",
  },
];

const DEFAULT_RIGS: RigPresetSpec[] = [
  { id: "auto", label: "Auto-Detect", short_label: "Auto", description: "Auto-infer rig roles." },
  {
    id: "humanoid_mixamo",
    label: "Humanoid (Mixamo)",
    short_label: "Humanoid",
    description: "Standard bipedal rig.",
  },
  {
    id: "quadruped",
    label: "Quadruped",
    short_label: "Quadruped",
    description: "Four-legged animal rig.",
  },
  {
    id: "arbitrary",
    label: "Arbitrary / Generic",
    short_label: "Arbitrary",
    description: "Topology-agnostic kinematic tree.",
  },
];

const INITIAL_PLAYBACK: PlaybackState = {
  isPlaying: false,
  currentTime: 0,
  duration: 0,
  fps: 30,
  totalFrames: 60,
  loop: true,
  renderFps: 60,
  hasClip: false,
  clipName: null,
};

export function App() {
  const viewportRef = useRef<Viewport3DHandle | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const pollAbortRef = useRef<AbortController | null>(null);
  const activeJobIdRef = useRef<string | null>(null);

  const [theme, setTheme] = useState<ThemeMode>("dark");
  const [displayMode, setDisplayMode] = useState<ViewportDisplayMode>("hybrid");
  const [showGrid, setShowGrid] = useState(true);

  const [asset, setAsset] = useState<LoadedModelAsset | null>(null);
  const [playback, setPlayback] = useState<PlaybackState>(INITIAL_PLAYBACK);

  const [backendOnline, setBackendOnline] = useState(false);
  const [gpu, setGpu] = useState<GpuStatusResponse | null>(null);
  const [models, setModels] = useState<ModelSpec[]>(DEFAULT_MODELS);
  const [rigPresets, setRigPresets] = useState<RigPresetSpec[]>(DEFAULT_RIGS);

  const [selectedModelId, setSelectedModelId] = useState(DEFAULT_MODELS[0].id);
  const [selectedRigPreset, setSelectedRigPreset] = useState<RigPresetId>("humanoid_mixamo");
  const [prompt, setPrompt] = useState("");

  const [isGenerating, setIsGenerating] = useState(false);
  const [jobProgress, setJobProgress] = useState(0);
  const [jobStage, setJobStage] = useState("Queued");
  const [isExporting, setIsExporting] = useState(false);

  const [toasts, setToasts] = useState<ToastItem[]>([]);

  const pushToast = useCallback(
    (toast: Omit<ToastItem, "id">, timeoutMs = 5200) => {
      const id = `${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
      setToasts((prev) => [...prev.slice(-3), { ...toast, id }]);
      if (timeoutMs > 0) {
        window.setTimeout(() => {
          setToasts((prev) => prev.filter((item) => item.id !== id));
        }, timeoutMs);
      }
    },
    [],
  );

  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((item) => item.id !== id));
  }, []);

  // Load theme attribute onto document root
  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  // Mount built-in demo studio mannequin on first load
  useEffect(() => {
    const demo = createDemoHumanoidAsset();
    setAsset(demo);
    setSelectedRigPreset(demo.validation.recommendedPreset);
  }, []);

  // Bootstrap backend catalog & poll GPU status every 8s when tab visible
  useEffect(() => {
    let alive = true;

    const refreshStatus = async () => {
      if (document.hidden) return;
      try {
        await fetchHealth();
        const gpuRes = await fetchGpuStatus();
        if (!alive) return;
        setBackendOnline(true);
        setGpu(gpuRes);
      } catch {
        if (!alive) return;
        setBackendOnline(false);
      }
    };

    const loadCatalog = async () => {
      try {
        const [modelsRes, rigsRes] = await Promise.all([fetchModels(), fetchRigs()]);
        if (!alive) return;
        if (modelsRes.length > 0) {
          setModels(modelsRes);
          const rec = modelsRes.find((m) => m.recommended) ?? modelsRes[0];
          setSelectedModelId(rec.id);
        }
        if (rigsRes.length > 0) {
          setRigPresets(rigsRes);
        }
      } catch {
        // Keep built-in defaults if backend isn't reachable yet
      }
    };

    refreshStatus();
    loadCatalog();
    const timer = window.setInterval(refreshStatus, 8000);
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, []);

  // Keyboard shortcuts (Space play/pause, G grid, 1/2/3 view modes)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const inInput =
        target?.tagName === "INPUT" ||
        target?.tagName === "TEXTAREA" ||
        target?.isContentEditable;
      if (inInput) return;

      if (e.code === "Space") {
        e.preventDefault();
        viewportRef.current?.togglePlay();
      } else if (e.key === "g" || e.key === "G") {
        setShowGrid((v) => !v);
      } else if (e.key === "1") {
        setDisplayMode("clay");
      } else if (e.key === "2") {
        setDisplayMode("hybrid");
      } else if (e.key === "3") {
        setDisplayMode("rig");
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const handleLoadFallbackHumanoid = useCallback(() => {
    const demo = createDemoHumanoidAsset();
    setAsset(demo);
    setSelectedRigPreset(demo.validation.recommendedPreset);
    setDisplayMode("hybrid");
    pushToast({
      kind: "info",
      title: "Loaded Demo Humanoid",
      message: "22-joint Mixamo-compatible mannequin restored and ready for generation.",
    });
  }, [pushToast]);

  const handleImportFile = useCallback(
    async (file: File) => {
      try {
        const loaded = await loadModelFromFile(file);
        setAsset(loaded);
        if (loaded.validation.isRigged) {
          setSelectedRigPreset(loaded.validation.recommendedPreset);
          pushToast({
            kind: "success",
            title: "Model Imported",
            message: `${loaded.assetName} · ${loaded.validation.boneCount} bones (${loaded.validation.conventionLabel})`,
          });
        } else {
          setDisplayMode("clay");
          pushToast(
            {
              kind: "warning",
              title: "No Skeleton Detected",
              message: `${loaded.assetName} is unrigged. Motion generation is disabled until a rigged asset is loaded.`,
            },
            7000,
          );
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : "Failed to load 3D asset.";
        pushToast(
          {
            kind: "error",
            title: "Import Failed",
            message: msg,
          },
          7000,
        );
      }
    },
    [pushToast],
  );

  const handleFileInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      void handleImportFile(file);
    }
    e.target.value = "";
  };

  const handleCancel = useCallback(async () => {
    pollAbortRef.current?.abort();
    const jobId = activeJobIdRef.current;
    activeJobIdRef.current = null;
    setIsGenerating(false);
    setJobProgress(0);
    setJobStage("Cancelled");
    if (jobId) {
      try {
        await cancelJob(jobId);
      } catch {
        // Ignore cancellation race if job already finished
      }
    }
  }, []);

  const handleGenerate = useCallback(async () => {
    if (!asset || !asset.validation.isRigged || !prompt.trim()) return;

    setIsGenerating(true);
    setJobProgress(0.05);
    setJobStage("Submitting job");

    const controller = new AbortController();
    pollAbortRef.current = controller;

    try {
      const submitted = await submitGenerationJob({
        model_id: selectedModelId,
        rig_config: {
          preset: selectedRigPreset,
          detected_convention: asset.validation.detectedConvention,
          fps: 30,
          num_frames: 60,
          guidance_scale: 3.5,
        },
        prompt: prompt.trim(),
        skeleton_metadata: asset.metadata,
      });

      activeJobIdRef.current = submitted.job_id;
      const done = await pollJobUntilDone(
        submitted.job_id,
        (st) => {
          setJobProgress(st.progress);
          setJobStage(st.stage);
        },
        controller.signal,
      );

      if (done.status === "completed" && done.result) {
        const clip = buildAnimationClip(done.result, asset);
        viewportRef.current?.applyClip(clip, done.result.fps, done.result.num_frames);
        pushToast({
          kind: "success",
          title:
            done.result.backend_mode === "mock"
              ? "Motion Ready (Mock Preview)"
              : "Motion Generated",
          message: `"${done.result.clip_name}" · ${done.result.num_frames} frames @ ${done.result.fps} FPS`,
        });
        const gpuRes = await fetchGpuStatus().catch(() => null);
        if (gpuRes) setGpu(gpuRes);
      } else if (done.status === "failed" && done.error) {
        pushToast(
          {
            kind: "error",
            title: done.error.code === "CUDA_OOM" ? "GPU Out of Memory" : "Generation Failed",
            message: done.error.message,
            hints: done.error.recovery_hints,
          },
          9000,
        );
      }
    } catch (err) {
      if ((err as DOMException)?.name === "AbortError") {
        return;
      }
      if (err instanceof ApiError) {
        pushToast(
          {
            kind: "error",
            title: err.code === "CUDA_OOM" ? "GPU Out of Memory" : "Inference Error",
            message: err.message,
            hints: err.recoveryHints,
          },
          9000,
        );
      } else {
        pushToast(
          {
            kind: "error",
            title: "Backend Unreachable",
            message: "Could not reach the UniMate API. Verify the backend server or Colab tunnel.",
          },
          7000,
        );
      }
    } finally {
      activeJobIdRef.current = null;
      pollAbortRef.current = null;
      setIsGenerating(false);
    }
  }, [asset, prompt, pushToast, selectedModelId, selectedRigPreset]);

  const handlePurgeVram = useCallback(async () => {
    try {
      const updated = await purgeGpuVram();
      setGpu(updated);
      pushToast({
        kind: "info",
        title: "VRAM Cleared",
        message: "Unloaded cached model tensors and released allocator memory.",
      });
    } catch {
      pushToast({
        kind: "error",
        title: "Clear VRAM Failed",
        message: "Backend is unavailable.",
      });
    }
  }, [pushToast]);

  const handleExportBaked = useCallback(async () => {
    if (!asset || !playback.hasClip) return;
    const handles = viewportRef.current?.getPlaybackHandles();
    if (!handles?.clip) return;

    setIsExporting(true);
    try {
      const filename = await exportBakedGlb(asset, handles.clip, handles.mixer);
      pushToast({
        kind: "success",
        title: "Exported Baked GLB",
        message: `Downloaded ${filename}`,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to bake animation to .glb.";
      pushToast(
        {
          kind: "error",
          title: "Export Failed",
          message: msg,
        },
        7000,
      );
    } finally {
      setIsExporting(false);
    }
  }, [asset, playback.hasClip, pushToast]);

  const isRigged = Boolean(asset?.validation.isRigged);

  return (
    <div className="app-shell">
      <input
        ref={fileInputRef}
        type="file"
        accept=".glb,.gltf,.fbx"
        style={{ display: "none" }}
        onChange={handleFileInputChange}
      />

      <Viewport3D
        ref={viewportRef}
        asset={asset}
        displayMode={displayMode}
        showGrid={showGrid}
        theme={theme}
        onPlaybackUpdate={setPlayback}
        onFileDrop={(file) => void handleImportFile(file)}
      />

      <TopBar
        backendOnline={backendOnline}
        gpu={gpu}
        rig={asset?.validation ?? null}
        assetName={asset?.assetName ?? "none"}
        displayMode={displayMode}
        showGrid={showGrid}
        theme={theme}
        isGenerating={isGenerating}
        canExport={playback.hasClip && isRigged}
        isExporting={isExporting}
        onDisplayModeChange={setDisplayMode}
        onToggleGrid={() => setShowGrid((v) => !v)}
        onResetCamera={() => viewportRef.current?.resetCamera()}
        onToggleTheme={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
        onImportClick={() => fileInputRef.current?.click()}
        onExportClick={() => void handleExportBaked()}
        onPurgeVram={() => void handlePurgeVram()}
      />

      <div className="bottom-stack">
        {asset && !asset.validation.isRigged && (
          <UnriggedBanner
            rig={asset.validation}
            onLoadFallback={handleLoadFallbackHumanoid}
          />
        )}

        <PlaybackBar
          playback={playback}
          onTogglePlay={() => viewportRef.current?.togglePlay()}
          onSeek={(t) => viewportRef.current?.seek(t)}
          onToggleLoop={() => viewportRef.current?.setLoop(!playback.loop)}
        />

        <PromptDock
          prompt={prompt}
          onPromptChange={setPrompt}
          models={models}
          selectedModelId={selectedModelId}
          onModelChange={setSelectedModelId}
          rigPresets={rigPresets}
          selectedRigPreset={selectedRigPreset}
          onRigPresetChange={setSelectedRigPreset}
          isRigged={isRigged}
          isGenerating={isGenerating}
          jobProgress={jobProgress}
          jobStage={jobStage}
          onGenerate={() => void handleGenerate()}
          onCancel={() => void handleCancel()}
        />
      </div>

      <ToastStack toasts={toasts} onDismiss={dismissToast} />
    </div>
  );
}
