import { useEffect, useRef, useState } from "react";
import {
  Bone,
  Cpu,
  Download,
  Grid3x3,
  Moon,
  RotateCcw,
  Sun,
  Trash2,
  Upload,
} from "lucide-react";
import type {
  GpuStatusResponse,
  RigValidationResult,
  ThemeMode,
  ViewportDisplayMode,
} from "../types/unimate";

interface TopBarProps {
  backendOnline: boolean;
  gpu: GpuStatusResponse | null;
  rig: RigValidationResult | null;
  assetName: string;
  displayMode: ViewportDisplayMode;
  showGrid: boolean;
  theme: ThemeMode;
  isGenerating: boolean;
  canExport: boolean;
  isExporting: boolean;
  onDisplayModeChange: (mode: ViewportDisplayMode) => void;
  onToggleGrid: () => void;
  onResetCamera: () => void;
  onToggleTheme: () => void;
  onImportClick: () => void;
  onExportClick: () => void;
  onPurgeVram: () => void;
}

function formatGb(mb: number): string {
  return (mb / 1024).toFixed(1);
}

function shortenGpuName(name: string): string {
  const cleaned = name
    .replace(/^NVIDIA\s+/i, "")
    .replace(/^Tesla\s+/i, "")
    .replace(/^GeForce\s+/i, "")
    .trim();
  return cleaned.length > 16 ? `${cleaned.slice(0, 15)}…` : cleaned;
}

export function TopBar({
  backendOnline,
  gpu,
  rig,
  assetName,
  displayMode,
  showGrid,
  theme,
  isGenerating,
  canExport,
  isExporting,
  onDisplayModeChange,
  onToggleGrid,
  onResetCamera,
  onToggleTheme,
  onImportClick,
  onExportClick,
  onPurgeVram,
}: TopBarProps) {
  const [openPopover, setOpenPopover] = useState<"gpu" | "rig" | null>(null);
  const barRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const onOutside = (e: MouseEvent) => {
      if (barRef.current && !barRef.current.contains(e.target as Node)) {
        setOpenPopover(null);
      }
    };
    window.addEventListener("mousedown", onOutside);
    return () => window.removeEventListener("mousedown", onOutside);
  }, []);

  const statusLabel = !backendOnline
    ? "Offline"
    : isGenerating
      ? "Generating"
      : gpu?.engine_mode === "real"
        ? "Ready"
        : "Mock";

  const statusDotClass = !backendOnline
    ? "dot-err"
    : isGenerating
      ? "dot-cyan"
      : gpu?.engine_mode === "real"
        ? "dot-ok"
        : "dot-ok";

  const gpuPillLabel = gpu
    ? gpu.backend_type === "cuda"
      ? `${shortenGpuName(gpu.device_name)} · ${formatGb(gpu.vram_reserved_mb)}/${formatGb(gpu.vram_total_mb)} GB`
      : gpu.backend_type === "mps"
        ? "MPS"
        : `CPU · ${gpu.engine_mode === "mock" ? "Mock" : "Real"}`
    : "Connecting…";

  return (
    <header ref={barRef} className="top-bar">
      {/* Left Floating Cluster */}
      <div className="top-cluster">
        <div className="brand-pill glass-pill">
          <span className="brand-mark" aria-hidden="true">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none">
              <path
                d="M12 2.5L20.5 7.25V16.75L12 21.5L3.5 16.75V7.25L12 2.5Z"
                stroke="currentColor"
                strokeWidth="1.8"
                strokeLinejoin="round"
              />
              <path
                d="M3.8 7.5L12 12.2L20.2 7.5M12 12.2V21.2"
                stroke="currentColor"
                strokeWidth="1.4"
                strokeLinecap="round"
                opacity="0.7"
              />
            </svg>
          </span>
          <span>UniMate</span>
          <span className="status-inline">
            <span className={`dot ${statusDotClass}`} />
            {statusLabel}
          </span>
        </div>

        {/* GPU / VRAM Pill */}
        <div className="anchor-rel">
          <button
            type="button"
            className="pill-btn"
            onClick={() => setOpenPopover((v) => (v === "gpu" ? null : "gpu"))}
            title="Inspect compute device and VRAM"
          >
            <Cpu size={13} strokeWidth={1.7} />
            <span className="mono" style={{ fontSize: 11.5 }}>
              {gpuPillLabel}
            </span>
            {gpu?.backend_type === "cuda" && (
              <span className="mini-meter" aria-hidden="true">
                <span
                  className="mini-meter-fill"
                  style={{ width: `${Math.min(100, gpu.utilization_pct)}%`, display: "block" }}
                />
              </span>
            )}
          </button>

          {openPopover === "gpu" && (
            <div className="popover-card">
              <div className="popover-title-row">
                <span>Colab Compute Status</span>
                <span className="mono">{gpu?.precision ?? "—"}</span>
              </div>
              <div className="popover-kv">
                <span>Device</span>
                <span>{gpu?.device_name ?? "Unavailable"}</span>
              </div>
              <div className="popover-kv">
                <span>Engine Mode</span>
                <span className="mono">{gpu?.engine_mode ?? "offline"}</span>
              </div>
              <div className="popover-kv">
                <span>Weights Loaded</span>
                <span className="mono">{gpu?.active_model_id ?? "none"}</span>
              </div>
              {gpu?.backend_type === "cuda" && (
                <>
                  <div className="vram-bar-track">
                    <div
                      className="vram-bar-fill"
                      style={{ width: `${Math.min(100, gpu.utilization_pct)}%` }}
                    />
                  </div>
                  <div className="popover-kv">
                    <span>Allocated</span>
                    <span className="mono">{formatGb(gpu.vram_allocated_mb)} GB</span>
                  </div>
                  <div className="popover-kv">
                    <span>Reserved</span>
                    <span className="mono">
                      {formatGb(gpu.vram_reserved_mb)} / {formatGb(gpu.vram_total_mb)} GB
                    </span>
                  </div>
                </>
              )}
              <button
                type="button"
                className="mini-action-btn"
                onClick={() => {
                  onPurgeVram();
                }}
                disabled={!backendOnline}
              >
                <Trash2 size={12} />
                Clear VRAM / Unload
              </button>
            </div>
          )}
        </div>

        {/* Rig Status Pill */}
        {rig && (
          <div className="anchor-rel">
            <button
              type="button"
              className="pill-btn"
              onClick={() => setOpenPopover((v) => (v === "rig" ? null : "rig"))}
              title="Inspect detected skeleton and joints"
            >
              <span className={`dot ${rig.isRigged ? "dot-ok" : "dot-warn"}`} />
              <Bone size={13} strokeWidth={1.7} />
              <span>
                {rig.isRigged ? (
                  <>
                    <span className="mono">{rig.boneCount}</span> bones
                    <span className="pill-btn-sub hide-sm"> · {rig.conventionLabel}</span>
                  </>
                ) : (
                  "Unrigged"
                )}
              </span>
            </button>

            {openPopover === "rig" && (
              <div className="popover-card">
                <div className="popover-title-row">
                  <span>Rig Inspector</span>
                  <span className="mono">{rig.conventionLabel}</span>
                </div>
                <div className="popover-kv">
                  <span>Asset</span>
                  <span className="mono">{assetName}</span>
                </div>
                <div className="popover-kv">
                  <span>Root Joint</span>
                  <span className="mono">{rig.rootJoint || "None"}</span>
                </div>
                <div className="popover-kv">
                  <span>Bones</span>
                  <span className="mono">{rig.boneCount}</span>
                </div>
                <div className="popover-kv">
                  <span>Triangles</span>
                  <span className="mono">{rig.triangleCount.toLocaleString()}</span>
                </div>
                {rig.bonesTree.length > 0 && (
                  <div className="bone-tree mono">
                    {rig.bonesTree.map((b) => (
                      <div
                        key={b.index}
                        className="bone-tree-item"
                        style={{ paddingLeft: Math.min(b.depth, 8) * 10 }}
                      >
                        {b.depth > 0 ? "└ " : ""}
                        {b.name}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Right Floating Cluster */}
      <div className="top-cluster">
        <div className="seg-pill glass-pill" role="tablist" aria-label="Viewport display mode">
          {(["clay", "hybrid", "rig"] as ViewportDisplayMode[]).map((mode) => (
            <button
              key={mode}
              type="button"
              role="tab"
              aria-selected={displayMode === mode}
              className={`seg-btn ${displayMode === mode ? "active" : ""}`}
              onClick={() => onDisplayModeChange(mode)}
            >
              {mode === "clay" ? "Clay" : mode === "hybrid" ? "Hybrid" : "Rig"}
            </button>
          ))}
        </div>

        <div className="icon-group glass-pill">
          <button
            type="button"
            className={`icon-btn ${showGrid ? "active" : ""}`}
            onClick={onToggleGrid}
            title="Toggle studio grid (G)"
            aria-label="Toggle studio grid"
          >
            <Grid3x3 size={14} strokeWidth={1.7} />
          </button>
          <button
            type="button"
            className="icon-btn"
            onClick={onResetCamera}
            title="Reset camera view"
            aria-label="Reset camera view"
          >
            <RotateCcw size={13.5} strokeWidth={1.7} />
          </button>
          <button
            type="button"
            className="icon-btn"
            onClick={onToggleTheme}
            title={`Switch to ${theme === "dark" ? "light" : "dark"} slate theme`}
            aria-label="Toggle color theme"
          >
            {theme === "dark" ? <Sun size={14} strokeWidth={1.7} /> : <Moon size={14} strokeWidth={1.7} />}
          </button>
        </div>

        <button type="button" className="pill-btn" onClick={onImportClick}>
          <Upload size={13} strokeWidth={1.8} />
          <span>Import Model</span>
        </button>

        <button
          type="button"
          className={`pill-btn ${canExport ? "pill-btn-cta" : ""}`}
          onClick={onExportClick}
          disabled={!canExport || isExporting}
          title={
            canExport
              ? "Bake active AnimationClip onto the rig and download as .glb"
              : "Generate an animation first to enable baked .glb export"
          }
        >
          <Download size={13} strokeWidth={1.9} />
          <span>{isExporting ? "Exporting…" : "Export Baked"}</span>
        </button>
      </div>
    </header>
  );
}
