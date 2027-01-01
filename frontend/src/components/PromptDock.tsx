import { useEffect, useRef, useState } from "react";
import { ArrowUp, ChevronDown, Sparkles, Square, UserRound } from "lucide-react";
import type { ModelSpec, RigPresetId, RigPresetSpec } from "../types/unimate";

interface PromptDockProps {
  prompt: string;
  onPromptChange: (value: string) => void;
  models: ModelSpec[];
  selectedModelId: string;
  onModelChange: (modelId: string) => void;
  rigPresets: RigPresetSpec[];
  selectedRigPreset: RigPresetId;
  onRigPresetChange: (preset: RigPresetId) => void;
  isRigged: boolean;
  isGenerating: boolean;
  jobProgress: number;
  jobStage: string;
  onGenerate: () => void;
  onCancel: () => void;
}

export function PromptDock({
  prompt,
  onPromptChange,
  models,
  selectedModelId,
  onModelChange,
  rigPresets,
  selectedRigPreset,
  onRigPresetChange,
  isRigged,
  isGenerating,
  jobProgress,
  jobStage,
  onGenerate,
  onCancel,
}: PromptDockProps) {
  const [openMenu, setOpenMenu] = useState<"model" | "rig" | null>(null);
  const dockRef = useRef<HTMLFormElement | null>(null);

  useEffect(() => {
    const onOutside = (e: MouseEvent) => {
      if (dockRef.current && !dockRef.current.contains(e.target as Node)) {
        setOpenMenu(null);
      }
    };
    window.addEventListener("mousedown", onOutside);
    return () => window.removeEventListener("mousedown", onOutside);
  }, []);

  const activeModel = models.find((m) => m.id === selectedModelId) ?? models[0];
  const activeRig = rigPresets.find((r) => r.id === selectedRigPreset) ?? rigPresets[0];

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (isGenerating) {
      onCancel();
      return;
    }
    if (!isRigged || !prompt.trim()) return;
    onGenerate();
  };

  return (
    <form ref={dockRef} className="prompt-dock glass-pill" onSubmit={handleSubmit}>
      {isGenerating && (
        <div className="dock-progress-track" aria-hidden="true">
          <div
            className="dock-progress-fill"
            style={{ width: `${Math.max(8, Math.round(jobProgress * 100))}%` }}
          />
        </div>
      )}

      <input
        type="text"
        className="prompt-input"
        aria-label="Motion prompt"
        value={prompt}
        onChange={(e) => onPromptChange(e.target.value)}
        placeholder={
          isRigged
            ? "Describe a 3D motion… (e.g. Walk forward and wave)"
            : "Import a rigged character to enable motion generation"
        }
        disabled={!isRigged || isGenerating}
        maxLength={500}
      />

      {isGenerating && (
        <span className="job-stage-tag mono">
          {jobStage} · {Math.round(jobProgress * 100)}%
        </span>
      )}

      <span className="dock-divider" aria-hidden="true" />

      {/* Model Checkpoint Selector */}
      <div className="dock-select-wrap">
        <button
          type="button"
          className="dock-select-btn"
          onClick={() => setOpenMenu((m) => (m === "model" ? null : "model"))}
          disabled={isGenerating}
          title="Select UniMate checkpoint"
        >
          <Sparkles size={12.5} strokeWidth={1.8} />
          <span>{activeModel?.short_label ?? "UniMate v3"}</span>
          <ChevronDown size={12} strokeWidth={1.8} />
        </button>

        {openMenu === "model" && (
          <div className="dock-menu" role="listbox" aria-label="UniMate model checkpoints">
            {models.map((m) => (
              <button
                key={m.id}
                type="button"
                role="option"
                aria-selected={m.id === selectedModelId}
                className={`dock-menu-item ${m.id === selectedModelId ? "selected" : ""}`}
                onClick={() => {
                  onModelChange(m.id);
                  setOpenMenu(null);
                }}
              >
                <div className="dock-menu-row">
                  <span>{m.label}</span>
                  {m.recommended && <span className="rec-badge">Best</span>}
                </div>
                <div className="dock-menu-desc mono">
                  {m.params} · ~{m.vram_gb.toFixed(1)} GB VRAM
                </div>
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Rig Mapping Preset Selector */}
      <div className="dock-select-wrap">
        <button
          type="button"
          className="dock-select-btn"
          onClick={() => setOpenMenu((m) => (m === "rig" ? null : "rig"))}
          disabled={isGenerating}
          title="Select target rig / skeleton mapping"
        >
          <UserRound size={12.5} strokeWidth={1.8} />
          <span>{activeRig?.short_label ?? "Auto"}</span>
          <ChevronDown size={12} strokeWidth={1.8} />
        </button>

        {openMenu === "rig" && (
          <div className="dock-menu" role="listbox" aria-label="Target rig presets">
            {rigPresets.map((r) => (
              <button
                key={r.id}
                type="button"
                role="option"
                aria-selected={r.id === selectedRigPreset}
                className={`dock-menu-item ${r.id === selectedRigPreset ? "selected" : ""}`}
                onClick={() => {
                  onRigPresetChange(r.id);
                  setOpenMenu(null);
                }}
              >
                <div className="dock-menu-row">
                  <span>{r.label}</span>
                </div>
                <div className="dock-menu-desc">{r.description}</div>
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Generate / Cancel Button */}
      {isGenerating ? (
        <button type="submit" className="generate-btn cancel">
          <Square size={11} fill="currentColor" strokeWidth={1.5} />
          <span>Cancel</span>
        </button>
      ) : (
        <button
          type="submit"
          className="generate-btn"
          disabled={!isRigged || !prompt.trim()}
        >
          <span>Generate</span>
          <ArrowUp size={13.5} strokeWidth={2.3} />
        </button>
      )}
    </form>
  );
}
