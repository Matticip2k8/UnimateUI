import { Pause, Play, Repeat } from "lucide-react";
import type { PlaybackState } from "../types/unimate";

interface PlaybackBarProps {
  playback: PlaybackState;
  onTogglePlay: () => void;
  onSeek: (timeSeconds: number) => void;
  onToggleLoop: () => void;
}

export function PlaybackBar({
  playback,
  onTogglePlay,
  onSeek,
  onToggleLoop,
}: PlaybackBarProps) {
  const frameIndex = playback.hasClip
    ? Math.min(
        playback.totalFrames,
        Math.max(1, Math.round(playback.currentTime * playback.fps) + 1),
      )
    : 0;
  const frameStr = String(frameIndex).padStart(2, "0");

  return (
    <div
      className={`playback-capsule glass-pill ${playback.hasClip ? "" : "idle"}`}
      aria-label="Animation playback controls"
    >
      <button
        type="button"
        className="play-btn"
        onClick={onTogglePlay}
        disabled={!playback.hasClip}
        aria-label={playback.isPlaying ? "Pause animation" : "Play animation"}
      >
        {playback.isPlaying ? (
          <Pause size={11.5} fill="currentColor" strokeWidth={1.5} />
        ) : (
          <Play size={11.5} fill="currentColor" strokeWidth={1.5} style={{ marginLeft: 1 }} />
        )}
      </button>

      <div className="scrubber-wrap">
        <input
          type="range"
          className="scrubber"
          aria-label="Animation timeline scrubber"
          min={0}
          max={playback.hasClip ? playback.duration : 1}
          step={0.01}
          value={playback.hasClip ? playback.currentTime : 0}
          disabled={!playback.hasClip}
          onChange={(e) => onSeek(Number(e.target.value))}
        />
      </div>

      <div className="playback-readout mono">
        {frameStr} <span>/ {playback.totalFrames}f</span>
      </div>

      <div
        className="fps-chip mono"
        title={`Clip rate: ${playback.fps} FPS · Viewport render: ${playback.renderFps} FPS`}
      >
        {playback.fps} FPS
      </div>

      <button
        type="button"
        className={`icon-btn ${playback.loop ? "active" : ""}`}
        style={{ width: 24, height: 24 }}
        onClick={onToggleLoop}
        title="Toggle loop playback"
        aria-label="Toggle loop playback"
      >
        <Repeat size={12.5} strokeWidth={1.8} />
      </button>
    </div>
  );
}
