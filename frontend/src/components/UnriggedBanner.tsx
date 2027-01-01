import { AlertTriangle } from "lucide-react";
import type { RigValidationResult } from "../types/unimate";

interface UnriggedBannerProps {
  rig: RigValidationResult;
  onLoadFallback: () => void;
}

export function UnriggedBanner({ rig, onLoadFallback }: UnriggedBannerProps) {
  return (
    <div className="unrigged-banner" role="alert">
      <div className="unrigged-text">
        <AlertTriangle size={16} strokeWidth={1.9} style={{ flexShrink: 0 }} />
        <div>
          <strong>Unrigged mesh — generation blocked.</strong>{" "}
          {rig.warning ?? "Attach a skeleton with at least 2 connected bones."}
          <span className="unrigged-meta mono">
            {rig.meshCount} mesh(es) · {rig.triangleCount.toLocaleString()} tris · {rig.boneCount} bones
          </span>
        </div>
      </div>
      <button type="button" className="unrigged-cta" onClick={onLoadFallback}>
        Load Demo Humanoid
      </button>
    </div>
  );
}
