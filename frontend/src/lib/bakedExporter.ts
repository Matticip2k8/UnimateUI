import * as THREE from "three";
import { GLTFExporter } from "three/examples/jsm/exporters/GLTFExporter.js";
import type { MotionPayload } from "../types/unimate";
import type { LoadedModelAsset } from "./modelLoader";

function sanitizeFilename(raw: string): string {
  return raw.toLowerCase().replace(/[^a-z0-9_-]+/g, "_").replace(/^_+|_+$/g, "") || "unimate_asset";
}

function triggerDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.style.display = "none";
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/**
 * Exports the loaded rig + mesh with the baked AnimationClip embedded in a binary .glb.
 * Temporarily resets bones to clean rest pose during serialization so bind transforms remain pristine.
 */
export async function exportBakedGlb(
  asset: LoadedModelAsset,
  clip: THREE.AnimationClip,
  mixer: THREE.AnimationMixer | null,
): Promise<string> {
  const savedTime = mixer ? mixer.time : 0;
  const savedBoneStates = asset.bones.map((bone) => ({
    bone,
    pos: bone.position.clone(),
    quat: bone.quaternion.clone(),
    scale: bone.scale.clone(),
  }));

  // Reset bones to rest pose prior to GLTFExporter serialization
  for (const bone of asset.bones) {
    const restP = asset.restLocalPos.get(bone.name);
    const restQ = asset.restLocalQuat.get(bone.name);
    if (restP) bone.position.copy(restP);
    if (restQ) bone.quaternion.copy(restQ);
  }
  asset.modelRoot.updateMatrixWorld(true);
  for (const sm of asset.skinnedMeshes) {
    sm.skeleton?.update();
  }

  // Ensure legacy FBX materials (Phong/Lambert) serialize cleanly as glTF PBR Standard materials
  const swappedMaterials: Array<{ mesh: THREE.Mesh; original: THREE.Material | THREE.Material[] }> = [];
  const tempMaterials: THREE.Material[] = [];

  asset.modelRoot.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (!mesh.isMesh) return;
    if (!Array.isArray(mesh.material)) {
      const m = mesh.material;
      if (m instanceof THREE.MeshPhongMaterial || m instanceof THREE.MeshLambertMaterial) {
        const std = new THREE.MeshStandardMaterial({
          name: m.name,
          color: m.color.clone(),
          map: m.map ?? null,
          roughness: 0.72,
          metalness: 0.06,
        });
        swappedMaterials.push({ mesh, original: m });
        tempMaterials.push(std);
        mesh.material = std;
      }
    }
  });

  const exporter = new GLTFExporter();
  try {
    const glbBuffer = await new Promise<ArrayBuffer>((resolve, reject) => {
      exporter.parse(
        asset.modelRoot,
        (result) => {
          if (result instanceof ArrayBuffer) {
            resolve(result);
          } else {
            const json = JSON.stringify(result);
            resolve(new TextEncoder().encode(json).buffer);
          }
        },
        (err) => reject(err instanceof Error ? err : new Error("GLB export failed.")),
        {
          binary: true,
          animations: [clip],
          onlyVisible: false,
        },
      );
    });

    const filename = `${sanitizeFilename(asset.assetName)}_${sanitizeFilename(clip.name)}_baked.glb`;
    const blob = new Blob([glbBuffer], { type: "model/gltf-binary" });
    triggerDownload(blob, filename);
    return filename;
  } finally {
    // Restore original materials, bone transforms, and animation playback position
    for (const swap of swappedMaterials) {
      swap.mesh.material = swap.original;
    }
    for (const mat of tempMaterials) {
      mat.dispose();
    }
    for (const st of savedBoneStates) {
      st.bone.position.copy(st.pos);
      st.bone.quaternion.copy(st.quat);
      st.bone.scale.copy(st.scale);
    }
    asset.modelRoot.updateMatrixWorld(true);
    for (const sm of asset.skinnedMeshes) {
      sm.skeleton?.update();
    }
    if (mixer) {
      mixer.setTime(savedTime);
    }
  }
}

export function exportMotionJson(payload: MotionPayload): string {
  const filename = `${sanitizeFilename(payload.clip_name)}_motion.json`;
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  triggerDownload(blob, filename);
  return filename;
}
