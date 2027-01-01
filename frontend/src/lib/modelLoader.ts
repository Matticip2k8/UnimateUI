import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { FBXLoader } from "three/examples/jsm/loaders/FBXLoader.js";
import { buildDemoHumanoid } from "./demoHumanoid";
import { extractAndValidateRig, type ExtractedRigData } from "./rigValidator";

export interface LoadedModelAsset extends ExtractedRigData {
  wrapperGroup: THREE.Group;
  modelRoot: THREE.Object3D;
  assetName: string;
  sourceFormat: "glb" | "gltf" | "fbx" | "builtin";
  scaleFactor: number;
  figureHeight: number;
}

const TEXTURE_SLOTS = [
  "map",
  "normalMap",
  "roughnessMap",
  "metalnessMap",
  "emissiveMap",
  "aoMap",
  "alphaMap",
  "bumpMap",
  "specularMap",
  "envMap",
] as const;

export function disposeObject3D(root: THREE.Object3D): void {
  const disposedGeoms = new Set<THREE.BufferGeometry>();
  const disposedMats = new Set<THREE.Material>();
  const disposedTexs = new Set<THREE.Texture>();

  root.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (mesh.geometry && !disposedGeoms.has(mesh.geometry)) {
      disposedGeoms.add(mesh.geometry);
      mesh.geometry.dispose();
    }
    const mats = Array.isArray(mesh.material) ? mesh.material : mesh.material ? [mesh.material] : [];
    for (const mat of mats) {
      if (!disposedMats.has(mat)) {
        disposedMats.add(mat);
        const rec = mat as unknown as Record<string, unknown>;
        for (const slot of TEXTURE_SLOTS) {
          const tex = rec[slot];
          if (tex instanceof THREE.Texture && !disposedTexs.has(tex)) {
            disposedTexs.add(tex);
            tex.dispose();
          }
        }
        mat.dispose();
      }
    }
  });
}

function normalizeModelPlacement(modelRoot: THREE.Object3D): {
  wrapperGroup: THREE.Group;
  scaleFactor: number;
  figureHeight: number;
} {
  const wrapperGroup = new THREE.Group();
  wrapperGroup.name = "__unimate_asset_wrapper";
  wrapperGroup.add(modelRoot);
  wrapperGroup.updateMatrixWorld(true);

  const box = new THREE.Box3().setFromObject(modelRoot);
  const size = new THREE.Vector3();
  const center = new THREE.Vector3();
  box.getSize(size);
  box.getCenter(center);

  const maxDim = Math.max(size.x, size.y, size.z, 0.001);
  const targetHeight = 1.75;
  const rawRef = size.y > 0.05 * maxDim ? size.y : maxDim;
  const scaleFactor = targetHeight / Math.max(rawRef, 0.001);

  wrapperGroup.scale.setScalar(scaleFactor);
  wrapperGroup.updateMatrixWorld(true);

  // Recenter X/Z around studio origin and ground bottom cleanly at y = 0
  const scaledBox = new THREE.Box3().setFromObject(wrapperGroup);
  const scaledCenter = new THREE.Vector3();
  scaledBox.getCenter(scaledCenter);
  wrapperGroup.position.x -= scaledCenter.x;
  wrapperGroup.position.z -= scaledCenter.z;
  wrapperGroup.position.y -= scaledBox.min.y;
  wrapperGroup.updateMatrixWorld(true);

  const finalSize = new THREE.Vector3();
  scaledBox.getSize(finalSize);
  return {
    wrapperGroup,
    scaleFactor,
    figureHeight: Math.max(finalSize.y, 0.5),
  };
}

export function createDemoHumanoidAsset(): LoadedModelAsset {
  const modelRoot = buildDemoHumanoid();
  const { wrapperGroup, scaleFactor, figureHeight } = normalizeModelPlacement(modelRoot);
  const extracted = extractAndValidateRig(wrapperGroup, "demo_humanoid", "builtin", scaleFactor);
  return {
    ...extracted,
    wrapperGroup,
    modelRoot,
    assetName: "demo_humanoid",
    sourceFormat: "builtin",
    scaleFactor,
    figureHeight,
  };
}

export async function loadModelFromFile(file: File): Promise<LoadedModelAsset> {
  const ext = file.name.split(".").pop()?.toLowerCase() ?? "";
  if (ext !== "glb" && ext !== "gltf" && ext !== "fbx") {
    throw new Error(`Unsupported file type ".${ext}". Please upload a .glb, .gltf, or .fbx asset.`);
  }

  const baseName = file.name.replace(/\.[^/.]+$/, "") || "uploaded_model";
  const buffer = await file.arrayBuffer();
  let modelRoot: THREE.Object3D;

  if (ext === "fbx") {
    const loader = new FBXLoader();
    modelRoot = loader.parse(buffer, "");
  } else {
    const loader = new GLTFLoader();
    const gltf = await new Promise<{ scene: THREE.Group }>((resolve, reject) => {
      loader.parse(
        buffer,
        "",
        (parsed) => resolve(parsed),
        (err) => reject(err instanceof Error ? err : new Error("Failed to parse glTF/GLB file.")),
      );
    });
    modelRoot = gltf.scene;
  }

  // Keep imported meshes opaque for crisp Hybrid rig overlay depth handling
  modelRoot.traverse((obj) => {
    if ((obj as THREE.Mesh).isMesh) {
      const m = obj as THREE.Mesh;
      m.frustumCulled = false;
    }
  });

  const { wrapperGroup, scaleFactor, figureHeight } = normalizeModelPlacement(modelRoot);
  const sourceFormat = ext as "glb" | "gltf" | "fbx";
  const extracted = extractAndValidateRig(wrapperGroup, baseName, sourceFormat, scaleFactor);

  return {
    ...extracted,
    wrapperGroup,
    modelRoot,
    assetName: baseName,
    sourceFormat,
    scaleFactor,
    figureHeight,
  };
}
