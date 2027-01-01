import * as THREE from "three";
import type {
  BoneNodeSummary,
  RigPresetId,
  RigValidationResult,
  SkeletonMetadata,
} from "../types/unimate";

export interface ExtractedRigData {
  validation: RigValidationResult;
  metadata: SkeletonMetadata;
  bones: THREE.Bone[];
  skinnedMeshes: THREE.SkinnedMesh[];
  meshes: THREE.Mesh[];
  restLocalPos: Map<string, THREE.Vector3>;
  restLocalQuat: Map<string, THREE.Quaternion>;
}

function detectConvention(names: string[]): {
  convention: string;
  label: string;
  preset: RigPresetId;
} {
  const joined = names.join(" ").toLowerCase();
  const hasMixamoPrefix = names.some((n) => n.toLowerCase().includes("mixamorig"));
  if (hasMixamoPrefix) {
    return { convention: "mixamo", label: "Mixamo", preset: "humanoid_mixamo" };
  }
  if (names.some((n) => n.toLowerCase().startsWith("j_bip_"))) {
    return { convention: "vrm_humanoid", label: "VRM", preset: "humanoid_vrm" };
  }
  if (names.some((n) => n.toLowerCase().startsWith("def-"))) {
    return { convention: "rigify", label: "Rigify", preset: "humanoid_vrm" };
  }
  if (
    joined.includes("pelvis") &&
    (joined.includes("upperarm_l") || joined.includes("thigh_l") || joined.includes("clavicle_l"))
  ) {
    return { convention: "unreal", label: "Unreal", preset: "humanoid_mixamo" };
  }
  if (joined.includes("wing")) {
    return { convention: "avian", label: "Avian", preset: "avian" };
  }
  if (
    joined.includes("frontleftleg") ||
    joined.includes("hindleg") ||
    joined.includes("foreleg") ||
    (joined.includes("tail") && joined.includes("backleft"))
  ) {
    return { convention: "quadruped", label: "Quadruped", preset: "quadruped" };
  }
  if (
    (joined.includes("hips") || joined.includes("pelvis")) &&
    (joined.includes("leftarm") || joined.includes("leftupleg") || joined.includes("left_arm"))
  ) {
    return { convention: "mixamo", label: "Humanoid", preset: "humanoid_mixamo" };
  }
  if (names.length >= 2) {
    return { convention: "generic_rigged", label: "Generic", preset: "arbitrary" };
  }
  return { convention: "unrigged", label: "Unrigged", preset: "auto" };
}

function collectOrderedBones(root: THREE.Object3D): {
  bones: THREE.Bone[];
  skinnedMeshes: THREE.SkinnedMesh[];
  meshes: THREE.Mesh[];
  triangleCount: number;
} {
  const skinnedMeshes: THREE.SkinnedMesh[] = [];
  const meshes: THREE.Mesh[] = [];
  const seenBones = new Set<THREE.Bone>();
  const rawBones: THREE.Bone[] = [];
  let triangleCount = 0;

  root.traverse((obj) => {
    if ((obj as THREE.SkinnedMesh).isSkinnedMesh) {
      const sm = obj as THREE.SkinnedMesh;
      skinnedMeshes.push(sm);
      meshes.push(sm);
      if (sm.skeleton) {
        for (const b of sm.skeleton.bones) {
          if (b && !seenBones.has(b)) {
            seenBones.add(b);
            rawBones.push(b);
          }
        }
      }
    } else if ((obj as THREE.Mesh).isMesh && !obj.name.startsWith("__unimate_")) {
      meshes.push(obj as THREE.Mesh);
    }

    if ((obj as THREE.Mesh).isMesh && !obj.name.startsWith("__unimate_")) {
      const geom = (obj as THREE.Mesh).geometry;
      if (geom) {
        if (geom.index) {
          triangleCount += Math.floor(geom.index.count / 3);
        } else if (geom.attributes.position) {
          triangleCount += Math.floor(geom.attributes.position.count / 3);
        }
      }
    }

    if ((obj as THREE.Bone).isBone && !seenBones.has(obj as THREE.Bone)) {
      seenBones.add(obj as THREE.Bone);
      rawBones.push(obj as THREE.Bone);
    }
  });

  // Topological sort so every parent bone always precedes its children
  const boneSet = new Set(rawBones);
  const visited = new Set<THREE.Bone>();
  const ordered: THREE.Bone[] = [];

  const visit = (bone: THREE.Bone) => {
    if (visited.has(bone)) return;
    const parent = bone.parent;
    if (parent && (parent as THREE.Bone).isBone && boneSet.has(parent as THREE.Bone)) {
      visit(parent as THREE.Bone);
    }
    visited.add(bone);
    ordered.push(bone);
  };

  for (const b of rawBones) {
    visit(b);
  }

  return { bones: ordered, skinnedMeshes, meshes, triangleCount };
}

function ensureUniqueBoneNames(bones: THREE.Bone[]): void {
  const used = new Set<string>();
  bones.forEach((bone, idx) => {
    const base = (bone.name || `Bone_${idx}`).trim().replace(/[[\].:/]/g, "_") || `Bone_${idx}`;
    let candidate = base;
    let suffix = 1;
    while (used.has(candidate)) {
      candidate = `${base}_${suffix}`;
      suffix += 1;
    }
    bone.name = candidate;
    used.add(candidate);
  });
}

export function extractAndValidateRig(
  root: THREE.Object3D,
  assetName: string,
  sourceFormat: "glb" | "gltf" | "fbx" | "builtin",
  scaleFactor = 1.0,
): ExtractedRigData {
  root.updateMatrixWorld(true);
  const { bones, skinnedMeshes, meshes, triangleCount } = collectOrderedBones(root);
  ensureUniqueBoneNames(bones);

  const restLocalPos = new Map<string, THREE.Vector3>();
  const restLocalQuat = new Map<string, THREE.Quaternion>();

  if (bones.length < 2) {
    const validation: RigValidationResult = {
      isRigged: false,
      boneCount: bones.length,
      meshCount: meshes.length,
      triangleCount,
      rootJoint: bones[0]?.name ?? "",
      detectedConvention: "unrigged",
      conventionLabel: "Unrigged",
      recommendedPreset: "auto",
      warning:
        bones.length === 0
          ? "No active skeleton or bones found. UniMate requires a rigged mesh to synthesize motion."
          : "Only 1 bone detected. At least 2 connected joints are required for animation.",
      bonesTree: bones.map((b, index) => ({ index, name: b.name, parentIndex: -1, depth: 0 })),
    };

    return {
      validation,
      metadata: {
        asset_name: assetName,
        source_format: sourceFormat,
        bone_count: bones.length,
        root_joint: validation.rootJoint,
        detected_convention: "unrigged",
        scale_factor: scaleFactor,
        joint_names: bones.map((b) => b.name),
        parents: bones.map(() => -1),
        rest_positions: [],
        rest_local_positions: [],
        rest_local_quaternions: [],
      },
      bones,
      skinnedMeshes,
      meshes,
      restLocalPos,
      restLocalQuat,
    };
  }

  const indexByBone = new Map<THREE.Bone, number>();
  bones.forEach((b, idx) => indexByBone.set(b, idx));

  const jointNames: string[] = [];
  const parents: number[] = [];
  const restPositions: number[][] = [];
  const restLocalPositions: number[][] = [];
  const restLocalQuaternions: number[][] = [];
  const depths: number[] = new Array(bones.length).fill(0);
  const worldPos = new THREE.Vector3();

  bones.forEach((bone, idx) => {
    const name = bone.name;
    jointNames.push(name);

    const parentIdx =
      bone.parent && indexByBone.has(bone.parent as THREE.Bone)
        ? indexByBone.get(bone.parent as THREE.Bone)!
        : -1;
    parents.push(parentIdx);
    depths[idx] = parentIdx === -1 ? 0 : depths[parentIdx] + 1;

    bone.getWorldPosition(worldPos);
    restPositions.push([
      Number(worldPos.x.toFixed(5)),
      Number(worldPos.y.toFixed(5)),
      Number(worldPos.z.toFixed(5)),
    ]);

    restLocalPositions.push([
      Number(bone.position.x.toFixed(5)),
      Number(bone.position.y.toFixed(5)),
      Number(bone.position.z.toFixed(5)),
    ]);
    restLocalQuaternions.push([
      Number(bone.quaternion.x.toFixed(5)),
      Number(bone.quaternion.y.toFixed(5)),
      Number(bone.quaternion.z.toFixed(5)),
      Number(bone.quaternion.w.toFixed(5)),
    ]);

    restLocalPos.set(name, bone.position.clone());
    restLocalQuat.set(name, bone.quaternion.clone());
  });

  const rootIdx = parents.indexOf(-1);
  const rootJoint = jointNames[rootIdx >= 0 ? rootIdx : 0];
  const { convention, label, preset } = detectConvention(jointNames);

  const bonesTree: BoneNodeSummary[] = bones.map((b, index) => ({
    index,
    name: b.name,
    parentIndex: parents[index],
    depth: depths[index],
  }));

  const hasSkinned = skinnedMeshes.length > 0;
  const validation: RigValidationResult = {
    isRigged: true,
    boneCount: bones.length,
    meshCount: meshes.length,
    triangleCount,
    rootJoint,
    detectedConvention: convention,
    conventionLabel: label,
    recommendedPreset: preset,
    warning: hasSkinned
      ? null
      : "Bone hierarchy detected without a SkinnedMesh. Skeleton preview will animate.",
    bonesTree,
  };

  return {
    validation,
    metadata: {
      asset_name: assetName,
      source_format: sourceFormat,
      bone_count: bones.length,
      root_joint: rootJoint,
      detected_convention: convention,
      scale_factor: Number(scaleFactor.toFixed(6)),
      joint_names: jointNames,
      parents,
      rest_positions: restPositions,
      rest_local_positions: restLocalPositions,
      rest_local_quaternions: restLocalQuaternions,
    },
    bones,
    skinnedMeshes,
    meshes,
    restLocalPos,
    restLocalQuat,
  };
}
