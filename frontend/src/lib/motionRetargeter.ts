import * as THREE from "three";
import type { MotionPayload } from "../types/unimate";
import type { LoadedModelAsset } from "./modelLoader";

function stripPrefix(name: string): string {
  const afterColon = name.includes(":") ? name.split(":").pop()! : name;
  const afterPipe = afterColon.includes("|") ? afterColon.split("|").pop()! : afterColon;
  return afterPipe
    .replace(/^(def-|org-|mch-|bip\d+[\s_]+|j_bip_[cl]_?)/i, "")
    .replace(/[^a-z0-9]/gi, "")
    .toLowerCase();
}

function buildBoneLookup(bones: THREE.Bone[]): {
  exact: Map<string, THREE.Bone>;
  stripped: Map<string, THREE.Bone>;
} {
  const exact = new Map<string, THREE.Bone>();
  const stripped = new Map<string, THREE.Bone>();
  for (const bone of bones) {
    exact.set(bone.name, bone);
    const key = stripPrefix(bone.name);
    if (key && !stripped.has(key)) {
      stripped.set(key, bone);
    }
  }
  return { exact, stripped };
}

export function buildAnimationClip(
  payload: MotionPayload,
  asset: LoadedModelAsset,
): THREE.AnimationClip {
  const { exact, stripped } = buildBoneLookup(asset.bones);
  const tracks: THREE.KeyframeTrack[] = [];
  const times = payload.times;
  const numFrames = payload.num_frames;

  const qRest = new THREE.Quaternion();
  const qDelta = new THREE.Quaternion();
  const qFinal = new THREE.Quaternion();

  // Rotation tracks
  for (const [rawJointName, flatQuats] of Object.entries(payload.rotations)) {
    const bone = exact.get(rawJointName) ?? stripped.get(stripPrefix(rawJointName));
    if (!bone) continue;
    if (flatQuats.length < numFrames * 4) continue;

    const values = new Float32Array(numFrames * 4);
    const rest = asset.restLocalQuat.get(bone.name) ?? bone.quaternion;
    qRest.copy(rest);

    for (let f = 0; f < numFrames; f += 1) {
      const o = f * 4;
      qDelta.set(flatQuats[o], flatQuats[o + 1], flatQuats[o + 2], flatQuats[o + 3]).normalize();
      if (payload.rotation_space === "delta") {
        qFinal.copy(qRest).multiply(qDelta).normalize();
      } else {
        qFinal.copy(qDelta);
      }
      values[o] = qFinal.x;
      values[o + 1] = qFinal.y;
      values[o + 2] = qFinal.z;
      values[o + 3] = qFinal.w;
    }

    tracks.push(new THREE.QuaternionKeyframeTrack(`${bone.name}.quaternion`, times, values));
  }

  // Root translation track (converted from studio meters to bone parent local space)
  const rootBone =
    exact.get(payload.root_joint) ??
    stripped.get(stripPrefix(payload.root_joint)) ??
    asset.bones[0];

  if (rootBone && payload.root_positions.length >= numFrames * 3) {
    const restPos = asset.restLocalPos.get(rootBone.name) ?? rootBone.position;
    const invParentQuat = new THREE.Quaternion();
    if (rootBone.parent) {
      rootBone.parent.updateWorldMatrix(true, false);
      rootBone.parent.getWorldQuaternion(invParentQuat).invert();
    }

    const invScale = 1.0 / Math.max(asset.scaleFactor, 1e-4);
    const posValues = new Float32Array(numFrames * 3);
    const delta = new THREE.Vector3();

    for (let f = 0; f < numFrames; f += 1) {
      const o = f * 3;
      delta.set(
        payload.root_positions[o] * invScale,
        payload.root_positions[o + 1] * invScale,
        payload.root_positions[o + 2] * invScale,
      );
      delta.applyQuaternion(invParentQuat);
      posValues[o] = restPos.x + delta.x;
      posValues[o + 1] = restPos.y + delta.y;
      posValues[o + 2] = restPos.z + delta.z;
    }

    tracks.push(new THREE.VectorKeyframeTrack(`${rootBone.name}.position`, times, posValues));
  }

  const clipName = payload.clip_name || "unimate_motion";
  const clip = new THREE.AnimationClip(clipName, payload.duration, tracks);
  clip.optimize();
  return clip;
}
