import * as THREE from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";

/**
 * Builds a clean, articulated 22-joint Mixamo-compatible clay mannequin
 * matching the minimalist studio aesthetic of the UniMate viewport.
 * All skin attributes use Uint16BufferAttribute + normalized weights for GLTFExporter safety.
 */
export function buildDemoHumanoid(): THREE.Group {
  const rootGroup = new THREE.Group();
  rootGroup.name = "DemoHumanoid";

  const makeBone = (name: string, x: number, y: number, z: number, parent?: THREE.Bone): THREE.Bone => {
    const bone = new THREE.Bone();
    bone.name = name;
    bone.position.set(x, y, z);
    if (parent) parent.add(bone);
    return bone;
  };

  // 22-joint humanoid hierarchy rooted at Hips (world height ~1.76m, feet grounded at y=0)
  const hips = makeBone("Hips", 0, 0.94, 0);
  const spine = makeBone("Spine", 0, 0.14, 0, hips);
  const spine1 = makeBone("Spine1", 0, 0.18, 0, spine);
  const neck = makeBone("Neck", 0, 0.22, 0, spine1);
  const head = makeBone("Head", 0, 0.12, 0, neck);

  const leftShoulder = makeBone("LeftShoulder", 0.08, 0.16, 0, spine1);
  const leftArm = makeBone("LeftArm", 0.11, -0.02, 0, leftShoulder);
  const leftForeArm = makeBone("LeftForeArm", 0.02, -0.25, 0.02, leftArm);
  const leftHand = makeBone("LeftHand", 0.01, -0.24, 0.02, leftForeArm);

  const rightShoulder = makeBone("RightShoulder", -0.08, 0.16, 0, spine1);
  const rightArm = makeBone("RightArm", -0.11, -0.02, 0, rightShoulder);
  const rightForeArm = makeBone("RightForeArm", -0.02, -0.25, 0.02, rightArm);
  const rightHand = makeBone("RightHand", -0.01, -0.24, 0.02, rightForeArm);

  const leftUpLeg = makeBone("LeftUpLeg", 0.105, -0.05, 0, hips);
  const leftLeg = makeBone("LeftLeg", 0, -0.41, 0, leftUpLeg);
  const leftFoot = makeBone("LeftFoot", 0, -0.41, 0.01, leftLeg);
  const leftToeBase = makeBone("LeftToeBase", 0, -0.04, 0.12, leftFoot);

  const rightUpLeg = makeBone("RightUpLeg", -0.105, -0.05, 0, hips);
  const rightLeg = makeBone("RightLeg", 0, -0.41, 0, rightUpLeg);
  const rightFoot = makeBone("RightFoot", 0, -0.41, 0.01, rightLeg);
  const rightToeBase = makeBone("RightToeBase", 0, -0.04, 0.12, rightFoot);

  // Subtle head top anchor bone (total 22 bones)
  const headTop = makeBone("HeadTop_End", 0, 0.16, 0, head);

  const bones: THREE.Bone[] = [
    hips,
    spine,
    spine1,
    neck,
    head,
    headTop,
    leftShoulder,
    leftArm,
    leftForeArm,
    leftHand,
    rightShoulder,
    rightArm,
    rightForeArm,
    rightHand,
    leftUpLeg,
    leftLeg,
    leftFoot,
    leftToeBase,
    rightUpLeg,
    rightLeg,
    rightFoot,
    rightToeBase,
  ];

  rootGroup.add(hips);
  rootGroup.updateMatrixWorld(true);

  const boneIndex = new Map<THREE.Bone, number>();
  bones.forEach((b, i) => boneIndex.set(b, i));

  const worldPos = (b: THREE.Bone) => b.getWorldPosition(new THREE.Vector3());

  const parts: THREE.BufferGeometry[] = [];

  const attachPart = (rawGeom: THREE.BufferGeometry, boneA: THREE.Bone, boneB?: THREE.Bone, blendB = 0) => {
    const geom = rawGeom.index ? rawGeom.toNonIndexed() : rawGeom.clone();
    rawGeom.dispose();
    const count = geom.attributes.position.count;
    const idxArray = new Uint16Array(count * 4);
    const wArray = new Float32Array(count * 4);
    const ia = boneIndex.get(boneA) ?? 0;
    const ib = boneB ? boneIndex.get(boneB) ?? ia : ia;

    for (let i = 0; i < count; i += 1) {
      const o = i * 4;
      idxArray[o] = ia;
      idxArray[o + 1] = ib;
      idxArray[o + 2] = 0;
      idxArray[o + 3] = 0;

      const wa = boneB ? 1 - blendB : 1;
      const wb = boneB ? blendB : 0;
      wArray[o] = wa;
      wArray[o + 1] = wb;
      wArray[o + 2] = 0;
      wArray[o + 3] = 0;
    }

    geom.setAttribute("skinIndex", new THREE.Uint16BufferAttribute(idxArray, 4));
    geom.setAttribute("skinWeight", new THREE.Float32BufferAttribute(wArray, 4));
    parts.push(geom);
  };

  const addCapsuleBetween = (a: THREE.Bone, b: THREE.Bone, radius: number, primary: THREE.Bone, scaleZ = 1.0) => {
    const pa = worldPos(a);
    const pb = worldPos(b);
    const dir = new THREE.Vector3().subVectors(pb, pa);
    const len = Math.max(dir.length() - radius * 0.4, 0.04);
    const mid = new THREE.Vector3().addVectors(pa, pb).multiplyScalar(0.5);
    const g = new THREE.CapsuleGeometry(radius, len, 6, 14);
    if (scaleZ !== 1.0) g.scale(1, 1, scaleZ);
    const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
    g.applyQuaternion(q);
    g.translate(mid.x, mid.y, mid.z);
    attachPart(g, primary);
  };

  // Pelvis / Hips block
  const pelvis = new THREE.CapsuleGeometry(0.115, 0.11, 8, 16);
  pelvis.rotateZ(Math.PI / 2);
  pelvis.scale(1.0, 0.85, 0.72);
  const pHips = worldPos(hips);
  pelvis.translate(pHips.x, pHips.y - 0.02, pHips.z);
  attachPart(pelvis, hips);

  // Sculpted torso capsule (chest + waist silhouette matching reference mannequin)
  const torso = new THREE.CapsuleGeometry(0.125, 0.25, 10, 18);
  torso.scale(1.12, 1.0, 0.76);
  const pSpineMid = worldPos(spine).lerp(worldPos(spine1), 0.65);
  torso.translate(pSpineMid.x, pSpineMid.y, pSpineMid.z);
  attachPart(torso, spine1, spine, 0.25);

  // Neck
  addCapsuleBetween(neck, head, 0.046, neck);

  // Head (sleek matte ovoid + subtle spatial visor band inspired by reference)
  const headGeo = new THREE.SphereGeometry(0.108, 20, 16);
  headGeo.scale(0.88, 1.12, 0.96);
  const pHead = worldPos(head);
  headGeo.translate(pHead.x, pHead.y + 0.07, pHead.z + 0.01);
  attachPart(headGeo, head);

  // Arms
  addCapsuleBetween(leftArm, leftForeArm, 0.046, leftArm);
  addCapsuleBetween(leftForeArm, leftHand, 0.039, leftForeArm);
  const lHandGeo = new THREE.SphereGeometry(0.036, 12, 10);
  lHandGeo.scale(0.8, 1.25, 0.6);
  const pLHand = worldPos(leftHand);
  lHandGeo.translate(pLHand.x, pLHand.y - 0.02, pLHand.z);
  attachPart(lHandGeo, leftHand);

  addCapsuleBetween(rightArm, rightForeArm, 0.046, rightArm);
  addCapsuleBetween(rightForeArm, rightHand, 0.039, rightForeArm);
  const rHandGeo = new THREE.SphereGeometry(0.036, 12, 10);
  rHandGeo.scale(0.8, 1.25, 0.6);
  const pRHand = worldPos(rightHand);
  rHandGeo.translate(pRHand.x, pRHand.y - 0.02, pRHand.z);
  attachPart(rHandGeo, rightHand);

  // Legs
  addCapsuleBetween(leftUpLeg, leftLeg, 0.068, leftUpLeg, 0.95);
  addCapsuleBetween(leftLeg, leftFoot, 0.052, leftLeg, 0.95);
  const lFootGeo = new THREE.BoxGeometry(0.088, 0.058, 0.21);
  const pLFoot = worldPos(leftFoot);
  lFootGeo.translate(pLFoot.x, 0.029, pLFoot.z + 0.055);
  attachPart(lFootGeo, leftFoot);

  addCapsuleBetween(rightUpLeg, rightLeg, 0.068, rightUpLeg, 0.95);
  addCapsuleBetween(rightLeg, rightFoot, 0.052, rightLeg, 0.95);
  const rFootGeo = new THREE.BoxGeometry(0.088, 0.058, 0.21);
  const pRFoot = worldPos(rightFoot);
  rFootGeo.translate(pRFoot.x, 0.029, pRFoot.z + 0.055);
  attachPart(rFootGeo, rightFoot);

  const merged = mergeGeometries(parts, false);
  parts.forEach((p) => p.dispose());
  if (!merged) {
    throw new Error("Failed to build demo humanoid geometry.");
  }
  merged.computeVertexNormals();

  const material = new THREE.MeshStandardMaterial({
    color: new THREE.Color("#8d96a3"),
    roughness: 0.72,
    metalness: 0.08,
  });

  const skinnedMesh = new THREE.SkinnedMesh(merged, material);
  skinnedMesh.name = "MannequinBody";
  skinnedMesh.frustumCulled = false;
  rootGroup.add(skinnedMesh);

  // Subtle dark visor strip rigidly skinned to head for clear facing direction
  const visorGeo = new THREE.BoxGeometry(0.145, 0.028, 0.045);
  const visorNonIdx = visorGeo.index ? visorGeo.toNonIndexed() : visorGeo;
  if (visorNonIdx !== visorGeo) visorGeo.dispose();
  const vCount = visorNonIdx.attributes.position.count;
  const vIdx = new Uint16Array(vCount * 4);
  const vW = new Float32Array(vCount * 4);
  const headBoneIdx = boneIndex.get(head) ?? 4;
  for (let i = 0; i < vCount; i += 1) {
    vIdx[i * 4] = headBoneIdx;
    vW[i * 4] = 1;
  }
  visorNonIdx.setAttribute("skinIndex", new THREE.Uint16BufferAttribute(vIdx, 4));
  visorNonIdx.setAttribute("skinWeight", new THREE.Float32BufferAttribute(vW, 4));
  visorNonIdx.translate(pHead.x, pHead.y + 0.082, pHead.z + 0.095);

  const visorMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color("#1f2630"),
    roughness: 0.35,
    metalness: 0.25,
  });
  const visorMesh = new THREE.SkinnedMesh(visorNonIdx, visorMat);
  visorMesh.name = "MannequinVisor";
  visorMesh.frustumCulled = false;
  rootGroup.add(visorMesh);

  // Keep hips (bones[0]) as a sibling under rootGroup (standard glTF 2.0 skeleton layout)
  rootGroup.updateMatrixWorld(true);
  const skeleton = new THREE.Skeleton(bones);
  skinnedMesh.bind(skeleton);
  visorMesh.bind(skeleton);
  rootGroup.updateMatrixWorld(true);
  return rootGroup;
}
