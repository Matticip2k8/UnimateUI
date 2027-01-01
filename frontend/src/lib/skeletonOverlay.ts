import * as THREE from "three";
import type { ThemeMode, ViewportDisplayMode } from "../types/unimate";

export class SkeletonOverlay {
  readonly group = new THREE.Group();
  private jointGeom: THREE.SphereGeometry;
  private jointMat: THREE.MeshBasicMaterial;
  private lineMat: THREE.LineBasicMaterial;
  private jointMesh: THREE.InstancedMesh | null = null;
  private lineSegments: THREE.LineSegments | null = null;
  private lineGeom: THREE.BufferGeometry | null = null;
  private linePositions: Float32Array | null = null;

  private bones: THREE.Bone[] = [];
  private bonePairs: Array<[number, number]> = [];
  private jointScale = 1.0;

  // Scratch objects reused every frame (zero GC allocations during animation playback)
  private readonly _posA = new THREE.Vector3();
  private readonly _posB = new THREE.Vector3();
  private readonly _mat4 = new THREE.Matrix4();
  private readonly _quat = new THREE.Quaternion();
  private readonly _scaleVec = new THREE.Vector3();

  private mode: ViewportDisplayMode = "hybrid";
  private theme: ThemeMode = "dark";

  constructor() {
    this.group.name = "__unimate_skeleton_overlay";
    this.jointGeom = new THREE.SphereGeometry(0.024, 10, 8);
    this.jointMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color("#b4f3ff"),
      transparent: true,
      opacity: 0.9,
      depthTest: false,
      depthWrite: false,
    });
    this.lineMat = new THREE.LineBasicMaterial({
      color: new THREE.Color("#73e2ff"),
      transparent: true,
      opacity: 0.78,
      depthTest: false,
      depthWrite: false,
    });
  }

  setSkeleton(bones: THREE.Bone[], figureHeight = 1.75): void {
    this.clearMeshes();
    this.bones = bones;
    this.bonePairs = [];
    if (bones.length === 0) return;

    const indexByBone = new Map<THREE.Bone, number>();
    bones.forEach((b, idx) => indexByBone.set(b, idx));

    for (let i = 0; i < bones.length; i += 1) {
      const parent = bones[i].parent;
      if (parent && indexByBone.has(parent as THREE.Bone)) {
        this.bonePairs.push([indexByBone.get(parent as THREE.Bone)!, i]);
      }
    }

    this.jointScale = THREE.MathUtils.clamp(figureHeight / 1.75, 0.35, 2.0);
    this._scaleVec.setScalar(this.jointScale);

    this.jointMesh = new THREE.InstancedMesh(this.jointGeom, this.jointMat, bones.length);
    this.jointMesh.frustumCulled = false;
    this.jointMesh.renderOrder = 11;
    this.group.add(this.jointMesh);

    if (this.bonePairs.length > 0) {
      this.linePositions = new Float32Array(this.bonePairs.length * 2 * 3);
      this.lineGeom = new THREE.BufferGeometry();
      this.lineGeom.setAttribute("position", new THREE.BufferAttribute(this.linePositions, 3));
      this.lineSegments = new THREE.LineSegments(this.lineGeom, this.lineMat);
      this.lineSegments.frustumCulled = false;
      this.lineSegments.renderOrder = 10;
      this.group.add(this.lineSegments);
    }

    this.applyAppearance();
    this.update();
  }

  setMode(mode: ViewportDisplayMode): void {
    this.mode = mode;
    this.applyAppearance();
  }

  setTheme(theme: ThemeMode): void {
    this.theme = theme;
    this.applyAppearance();
  }

  private applyAppearance(): void {
    const visible = this.mode !== "clay" && this.bones.length > 0;
    this.group.visible = visible;
    if (!visible) return;

    if (this.theme === "dark") {
      this.jointMat.color.set("#b9f5ff");
      this.lineMat.color.set("#6de2ff");
    } else {
      this.jointMat.color.set("#0284c7");
      this.lineMat.color.set("#0369a1");
    }

    if (this.mode === "rig") {
      this.jointMat.opacity = 1.0;
      this.lineMat.opacity = 0.96;
      this._scaleVec.setScalar(this.jointScale * 1.15);
    } else {
      this.jointMat.opacity = this.theme === "dark" ? 0.88 : 0.82;
      this.lineMat.opacity = this.theme === "dark" ? 0.72 : 0.75;
      this._scaleVec.setScalar(this.jointScale);
    }
  }

  update(): void {
    if (!this.group.visible || !this.jointMesh || this.bones.length === 0) return;

    for (let i = 0; i < this.bones.length; i += 1) {
      this.bones[i].getWorldPosition(this._posA);
      this._mat4.compose(this._posA, this._quat, this._scaleVec);
      this.jointMesh.setMatrixAt(i, this._mat4);
    }
    this.jointMesh.instanceMatrix.needsUpdate = true;

    if (this.linePositions && this.lineGeom) {
      for (let i = 0; i < this.bonePairs.length; i += 1) {
        const [pIdx, cIdx] = this.bonePairs[i];
        this.bones[pIdx].getWorldPosition(this._posA);
        this.bones[cIdx].getWorldPosition(this._posB);
        const offset = i * 6;
        this.linePositions[offset] = this._posA.x;
        this.linePositions[offset + 1] = this._posA.y;
        this.linePositions[offset + 2] = this._posA.z;
        this.linePositions[offset + 3] = this._posB.x;
        this.linePositions[offset + 4] = this._posB.y;
        this.linePositions[offset + 5] = this._posB.z;
      }
      const attr = this.lineGeom.getAttribute("position") as THREE.BufferAttribute;
      attr.needsUpdate = true;
    }
  }

  private clearMeshes(): void {
    if (this.jointMesh) {
      this.group.remove(this.jointMesh);
      this.jointMesh.dispose();
      this.jointMesh = null;
    }
    if (this.lineSegments) {
      this.group.remove(this.lineSegments);
      this.lineSegments = null;
    }
    if (this.lineGeom) {
      this.lineGeom.dispose();
      this.lineGeom = null;
    }
    this.linePositions = null;
  }

  dispose(): void {
    this.clearMeshes();
    this.jointGeom.dispose();
    this.jointMat.dispose();
    this.lineMat.dispose();
  }
}
