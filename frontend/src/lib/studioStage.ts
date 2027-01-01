import * as THREE from "three";
import type { ThemeMode } from "../types/unimate";

export interface StudioStageHandle {
  mesh: THREE.Mesh;
  setTheme: (theme: ThemeMode) => void;
  setGridVisible: (visible: boolean) => void;
  dispose: () => void;
}

const VERTEX_SHADER = /* glsl */ `
  varying vec2 vWorldXZ;
  void main() {
    vec4 worldPos = modelMatrix * vec4(position, 1.0);
    vWorldXZ = worldPos.xz;
    gl_Position = projectionMatrix * viewMatrix * worldPos;
  }
`;

const FRAGMENT_SHADER = /* glsl */ `
  varying vec2 vWorldXZ;
  uniform vec3 uColorInner;
  uniform vec3 uColorOuter;
  uniform vec3 uGridColor;
  uniform float uGridOpacity;
  uniform float uShowGrid;
  uniform float uShadowStrength;

  float polarLine(float coord, float spacing, float widthPx) {
    float g = abs(fract(coord / spacing - 0.5) - 0.5) / max(fwidth(coord / spacing), 0.0001);
    return 1.0 - min(g / widthPx, 1.0);
  }

  void main() {
    float r = length(vWorldXZ);
    float normR = clamp(r / 9.2, 0.0, 1.0);

    // Smooth radial dome-like studio gradient matching Rondesignlab aesthetic
    float dome = pow(normR, 1.45);
    vec3 col = mix(uColorInner, uColorOuter, dome);

    // Subtle soft ambient grounding shadow directly beneath figure
    float contactShadow = exp(-r * r * 3.8) * uShadowStrength;
    col *= (1.0 - contactShadow);

    // Antialiased polar concentric rings + radial spokes
    float ringFade = smoothstep(8.2, 0.9, r);
    float ring = polarLine(r, 1.25, 1.05) * ringFade;

    float angle = atan(vWorldXZ.y, vWorldXZ.x);
    float spokeMask = smoothstep(0.32, 0.95, r) * smoothstep(8.2, 1.4, r);
    float spokesCount = 12.0;
    float spokeAngle = angle * spokesCount;
    float spokeWave = abs(sin(spokeAngle * 0.5));
    float spokeFw = max(fwidth(sin(spokeAngle * 0.5)), fwidth(cos(spokeAngle * 0.5)));
    float spoke = (1.0 - smoothstep(0.0, max(spokeFw * 1.15, 0.0005), spokeWave)) * spokeMask;

    float majorGrid = max(ring, spoke);
    col = mix(col, uGridColor, majorGrid * uGridOpacity * uShowGrid);

    // Smooth radial horizon fade into void background
    float alpha = 1.0 - smoothstep(6.2, 10.6, r);
    gl_FragColor = vec4(col, alpha);
  }
`;

export function createStudioStage(initialTheme: ThemeMode, showGrid: boolean): StudioStageHandle {
  const geometry = new THREE.PlaneGeometry(24, 24, 1, 1);
  const uniforms = {
    uColorInner: { value: new THREE.Color("#10293d") },
    uColorOuter: { value: new THREE.Color("#06090e") },
    uGridColor: { value: new THREE.Color("#63a8c7") },
    uGridOpacity: { value: 0.14 },
    uShowGrid: { value: showGrid ? 1.0 : 0.0 },
    uShadowStrength: { value: 0.42 },
  };

  const material = new THREE.ShaderMaterial({
    vertexShader: VERTEX_SHADER,
    fragmentShader: FRAGMENT_SHADER,
    uniforms,
    transparent: true,
    depthWrite: false,
  });

  const mesh = new THREE.Mesh(geometry, material);
  mesh.rotation.x = -Math.PI / 2;
  mesh.position.y = -0.002;
  mesh.name = "__unimate_studio_stage";
  mesh.renderOrder = -2;

  const setTheme = (theme: ThemeMode) => {
    if (theme === "dark") {
      uniforms.uColorInner.value.set("#102b40");
      uniforms.uColorOuter.value.set("#06090e");
      uniforms.uGridColor.value.set("#72b9d8");
      uniforms.uGridOpacity.value = 0.14;
      uniforms.uShadowStrength.value = 0.46;
    } else {
      uniforms.uColorInner.value.set("#e7edf4");
      uniforms.uColorOuter.value.set("#f3f6fa");
      uniforms.uGridColor.value.set("#334155");
      uniforms.uGridOpacity.value = 0.11;
      uniforms.uShadowStrength.value = 0.14;
    }
  };

  setTheme(initialTheme);

  const setGridVisible = (visible: boolean) => {
    uniforms.uShowGrid.value = visible ? 1.0 : 0.0;
  };

  const dispose = () => {
    geometry.dispose();
    material.dispose();
  };

  return { mesh, setTheme, setGridVisible, dispose };
}
