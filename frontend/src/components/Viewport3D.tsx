import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { UploadCloud } from "lucide-react";
import { disposeObject3D, type LoadedModelAsset } from "../lib/modelLoader";
import { createStudioStage, type StudioStageHandle } from "../lib/studioStage";
import { SkeletonOverlay } from "../lib/skeletonOverlay";
import type { PlaybackState, ThemeMode, ViewportDisplayMode } from "../types/unimate";

export interface Viewport3DHandle {
  resetCamera: () => void;
  togglePlay: () => void;
  seek: (timeSeconds: number) => void;
  setLoop: (loop: boolean) => void;
  applyClip: (clip: THREE.AnimationClip, fps: number, totalFrames: number) => void;
  clearClip: () => void;
  getPlaybackHandles: () => {
    clip: THREE.AnimationClip | null;
    mixer: THREE.AnimationMixer | null;
  };
}

interface Viewport3DProps {
  asset: LoadedModelAsset | null;
  displayMode: ViewportDisplayMode;
  showGrid: boolean;
  theme: ThemeMode;
  onPlaybackUpdate: (state: PlaybackState) => void;
  onFileDrop: (file: File) => void;
}

const DEFAULT_CAM_POS = new THREE.Vector3(0.55, 1.48, 3.85);
const DEFAULT_TARGET = new THREE.Vector3(0, 0.9, 0);

export const Viewport3D = forwardRef<Viewport3DHandle, Viewport3DProps>(function Viewport3D(
  { asset, displayMode, showGrid, theme, onPlaybackUpdate, onFileDrop },
  ref,
) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const sceneRef = useRef<THREE.Scene | null>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const stageRef = useRef<StudioStageHandle | null>(null);
  const overlayRef = useRef<SkeletonOverlay | null>(null);

  const assetRef = useRef<LoadedModelAsset | null>(null);
  const mixerRef = useRef<THREE.AnimationMixer | null>(null);
  const actionRef = useRef<THREE.AnimationAction | null>(null);
  const clipRef = useRef<THREE.AnimationClip | null>(null);

  const playbackRef = useRef({
    isPlaying: false,
    currentTime: 0,
    duration: 0,
    fps: 30,
    totalFrames: 60,
    loop: true,
    renderFps: 60,
    hasClip: false,
    clipName: null as string | null,
  });

  const onPlaybackUpdateRef = useRef(onPlaybackUpdate);
  onPlaybackUpdateRef.current = onPlaybackUpdate;

  const emitPlayback = () => {
    onPlaybackUpdateRef.current({ ...playbackRef.current });
  };

  useImperativeHandle(ref, () => ({
    resetCamera: () => {
      if (cameraRef.current && controlsRef.current) {
        cameraRef.current.position.copy(DEFAULT_CAM_POS);
        controlsRef.current.target.copy(DEFAULT_TARGET);
        controlsRef.current.update();
      }
    },
    togglePlay: () => {
      if (!clipRef.current || !actionRef.current) return;
      const next = !playbackRef.current.isPlaying;
      playbackRef.current.isPlaying = next;
      actionRef.current.paused = !next;
      if (next && playbackRef.current.currentTime >= playbackRef.current.duration - 1e-4) {
        playbackRef.current.currentTime = 0;
        mixerRef.current?.setTime(0);
      }
      emitPlayback();
    },
    seek: (timeSeconds: number) => {
      if (!clipRef.current || !mixerRef.current) return;
      const clamped = Math.max(0, Math.min(playbackRef.current.duration, timeSeconds));
      playbackRef.current.currentTime = clamped;
      mixerRef.current.setTime(clamped);
      if (actionRef.current) {
        actionRef.current.time = clamped;
        actionRef.current.paused = !playbackRef.current.isPlaying;
      }
      overlayRef.current?.update();
      emitPlayback();
    },
    setLoop: (loop: boolean) => {
      playbackRef.current.loop = loop;
      if (actionRef.current) {
        actionRef.current.setLoop(loop ? THREE.LoopRepeat : THREE.LoopOnce, loop ? Infinity : 1);
        actionRef.current.clampWhenFinished = !loop;
      }
      emitPlayback();
    },
    applyClip: (clip: THREE.AnimationClip, fps: number, totalFrames: number) => {
      const currentAsset = assetRef.current;
      if (!currentAsset) return;

      if (mixerRef.current) {
        mixerRef.current.stopAllAction();
        mixerRef.current.uncacheRoot(currentAsset.wrapperGroup);
      }

      const mixer = new THREE.AnimationMixer(currentAsset.wrapperGroup);
      const action = mixer.clipAction(clip);
      action.setLoop(
        playbackRef.current.loop ? THREE.LoopRepeat : THREE.LoopOnce,
        playbackRef.current.loop ? Infinity : 1,
      );
      action.clampWhenFinished = !playbackRef.current.loop;
      action.reset().play();
      action.paused = false;

      mixerRef.current = mixer;
      actionRef.current = action;
      clipRef.current = clip;

      playbackRef.current = {
        ...playbackRef.current,
        isPlaying: true,
        currentTime: 0,
        duration: Math.max(clip.duration, 0.001),
        fps,
        totalFrames,
        hasClip: true,
        clipName: clip.name,
      };
      emitPlayback();
    },
    clearClip: () => {
      if (mixerRef.current && assetRef.current) {
        mixerRef.current.stopAllAction();
        mixerRef.current.uncacheRoot(assetRef.current.wrapperGroup);
      }
      mixerRef.current = null;
      actionRef.current = null;
      clipRef.current = null;
      playbackRef.current = {
        ...playbackRef.current,
        isPlaying: false,
        currentTime: 0,
        duration: 0,
        hasClip: false,
        clipName: null,
      };
      emitPlayback();
    },
    getPlaybackHandles: () => ({
      clip: clipRef.current,
      mixer: mixerRef.current,
    }),
  }));

  // Initialize Three.js scene once
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(theme === "dark" ? "#06080c" : "#f2f5f9");
    sceneRef.current = scene;

    const camera = new THREE.PerspectiveCamera(
      34,
      Math.max(container.clientWidth, 1) / Math.max(container.clientHeight, 1),
      0.05,
      80,
    );
    camera.position.copy(DEFAULT_CAM_POS);
    cameraRef.current = camera;

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: "high-performance",
      alpha: false,
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    container.appendChild(renderer.domElement);
    rendererRef.current = renderer;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.copy(DEFAULT_TARGET);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.minDistance = 0.85;
    controls.maxDistance = 12.0;
    controls.maxPolarAngle = Math.PI * 0.495;
    controls.update();
    controlsRef.current = controls;

    // Lightweight 3-point studio lighting (zero shadow maps or heavy post-processing)
    const hemi = new THREE.HemisphereLight("#d8e7f8", "#182330", 0.95);
    scene.add(hemi);

    const key = new THREE.DirectionalLight("#f8fafc", 1.7);
    key.position.set(2.4, 4.2, 3.2);
    scene.add(key);

    const rim = new THREE.DirectionalLight("#7cd9ff", 0.72);
    rim.position.set(-2.8, 2.5, -2.6);
    scene.add(rim);

    const stage = createStudioStage(theme, showGrid);
    scene.add(stage.mesh);
    stageRef.current = stage;

    const overlay = new SkeletonOverlay();
    overlay.setTheme(theme);
    overlay.setMode(displayMode);
    scene.add(overlay.group);
    overlayRef.current = overlay;

    const resizeObserver = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry) return;
      const w = Math.max(Math.floor(entry.contentRect.width), 1);
      const h = Math.max(Math.floor(entry.contentRect.height), 1);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    resizeObserver.observe(container);

    let rafId = 0;
    let isPausedByTab = document.hidden;
    let lastTs = performance.now();
    let fpsAccum = 0;
    let fpsFrames = 0;
    let lastUiPush = lastTs;

    const onVisibility = () => {
      isPausedByTab = document.hidden;
      lastTs = performance.now();
    };
    document.addEventListener("visibilitychange", onVisibility);

    const tick = (now: number) => {
      rafId = window.requestAnimationFrame(tick);
      if (isPausedByTab) return;

      const dt = Math.min((now - lastTs) / 1000, 0.05);
      lastTs = now;

      if (dt > 0) {
        fpsAccum += 1 / dt;
        fpsFrames += 1;
      }

      controls.update();

      const pb = playbackRef.current;
      if (mixerRef.current && clipRef.current && pb.isPlaying) {
        mixerRef.current.update(dt);
        if (actionRef.current) {
          let t = actionRef.current.time;
          if (pb.loop && pb.duration > 0) {
            t = t % pb.duration;
          } else if (t >= pb.duration) {
            t = pb.duration;
            pb.isPlaying = false;
            actionRef.current.paused = true;
          }
          pb.currentTime = t;
        }
      }

      overlay.update();
      renderer.render(scene, camera);

      if (now - lastUiPush >= 120) {
        if (fpsFrames > 0) {
          pb.renderFps = Math.round(fpsAccum / fpsFrames);
          fpsAccum = 0;
          fpsFrames = 0;
        }
        lastUiPush = now;
        if (pb.hasClip || now % 500 < 120) {
          emitPlayback();
        }
      }
    };

    rafId = window.requestAnimationFrame(tick);

    return () => {
      window.cancelAnimationFrame(rafId);
      document.removeEventListener("visibilitychange", onVisibility);
      resizeObserver.disconnect();
      controls.dispose();
      stage.dispose();
      overlay.dispose();
      if (mixerRef.current && assetRef.current) {
        mixerRef.current.stopAllAction();
        mixerRef.current.uncacheRoot(assetRef.current.wrapperGroup);
      }
      if (assetRef.current) {
        disposeObject3D(assetRef.current.wrapperGroup);
      }
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
    // Scene initializes once; reactive updates handled in dedicated effects below.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Swap model cleanly with full GPU resource disposal
  useEffect(() => {
    const scene = sceneRef.current;
    const overlay = overlayRef.current;
    if (!scene || !overlay) return;

    const prev = assetRef.current;
    if (prev) {
      if (mixerRef.current) {
        mixerRef.current.stopAllAction();
        mixerRef.current.uncacheRoot(prev.wrapperGroup);
        mixerRef.current = null;
        actionRef.current = null;
        clipRef.current = null;
      }
      scene.remove(prev.wrapperGroup);
      disposeObject3D(prev.wrapperGroup);
      assetRef.current = null;
    }

    if (asset) {
      scene.add(asset.wrapperGroup);
      assetRef.current = asset;
      overlay.setSkeleton(asset.bones, asset.figureHeight);

      // Apply current display mode visibility to meshes
      const showMeshes = displayMode !== "rig" || !asset.validation.isRigged;
      for (const m of asset.meshes) {
        m.visible = showMeshes;
      }
    } else {
      overlay.setSkeleton([], 1.75);
    }

    playbackRef.current = {
      ...playbackRef.current,
      isPlaying: false,
      currentTime: 0,
      duration: 0,
      hasClip: false,
      clipName: null,
    };
    emitPlayback();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [asset]);

  // Update Clay | Hybrid | Rig display mode
  useEffect(() => {
    const overlay = overlayRef.current;
    const currentAsset = assetRef.current;
    if (overlay) {
      overlay.setMode(displayMode);
    }
    if (currentAsset) {
      const showMeshes = displayMode !== "rig" || !currentAsset.validation.isRigged;
      for (const m of currentAsset.meshes) {
        m.visible = showMeshes;
      }
    }
  }, [displayMode]);

  // Update grid visibility
  useEffect(() => {
    stageRef.current?.setGridVisible(showGrid);
  }, [showGrid]);

  // Update theme colors
  useEffect(() => {
    const scene = sceneRef.current;
    if (scene) {
      scene.background = new THREE.Color(theme === "dark" ? "#06080c" : "#f2f5f9");
    }
    stageRef.current?.setTheme(theme);
    overlayRef.current?.setTheme(theme);
  }, [theme]);

  const handleDragOver = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    if (!isDragging) setIsDragging(true);
  };

  const handleDragLeave = (e: React.DragEvent<HTMLDivElement>) => {
    if (e.currentTarget === e.target) {
      setIsDragging(false);
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) onFileDrop(file);
  };

  return (
    <div
      ref={containerRef}
      className="viewport-root"
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
    >
      {isDragging && (
        <div className="viewport-drop-overlay">
          <UploadCloud size={30} strokeWidth={1.6} />
          <div className="viewport-drop-title">Drop 3D model to inspect rig</div>
          <div className="viewport-drop-sub mono">.glb · .gltf · .fbx</div>
        </div>
      )}
    </div>
  );
});
