"""Pure-NumPy procedural mock motion engine for zero-GPU UI testing."""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np

from backend.inference.base import CancellationToken, InferenceEngine, ProgressCallback
from backend.rig.adapter import RigAdapter, slugify_prompt
from backend.schemas import GenerateRequest, MotionPayload


def euler_xyz_to_quat_xyzw(rx: float, ry: float, rz: float) -> np.ndarray:
    """Convert Euler angles (radians, XYZ intrinsic order) to normalized [x, y, z, w]."""
    cx = math.cos(rx * 0.5)
    sx = math.sin(rx * 0.5)
    cy = math.cos(ry * 0.5)
    sy = math.sin(ry * 0.5)
    cz = math.cos(rz * 0.5)
    sz = math.sin(rz * 0.5)

    x = sx * cy * cz + cx * sy * sz
    y = cx * sy * cz - sx * cy * sz
    z = cx * cy * sz + sx * sy * cz
    w = cx * cy * cz - sx * sy * sz
    return quat_normalize(np.array([x, y, z, w], dtype=np.float64))


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Multiply two [x, y, z, w] quaternions."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float64,
    )


def quat_normalize(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    if n < 1e-8:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return q / n


def _detect_actions(prompt: str) -> set[str]:
    low = prompt.lower()
    actions: set[str] = set()
    keyword_map: dict[str, tuple[str, ...]] = {
        "walk": ("walk", "stroll", "march", "pace", "step", "patrol"),
        "run": ("run", "sprint", "jog", "dash", "charge"),
        "wave": ("wave", "greet", "hello", "salute", "hi "),
        "jump": ("jump", "leap", "hop", "bounce", "skip"),
        "dance": ("dance", "groove", "sway", "boogie", "party", "twist"),
        "kick": ("kick", "roundhouse", "punt"),
        "punch": ("punch", "box", "strike", "jab", "fight"),
        "crouch": ("crouch", "squat", "duck", "sneak", "kneel"),
        "bow": ("bow", "nod", "respect", "curtsy"),
        "trot": ("trot", "gallop", "prowl", "stalk", "pounce"),
        "fly": ("fly", "flap", "soar", "glide", "hover"),
    }
    for action, words in keyword_map.items():
        if any(w in low for w in words):
            actions.add(action)
    if not actions:
        actions.add("idle")
    return actions


def _prompt_seed(prompt: str) -> int:
    digest = hashlib.sha256(prompt.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def _round_list(values: np.ndarray, decimals: int = 5) -> list[float]:
    return [float(round(v, decimals)) for v in values.tolist()]


class MockInferenceEngine(InferenceEngine):
    """Lightweight procedural kinematics synthesizer mimicking UniMate output."""

    mode = "mock"

    def __init__(self) -> None:
        self._active_model_id: str | None = None

    @property
    def active_model_id(self) -> str | None:
        return self._active_model_id

    def unload(self) -> None:
        self._active_model_id = None

    def generate(
        self,
        request: GenerateRequest,
        cancel_token: CancellationToken,
        on_progress: ProgressCallback | None = None,
    ) -> MotionPayload:
        meta = request.skeleton_metadata
        RigAdapter.validate_skeleton(meta)

        self._active_model_id = request.model_id
        fps = int(request.rig_config.fps)
        num_frames = int(request.rig_config.num_frames)
        duration = round((num_frames - 1) / float(fps), 5) if num_frames > 1 else 0.0
        seed = request.rig_config.seed if request.rig_config.seed is not None else _prompt_seed(request.prompt)
        rng = np.random.default_rng(seed)

        # Short staged progress so cancellation and UI progress bar behave realistically
        stages = [
            (0.18, "Encoding prompt", 0.08),
            (0.45, "Building skeleton graph", 0.08),
            (0.75, "Sampling motion", 0.10),
        ]
        for progress, label, pause_s in stages:
            cancel_token.raise_if_cancelled()
            if on_progress is not None:
                on_progress(progress, label)
            if cancel_token.wait(pause_s):
                cancel_token.raise_if_cancelled()

        roles = RigAdapter.classify_joints(meta.joint_names, meta.parents)
        depths = RigAdapter.compute_depths(meta.parents)
        actions = _detect_actions(request.prompt)
        preset = request.rig_config.preset
        if preset == "auto":
            if "quadruped" in meta.detected_convention or roles.get("front_left_leg"):
                preset = "quadruped"
            elif "avian" in meta.detected_convention or roles.get("left_wing"):
                preset = "avian"
            elif len(roles.get("left_upper_arm", [])) > 0 or len(roles.get("left_thigh", [])) > 0:
                preset = "humanoid_mixamo"
            else:
                preset = "arbitrary"

        times = [float(round(i / float(fps), 5)) for i in range(num_frames)]
        root_positions = np.zeros((num_frames, 3), dtype=np.float64)
        rot_arrays: dict[str, np.ndarray] = {
            name: np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64), (num_frames, 1))
            for name in meta.joint_names
        }

        freq_jitter = float(rng.uniform(0.95, 1.05))
        amp_scale = float(rng.uniform(0.92, 1.08))
        two_pi = 2.0 * math.pi

        def add_joint_euler(role: str, f_idx: int, rx: float, ry: float, rz: float, falloff: float = 1.0) -> None:
            for j_idx in roles.get(role, []):
                j_name = meta.joint_names[j_idx]
                q_delta = euler_xyz_to_quat_xyzw(rx * falloff, ry * falloff, rz * falloff)
                rot_arrays[j_name][f_idx] = quat_normalize(quat_mul(rot_arrays[j_name][f_idx], q_delta))

        has_named_humanoid = any(
            roles.get(k) for k in ("left_upper_arm", "right_upper_arm", "left_thigh", "right_thigh")
        )
        has_wings = bool(roles.get("left_wing") or roles.get("right_wing"))
        has_quad = bool(roles.get("front_left_leg") or roles.get("back_left_leg"))

        for f in range(num_frames):
            if f % 16 == 0:
                cancel_token.raise_if_cancelled()

            u = f / float(max(num_frames - 1, 1))
            # Smooth envelope for clean cyclic looping
            loop_phase = u * two_pi
            s1 = math.sin(loop_phase)
            c1 = math.cos(loop_phase)
            s2 = math.sin(2.0 * loop_phase)
            c2 = math.cos(2.0 * loop_phase)
            env = math.sin(math.pi * u) ** 0.45

            # Base subtle alive breathing
            breath = 0.025 * amp_scale * math.sin(loop_phase * 2.0)
            root_positions[f, 1] += 0.008 * math.sin(loop_phase * 2.0)
            add_joint_euler("spine", f, breath, 0.0, 0.0, falloff=0.6)
            add_joint_euler("head", f, -breath * 0.6, 0.04 * math.sin(loop_phase), 0.0)

            if "walk" in actions or "trot" in actions:
                cycles = 2.0
                ph = u * two_pi * cycles
                sp = math.sin(ph)
                cp = math.cos(ph)
                root_positions[f, 1] += 0.032 * abs(sp) * amp_scale
                root_positions[f, 0] += 0.025 * cp * amp_scale
                root_positions[f, 2] += 0.28 * (u - 0.5) * env * amp_scale

                add_joint_euler("root", f, 0.04, 0.08 * cp, -0.05 * sp)
                add_joint_euler("spine", f, 0.05, -0.10 * cp, 0.03 * sp, falloff=0.65)
                add_joint_euler("left_thigh", f, 0.48 * sp * amp_scale, 0.0, 0.0)
                add_joint_euler("right_thigh", f, -0.48 * sp * amp_scale, 0.0, 0.0)
                add_joint_euler("left_shin", f, max(0.0, -cp * 0.55) * amp_scale, 0.0, 0.0)
                add_joint_euler("right_shin", f, max(0.0, cp * 0.55) * amp_scale, 0.0, 0.0)
                add_joint_euler("left_foot", f, 0.16 * cp * amp_scale, 0.0, 0.0)
                add_joint_euler("right_foot", f, -0.16 * cp * amp_scale, 0.0, 0.0)
                if "wave" not in actions:
                    add_joint_euler("right_upper_arm", f, 0.34 * sp * amp_scale, 0.0, 0.0)
                    add_joint_euler("right_forearm", f, -0.22 - 0.18 * max(0.0, sp), 0.0, 0.0)
                add_joint_euler("left_upper_arm", f, -0.34 * sp * amp_scale, 0.0, 0.0)
                add_joint_euler("left_forearm", f, -0.22 - 0.18 * max(0.0, -sp), 0.0, 0.0)

            if "run" in actions:
                cycles = 3.0
                ph = u * two_pi * cycles
                sp = math.sin(ph)
                cp = math.cos(ph)
                root_positions[f, 1] += 0.075 * abs(sp) * amp_scale
                root_positions[f, 2] += 0.45 * (u - 0.5) * env * amp_scale

                add_joint_euler("root", f, 0.14, 0.12 * cp, -0.06 * sp)
                add_joint_euler("spine", f, 0.12, -0.14 * cp, 0.04 * sp, falloff=0.7)
                add_joint_euler("left_thigh", f, 0.78 * sp * amp_scale, 0.0, 0.0)
                add_joint_euler("right_thigh", f, -0.78 * sp * amp_scale, 0.0, 0.0)
                add_joint_euler("left_shin", f, max(0.0, -cp * 0.92 + 0.15) * amp_scale, 0.0, 0.0)
                add_joint_euler("right_shin", f, max(0.0, cp * 0.92 + 0.15) * amp_scale, 0.0, 0.0)
                add_joint_euler("left_upper_arm", f, -0.68 * sp * amp_scale, 0.0, 0.0)
                add_joint_euler("left_forearm", f, -0.85, 0.0, 0.0)
                if "wave" not in actions:
                    add_joint_euler("right_upper_arm", f, 0.68 * sp * amp_scale, 0.0, 0.0)
                    add_joint_euler("right_forearm", f, -0.85, 0.0, 0.0)

            if "wave" in actions:
                wave_sway = math.sin(u * two_pi * 3.0 * freq_jitter) * env
                add_joint_euler("right_shoulder", f, 0.0, 0.0, 0.25 * env)
                add_joint_euler("right_upper_arm", f, -0.25 * env, 0.0, 1.95 * env)
                add_joint_euler("right_forearm", f, 0.0, 0.0, (0.48 + 0.42 * wave_sway))
                add_joint_euler("right_hand", f, 0.0, 0.0, 0.25 * wave_sway)
                add_joint_euler("spine", f, 0.0, -0.06 * env, -0.06 * env, falloff=0.5)
                add_joint_euler("head", f, -0.05 * env, 0.14 * env, 0.06 * wave_sway * 0.5)

            if "jump" in actions:
                if u < 0.25:
                    crouch = math.sin((u / 0.25) * math.pi * 0.5)
                    root_positions[f, 1] -= 0.18 * crouch
                    add_joint_euler("left_thigh", f, -0.62 * crouch, 0.0, 0.0)
                    add_joint_euler("right_thigh", f, -0.62 * crouch, 0.0, 0.0)
                    add_joint_euler("left_shin", f, 0.95 * crouch, 0.0, 0.0)
                    add_joint_euler("right_shin", f, 0.95 * crouch, 0.0, 0.0)
                    add_joint_euler("spine", f, 0.24 * crouch, 0.0, 0.0, falloff=0.55)
                    add_joint_euler("left_upper_arm", f, 0.55 * crouch, 0.0, 0.0)
                    add_joint_euler("right_upper_arm", f, 0.55 * crouch, 0.0, 0.0)
                elif u < 0.75:
                    air = (u - 0.25) / 0.5
                    arc = 4.0 * air * (1.0 - air)
                    root_positions[f, 1] += 0.42 * arc * amp_scale
                    add_joint_euler("left_upper_arm", f, -0.25 * arc, 0.0, -1.65 * arc)
                    add_joint_euler("right_upper_arm", f, -0.25 * arc, 0.0, 1.65 * arc)
                    add_joint_euler("left_thigh", f, -0.35 * arc, 0.0, 0.0)
                    add_joint_euler("right_thigh", f, -0.20 * arc, 0.0, 0.0)
                    add_joint_euler("left_shin", f, 0.50 * arc, 0.0, 0.0)
                    add_joint_euler("right_shin", f, 0.35 * arc, 0.0, 0.0)
                else:
                    land = math.sin(((1.0 - u) / 0.25) * math.pi * 0.5)
                    root_positions[f, 1] -= 0.14 * land
                    add_joint_euler("left_thigh", f, -0.45 * land, 0.0, 0.0)
                    add_joint_euler("right_thigh", f, -0.45 * land, 0.0, 0.0)
                    add_joint_euler("left_shin", f, 0.72 * land, 0.0, 0.0)
                    add_joint_euler("right_shin", f, 0.72 * land, 0.0, 0.0)

            if "dance" in actions:
                root_positions[f, 0] += 0.10 * s1 * amp_scale
                root_positions[f, 1] += 0.055 * abs(s2) * amp_scale
                add_joint_euler("root", f, 0.04 * c2, 0.18 * s1, 0.14 * s1)
                add_joint_euler("spine", f, 0.08 * s2, -0.24 * s1, -0.14 * s1, falloff=0.65)
                add_joint_euler("head", f, 0.08 * c2, 0.18 * s1, 0.09 * c1)
                add_joint_euler("left_upper_arm", f, -0.35 * s2, 0.0, -0.95 - 0.55 * s1)
                add_joint_euler("right_upper_arm", f, 0.35 * s2, 0.0, 0.95 - 0.55 * s1)
                add_joint_euler("left_forearm", f, -0.45 * c1, 0.0, -0.45)
                add_joint_euler("right_forearm", f, 0.45 * c1, 0.0, 0.45)
                add_joint_euler("left_thigh", f, -0.18 * max(0.0, s2), 0.0, 0.06 * s1)
                add_joint_euler("right_thigh", f, -0.18 * max(0.0, -s2), 0.0, 0.06 * s1)
                add_joint_euler("left_shin", f, 0.25 * max(0.0, s2), 0.0, 0.0)
                add_joint_euler("right_shin", f, 0.25 * max(0.0, -s2), 0.0, 0.0)

            if "kick" in actions:
                strike = math.sin(math.pi * u) ** 1.3
                add_joint_euler("root", f, -0.08 * strike, -0.24 * strike, -0.08 * strike)
                add_joint_euler("right_thigh", f, -1.25 * strike, 0.0, 0.14 * strike)
                add_joint_euler("right_shin", f, 0.22 * (1.0 - strike), 0.0, 0.0)
                add_joint_euler("left_upper_arm", f, -0.35 * strike, 0.0, -0.45 * strike)
                add_joint_euler("right_upper_arm", f, 0.35 * strike, 0.0, 0.55 * strike)

            if "punch" in actions:
                jab = math.sin(u * two_pi * 2.0) * env
                left_j = max(0.0, jab)
                right_j = max(0.0, -jab)
                add_joint_euler("spine", f, 0.08 * env, (right_j - left_j) * 0.36, 0.0, falloff=0.7)
                add_joint_euler("left_upper_arm", f, -1.35 * left_j - 0.55 * env, 0.0, -0.22 * env)
                add_joint_euler("left_forearm", f, -0.95 * (1.0 - left_j) * env, 0.0, 0.0)
                add_joint_euler("right_upper_arm", f, -1.35 * right_j - 0.55 * env, 0.0, 0.22 * env)
                add_joint_euler("right_forearm", f, -0.95 * (1.0 - right_j) * env, 0.0, 0.0)

            if "crouch" in actions:
                depth = math.sin(math.pi * u) ** 0.7
                root_positions[f, 1] -= 0.24 * depth
                add_joint_euler("left_thigh", f, -0.78 * depth, 0.0, 0.0)
                add_joint_euler("right_thigh", f, -0.78 * depth, 0.0, 0.0)
                add_joint_euler("left_shin", f, 1.15 * depth, 0.0, 0.0)
                add_joint_euler("right_shin", f, 1.15 * depth, 0.0, 0.0)
                add_joint_euler("spine", f, 0.32 * depth, 0.0, 0.0, falloff=0.6)

            if "bow" in actions:
                bend = math.sin(math.pi * u) ** 1.0
                add_joint_euler("spine", f, 0.42 * bend, 0.0, 0.0, falloff=0.65)
                add_joint_euler("neck", f, 0.16 * bend, 0.0, 0.0)
                add_joint_euler("head", f, 0.12 * bend, 0.0, 0.0)

            if "fly" in actions or has_wings:
                flap = math.sin(u * two_pi * 3.0)
                add_joint_euler("left_wing", f, 0.0, 0.0, 0.72 * flap * amp_scale, falloff=0.75)
                add_joint_euler("right_wing", f, 0.0, 0.0, -0.72 * flap * amp_scale, falloff=0.75)
                root_positions[f, 1] += 0.12 * math.cos(u * two_pi * 3.0) * env

            if has_quad:
                ph = u * two_pi * (3.0 if "run" in actions else 2.0)
                sp = math.sin(ph)
                add_joint_euler("front_left_leg", f, 0.46 * sp, 0.0, 0.0)
                add_joint_euler("back_right_leg", f, 0.46 * sp, 0.0, 0.0)
                add_joint_euler("front_right_leg", f, -0.46 * sp, 0.0, 0.0)
                add_joint_euler("back_left_leg", f, -0.46 * sp, 0.0, 0.0)
                add_joint_euler("tail", f, 0.08 * math.sin(ph), 0.25 * math.cos(ph), 0.0, falloff=0.6)
            else:
                # Subtle tail sway even for non-quadruped rigs that carry a tail
                add_joint_euler("tail", f, 0.05 * s1, 0.22 * s2, 0.0, falloff=0.55)

            if "idle" in actions and has_named_humanoid:
                root_positions[f, 0] += 0.02 * s1
                add_joint_euler("spine", f, 0.02 * s2, 0.05 * s1, 0.025 * c1, falloff=0.65)
                add_joint_euler("left_upper_arm", f, 0.03 * s1, 0.0, -0.04 * c2)
                add_joint_euler("right_upper_arm", f, -0.03 * s1, 0.0, 0.04 * c2)

            # Topology-agnostic wave fallback for arbitrary/custom skeletons
            if preset == "arbitrary" or (not has_named_humanoid and not has_quad and not has_wings):
                max_depth = max(depths) if depths else 1
                for j_idx, j_name in enumerate(meta.joint_names):
                    d_norm = depths[j_idx] / float(max(max_depth, 1))
                    phase = loop_phase * 2.0 - d_norm * 1.8
                    rx = (0.14 if ("walk" in actions or "run" in actions or "dance" in actions) else 0.08) * math.sin(phase) * env
                    rz = 0.09 * math.cos(phase * 0.5) * env
                    q_delta = euler_xyz_to_quat_xyzw(rx, 0.0, rz)
                    rot_arrays[j_name][f] = quat_normalize(quat_mul(rot_arrays[j_name][f], q_delta))

        if on_progress is not None:
            on_progress(0.95, "Packing animation tracks")

        cancel_token.raise_if_cancelled()

        rotations_payload: dict[str, list[float]] = {
            name: _round_list(arr.reshape(-1)) for name, arr in rot_arrays.items()
        }

        metadata: dict[str, Any] = {
            "actions_detected": sorted(actions),
            "preset_used": preset,
            "seed": seed,
            "detected_convention": meta.detected_convention,
            "bone_count": meta.bone_count,
            "note": "Generated by MockInferenceEngine (zero-GPU procedural preview).",
        }

        return MotionPayload(
            clip_name=slugify_prompt(request.prompt),
            fps=fps,
            num_frames=num_frames,
            duration=duration,
            model_id=request.model_id,
            backend_mode="mock",
            rotation_space="delta",
            root_joint=meta.root_joint,
            joint_names=list(meta.joint_names),
            times=times,
            root_positions=_round_list(root_positions.reshape(-1)),
            rotations=rotations_payload,
            metadata=metadata,
        )
