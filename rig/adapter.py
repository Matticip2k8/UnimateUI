"""Rig validation, semantic joint classification, and UniMate conditioning adapter."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from backend.schemas import SkeletonMetadata

_PREFIX_PATTERN = re.compile(
    r"^(mixamorig\d*:|armature\||rig\||character\d*:|def-|org-|mch-|bip\d+[\s_]+|j_bip_[cl]_?)",
    flags=re.IGNORECASE,
)

# Ordered semantic rules (matched against normalized lowercase bone names)
_ROLE_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("root", ("hips", "pelvis", "root_joint", "root", "hip", "cog", "center")),
    ("head", ("head", "skull", "cranium")),
    ("neck", ("neck",)),
    ("spine", ("spine", "torso", "chest", "abdomen", "waist", "back", "upperchest")),
    ("tail", ("tail",)),
    ("left_wing", ("leftwing", "l_wing", "wing_l", "wingl", "wing.l")),
    ("right_wing", ("rightwing", "r_wing", "wing_r", "wingr", "wing.r")),
    ("front_left_leg", ("frontleftleg", "fl_leg", "leg_fl", "front_l_leg", "foreleg_l", "frontleftthigh")),
    ("front_right_leg", ("frontrightleg", "fr_leg", "leg_fr", "front_r_leg", "foreleg_r", "frontrightthigh")),
    ("back_left_leg", ("backleftleg", "bl_leg", "leg_bl", "back_l_leg", "hindleg_l", "backleftthigh")),
    ("back_right_leg", ("backrightleg", "br_leg", "leg_br", "back_r_leg", "hindleg_r", "backrightthigh")),
    ("left_shoulder", ("leftshoulder", "l_shoulder", "shoulder_l", "clavicle_l", "l_clavicle", "shoulder.l")),
    ("right_shoulder", ("rightshoulder", "r_shoulder", "shoulder_r", "clavicle_r", "r_clavicle", "shoulder.r")),
    ("left_upper_arm", ("leftarm", "leftupperarm", "l_upperarm", "upperarm_l", "upper_arm.l", "l_arm", "arm_l")),
    ("right_upper_arm", ("rightarm", "rightupperarm", "r_upperarm", "upperarm_r", "upper_arm.r", "r_arm", "arm_r")),
    ("left_forearm", ("leftforearm", "leftlowerarm", "l_forearm", "forearm_l", "forearm.l", "l_lowerarm", "lowerarm_l")),
    ("right_forearm", ("rightforearm", "rightlowerarm", "r_forearm", "forearm_r", "forearm.r", "r_lowerarm", "lowerarm_r")),
    ("left_hand", ("lefthand", "l_hand", "hand_l", "hand.l", "wrist_l", "l_wrist")),
    ("right_hand", ("righthand", "r_hand", "hand_r", "hand.r", "wrist_r", "r_wrist")),
    ("left_thigh", ("leftupleg", "leftthigh", "l_thigh", "thigh_l", "thigh.l", "l_upleg", "upleg_l", "left_leg")),
    ("right_thigh", ("rightupleg", "rightthigh", "r_thigh", "thigh_r", "thigh.r", "r_upleg", "upleg_r", "right_leg")),
    ("left_shin", ("leftleg", "leftcalf", "leftshin", "l_calf", "calf_l", "shin_l", "shin.l", "l_shin", "lowerleg_l")),
    ("right_shin", ("rightleg", "rightcalf", "rightshin", "r_calf", "calf_r", "shin_r", "shin.r", "r_shin", "lowerleg_r")),
    ("left_foot", ("leftfoot", "l_foot", "foot_l", "foot.l", "leftankle", "l_ankle", "toe_l", "lefttoebase")),
    ("right_foot", ("rightfoot", "r_foot", "foot_r", "foot.r", "rightankle", "r_ankle", "toe_r", "righttoebase")),
]

_EXCLUDED_SUBSTRINGS = ("finger", "thumb", "index", "middle", "ring", "pinky", "eye", "jaw", "end")


def normalize_joint_name(name: str) -> str:
    """Strip common DCC/rigging namespaces and return a normalized lowercase token."""
    cleaned = name.strip()
    if ":" in cleaned:
        cleaned = cleaned.split(":")[-1]
    if "|" in cleaned:
        cleaned = cleaned.split("|")[-1]
    cleaned = _PREFIX_PATTERN.sub("", cleaned)
    return cleaned.strip().lower()


def _compact_token(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", normalize_joint_name(name))


def _is_left(raw_lower: str) -> bool:
    return bool(
        re.search(r"(^|[\s_.\-/])l($|[\s_.\-/])|left|(^|[\s_])l_", raw_lower)
    ) and "pelvis" not in raw_lower


def _is_right(raw_lower: str) -> bool:
    return bool(
        re.search(r"(^|[\s_.\-/])r($|[\s_.\-/])|right|(^|[\s_])r_", raw_lower)
    )


def slugify_prompt(prompt: str, max_len: int = 36) -> str:
    """Convert a text prompt into a clean ASCII filename slug."""
    slug = re.sub(r"[^a-z0-9]+", "_", prompt.strip().lower()).strip("_")
    if not slug:
        return "motion_clip"
    return slug[:max_len].strip("_") or "motion_clip"


def wxyz_to_xyzw(quats: np.ndarray) -> np.ndarray:
    """Convert UniMate w-first quaternions [..., 4] to Three.js x-first unit quaternions."""
    arr = np.asarray(quats, dtype=np.float64)
    if arr.shape[-1] != 4:
        raise ValueError(f"Expected quaternion last dimension of 4, got shape {arr.shape}.")
    out = np.empty_like(arr)
    out[..., 0] = arr[..., 1]
    out[..., 1] = arr[..., 2]
    out[..., 2] = arr[..., 3]
    out[..., 3] = arr[..., 0]

    norms = np.linalg.norm(out, axis=-1, keepdims=True)
    safe_norms = np.where(norms > 1e-8, norms, 1.0)
    out = out / safe_norms
    # Guarantee identity quaternion if input was degenerate zero vector
    degenerate = norms[..., 0] <= 1e-8
    if np.any(degenerate):
        out[degenerate] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return out


class RigAdapter:
    """Validates uploaded skeleton metadata and converts it to UniMate conditioning arrays."""

    @staticmethod
    def validate_skeleton(meta: SkeletonMetadata) -> None:
        if meta.bone_count < 2 or len(meta.joint_names) < 2:
            raise ValueError(
                "Uploaded asset has no usable skeleton (minimum 2 bones required). "
                "Please import a rigged .glb, .gltf, or .fbx file."
            )

        n = len(meta.joint_names)
        if meta.bone_count != n:
            raise ValueError(
                f"Skeleton metadata mismatch: bone_count={meta.bone_count} does not match "
                f"{n} joint_names."
            )
        if len(meta.parents) != n:
            raise ValueError(
                f"Skeleton metadata mismatch: expected {n} parent indices, got {len(meta.parents)}."
            )
        if len(meta.rest_positions) != n:
            raise ValueError(
                f"Skeleton metadata mismatch: expected {n} rest positions, got {len(meta.rest_positions)}."
            )
        for i, pos in enumerate(meta.rest_positions):
            if len(pos) != 3:
                raise ValueError(f"Rest position at joint index {i} must contain 3 coordinates.")

        roots = [idx for idx, p in enumerate(meta.parents) if p == -1]
        if not roots:
            raise ValueError("Skeleton graph has no root joint (missing parent index -1).")

        for idx, p in enumerate(meta.parents):
            if p < -1 or p >= n:
                raise ValueError(f"Invalid parent index {p} at joint index {idx}.")
            if p == idx:
                raise ValueError(f"Self-referencing bone cycle detected at joint '{meta.joint_names[idx]}'.")

        # Detect cycles using DFS state tracking (0=unvisited, 1=visiting, 2=done)
        state = [0] * n
        for start in range(n):
            cur = start
            path: list[int] = []
            while cur != -1 and state[cur] == 0:
                state[cur] = 1
                path.append(cur)
                cur = meta.parents[cur]
            if cur != -1 and state[cur] == 1:
                cycle_name = meta.joint_names[cur]
                raise ValueError(f"Cyclic bone hierarchy detected involving joint '{cycle_name}'.")
            for node in path:
                state[node] = 2

    @staticmethod
    def classify_joints(joint_names: list[str], parents: list[int]) -> dict[str, list[int]]:
        """Map joint indices into semantic anatomical roles for retargeting and motion synthesis."""
        roles: dict[str, list[int]] = {}
        assigned: set[int] = set()

        def add_role(role: str, index: int) -> None:
            roles.setdefault(role, []).append(index)
            assigned.add(index)

        # Guarantee primary root joint index is registered
        root_indices = [i for i, p in enumerate(parents) if p == -1]
        if root_indices:
            add_role("root", root_indices[0])

        for idx, raw_name in enumerate(joint_names):
            norm = normalize_joint_name(raw_name)
            compact = _compact_token(raw_name)
            if any(ex in norm for ex in _EXCLUDED_SUBSTRINGS) and "toe" not in norm:
                continue

            matched = False
            for role, patterns in _ROLE_RULES:
                if role == "root" and idx in assigned:
                    matched = True
                    break
                if any(pat in compact for pat in patterns):
                    add_role(role, idx)
                    matched = True
                    break

            if matched:
                continue

            # Secondary heuristic for rigs with underscore/dot suffixes (e.g., thigh.L)
            if "wing" in norm:
                add_role("left_wing" if _is_left(norm) else "right_wing", idx)
            elif "tail" in norm:
                add_role("tail", idx)
            elif "spine" in norm or "chest" in norm:
                add_role("spine", idx)
            elif "shoulder" in norm or "clavicle" in norm:
                add_role("left_shoulder" if _is_left(norm) else "right_shoulder", idx)
            elif "forearm" in norm or "lowerarm" in norm or "elbow" in norm:
                add_role("left_forearm" if _is_left(norm) else "right_forearm", idx)
            elif "arm" in norm and "hand" not in norm:
                add_role("left_upper_arm" if _is_left(norm) else "right_upper_arm", idx)
            elif "hand" in norm or "wrist" in norm:
                add_role("left_hand" if _is_left(norm) else "right_hand", idx)
            elif "thigh" in norm or "upleg" in norm:
                add_role("left_thigh" if _is_left(norm) else "right_thigh", idx)
            elif "shin" in norm or "calf" in norm or "lowerleg" in norm:
                add_role("left_shin" if _is_left(norm) else "right_shin", idx)
            elif "foot" in norm or "ankle" in norm:
                add_role("left_foot" if _is_left(norm) else "right_foot", idx)

        return roles

    @staticmethod
    def compute_depths(parents: list[int]) -> list[int]:
        """Compute topological depth of each joint from its root."""
        n = len(parents)
        depths = [-1] * n

        def get_depth(idx: int) -> int:
            if depths[idx] != -1:
                return depths[idx]
            p = parents[idx]
            if p == -1:
                depths[idx] = 0
            else:
                depths[idx] = get_depth(p) + 1
            return depths[idx]

        for i in range(n):
            get_depth(i)
        return depths

    @staticmethod
    def build_unimate_cond(meta: SkeletonMetadata) -> dict[str, dict[str, Any]]:
        """Construct UniMate cond.npy single-asset dict `{object_type: entry_dict}` in BFS order."""
        RigAdapter.validate_skeleton(meta)

        n = len(meta.joint_names)
        raw_pos = np.asarray(meta.rest_positions, dtype=np.float32)
        raw_parents = list(meta.parents)

        # Build canonical BFS ordering starting from root(s)
        children: dict[int, list[int]] = {i: [] for i in range(n)}
        roots: list[int] = []
        for idx, p in enumerate(raw_parents):
            if p == -1:
                roots.append(idx)
            else:
                children[p].append(idx)

        bfs_order: list[int] = []
        queue = list(roots)
        visited: set[int] = set()
        while queue:
            cur = queue.pop(0)
            if cur in visited:
                continue
            visited.add(cur)
            bfs_order.append(cur)
            queue.extend(children[cur])
        # Append any disconnected nodes defensively
        for idx in range(n):
            if idx not in visited:
                bfs_order.append(idx)

        old_to_new = {old_idx: new_idx for new_idx, old_idx in enumerate(bfs_order)}
        parents = [
            -1 if raw_parents[old_idx] == -1 else old_to_new[raw_parents[old_idx]]
            for old_idx in bfs_order
        ]
        joint_names = [meta.joint_names[old_idx] for old_idx in bfs_order]
        clean_joint_names = [normalize_joint_name(name) or f"joint_{i}" for i, name in enumerate(joint_names)]

        rest_pos = raw_pos[bfs_order]
        root_index = 0

        # Canonicalize vertical height to ~1.0 unit while grounding min Y at 0 and centering root X/Z
        min_y = float(np.min(rest_pos[:, 1]))
        max_y = float(np.max(rest_pos[:, 1]))
        height = max(max_y - min_y, 1e-4)
        canonical_scale = np.float32(1.0 / height)

        origin = rest_pos[root_index].copy()
        origin[1] = min_y
        tpos_first_frame = ((rest_pos - origin) * canonical_scale).astype(np.float32)

        # Compute local bone offsets from canonical T-pose positions
        offsets = np.zeros_like(tpos_first_frame, dtype=np.float32)
        for i in range(n):
            p = parents[i]
            if p != -1:
                offsets[i] = tpos_first_frame[i] - tpos_first_frame[p]

        # Local & global T-pose quaternions in UniMate (w, x, y, z) convention
        if len(meta.rest_local_quaternions) == n:
            q_xyzw = np.asarray(meta.rest_local_quaternions, dtype=np.float32)[bfs_order]
            tpos_local_rot = q_xyzw[:, [3, 0, 1, 2]].copy()
            norms = np.linalg.norm(tpos_local_rot, axis=-1, keepdims=True)
            tpos_local_rot = np.where(norms > 1e-8, tpos_local_rot / np.maximum(norms, 1e-8), np.array([1, 0, 0, 0], dtype=np.float32))
        else:
            tpos_local_rot = np.zeros((n, 4), dtype=np.float32)
            tpos_local_rot[:, 0] = 1.0

        tpos_global_rot = np.zeros((n, 4), dtype=np.float32)
        for i in range(n):
            p = parents[i]
            if p == -1:
                tpos_global_rot[i] = tpos_local_rot[i]
            else:
                w1, x1, y1, z1 = tpos_global_rot[p]
                w2, x2, y2, z2 = tpos_local_rot[i]
                q = np.array(
                    [
                        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
                    ],
                    dtype=np.float32,
                )
                qn = float(np.linalg.norm(q))
                tpos_global_rot[i] = q / qn if qn > 1e-8 else np.array([1, 0, 0, 0], dtype=np.float32)

        # Pairwise shortest-path graph distances and kinematic relations
        max_path_len = 16
        adj: list[list[int]] = [[] for _ in range(n)]
        for i, p in enumerate(parents):
            if p != -1:
                adj[i].append(p)
                adj[p].append(i)

        joint_graph_dists = np.full((n, n), max_path_len, dtype=np.int16)
        for src in range(n):
            joint_graph_dists[src, src] = 0
            q_bfs = [src]
            while q_bfs:
                u = q_bfs.pop(0)
                d_next = int(joint_graph_dists[src, u]) + 1
                if d_next >= max_path_len:
                    continue
                for v in adj[u]:
                    if joint_graph_dists[src, v] > d_next:
                        joint_graph_dists[src, v] = d_next
                        q_bfs.append(v)

        # Ancestor sets for relation classification
        ancestors: list[set[int]] = [set() for _ in range(n)]
        for i in range(n):
            cur = parents[i]
            while cur != -1:
                ancestors[i].add(cur)
                cur = parents[cur]

        joint_relations = np.full((n, n), 6, dtype=np.int16)
        for i in range(n):
            for j in range(n):
                if i == j:
                    joint_relations[i, j] = 0
                elif parents[i] == j:
                    joint_relations[i, j] = 1
                elif parents[j] == i:
                    joint_relations[i, j] = 2
                elif parents[i] != -1 and parents[i] == parents[j]:
                    joint_relations[i, j] = 3
                elif j in ancestors[i]:
                    joint_relations[i, j] = 4
                elif i in ancestors[j]:
                    joint_relations[i, j] = 5

        object_type = slugify_prompt(meta.asset_name or "custom_rig", max_len=48)
        entry: dict[str, Any] = {
            "object_type": object_type,
            "parents": parents,
            "offsets": offsets,
            "tpos_offsets": offsets.copy(),
            "tpos_first_frame": tpos_first_frame,
            "joint_names": joint_names,
            "clean_joint_names": clean_joint_names,
            "tpos_local_rotations": tpos_local_rot,
            "tpos_global_rotations": tpos_global_rot,
            "joint_graph_dists": joint_graph_dists,
            "joint_relations": joint_relations,
            "root_index": np.int32(root_index),
            "canonical_scale": canonical_scale,
            "source_scale_factor": np.float32(meta.scale_factor),
        }
        return {object_type: entry}
