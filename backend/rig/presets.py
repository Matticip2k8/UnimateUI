"""Official UniMate model checkpoint catalog and rig preset definitions."""

from __future__ import annotations

from backend.schemas import ModelSpec, RigPresetSpec

MODEL_CATALOG: list[ModelSpec] = [
    ModelSpec(
        id="unimate_uniml3d_f60_v3",
        label="UniMate v3 · Universal",
        short_label="UniMate v3",
        params="74M",
        vram_gb=3.8,
        recommended=True,
        topologies=["arbitrary", "humanoid_mixamo", "humanoid_vrm", "quadruped", "avian"],
        hf_repo="Linzhan/UniMate",
        checkpoint_relpath="unimate_uniml3d_f60_v3/checkpoints/checkpoint_step_150000.pt",
        description="Graph-aware attention bias + AdaLN text conditioning trained on UniML3D.",
    ),
    ModelSpec(
        id="unimate_uniml3d_f60_v3_cross_attn",
        label="UniMate v3 · Cross-Attn",
        short_label="UniMate v3 CA",
        params="66M",
        vram_gb=3.4,
        recommended=False,
        topologies=["arbitrary", "humanoid_mixamo", "humanoid_vrm", "quadruped", "avian"],
        hf_repo="Linzhan/UniMate",
        checkpoint_relpath="unimate_uniml3d_f60_v3_cross_attn/checkpoints/checkpoint_step_150000.pt",
        description="Full attention variant with cross-attention text conditioning.",
    ),
    ModelSpec(
        id="unimate_mixamo_f60_v2",
        label="UniMate v2 · Mixamo",
        short_label="UniMate Mixamo",
        params="48M",
        vram_gb=2.6,
        recommended=False,
        topologies=["humanoid_mixamo", "humanoid_vrm"],
        hf_repo="Linzhan/UniMate",
        checkpoint_relpath="unimate_mixamo_f60_v2/checkpoints/checkpoint_step_150000.pt",
        description="Lightweight checkpoint specialized for 22-joint Mixamo humanoid rigs.",
    ),
    ModelSpec(
        id="unimate_truebones_f60_v2",
        label="UniMate v2 · Truebones",
        short_label="UniMate Truebones",
        params="48M",
        vram_gb=2.6,
        recommended=False,
        topologies=["quadruped", "avian", "arbitrary"],
        hf_repo="Linzhan/UniMate",
        checkpoint_relpath="unimate_truebones_f60_v2/checkpoints/checkpoint_step_150000.pt",
        description="Lightweight checkpoint specialized for animal, creature, and non-humanoid rigs.",
    ),
]

MODEL_BY_ID: dict[str, ModelSpec] = {model.id: model for model in MODEL_CATALOG}

RIG_PRESETS: list[RigPresetSpec] = [
    RigPresetSpec(
        id="auto",
        label="Auto-Detect",
        short_label="Auto",
        description="Automatically infer joint roles from uploaded skeleton hierarchy.",
    ),
    RigPresetSpec(
        id="humanoid_mixamo",
        label="Humanoid (Mixamo)",
        short_label="Humanoid",
        description="Standard bipedal rig (Hips, Spine, Arms, Legs).",
    ),
    RigPresetSpec(
        id="humanoid_vrm",
        label="Humanoid (VRM / Rigify)",
        short_label="VRM / Rigify",
        description="Bipedal avatar rig using J_Bip_ or DEF- bone naming.",
    ),
    RigPresetSpec(
        id="quadruped",
        label="Quadruped",
        short_label="Quadruped",
        description="Four-legged animal or robotic skeleton with optional tail.",
    ),
    RigPresetSpec(
        id="avian",
        label="Avian / Winged",
        short_label="Winged",
        description="Bird or winged creature skeleton with paired wing chains.",
    ),
    RigPresetSpec(
        id="arbitrary",
        label="Arbitrary / Generic",
        short_label="Arbitrary",
        description="Topology-agnostic kinematic tree (mechs, props, tentacles).",
    ),
]
