"""Tests for the UniMate Studio FastAPI backend, rig adapter, and engines."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.inference.base import CancellationToken, MissingDependencyError, WeightsNotFoundError
from backend.inference.unimate_engine import RealUniMateEngine
from backend.main import create_app
from backend.rig.adapter import RigAdapter, wxyz_to_xyzw
from backend.schemas import GenerateRequest, RigConfig, SkeletonMetadata


def _make_humanoid_meta() -> dict:
    joints = [
        ("Hips", -1, [0.0, 0.96, 0.0]),
        ("Spine", 0, [0.0, 1.12, 0.0]),
        ("Spine1", 1, [0.0, 1.28, 0.0]),
        ("Neck", 2, [0.0, 1.48, 0.0]),
        ("Head", 3, [0.0, 1.62, 0.0]),
        ("LeftShoulder", 2, [0.08, 1.42, 0.0]),
        ("LeftArm", 5, [0.22, 1.40, 0.0]),
        ("LeftForeArm", 6, [0.44, 1.24, 0.0]),
        ("LeftHand", 7, [0.60, 1.05, 0.0]),
        ("RightShoulder", 2, [-0.08, 1.42, 0.0]),
        ("RightArm", 9, [-0.22, 1.40, 0.0]),
        ("RightForeArm", 10, [-0.44, 1.24, 0.0]),
        ("RightHand", 11, [-0.60, 1.05, 0.0]),
        ("LeftUpLeg", 0, [0.11, 0.90, 0.0]),
        ("LeftLeg", 13, [0.11, 0.49, 0.0]),
        ("LeftFoot", 14, [0.11, 0.08, 0.0]),
        ("RightUpLeg", 0, [-0.11, 0.90, 0.0]),
        ("RightLeg", 16, [-0.11, 0.49, 0.0]),
        ("RightFoot", 17, [-0.11, 0.08, 0.0]),
    ]
    return {
        "asset_name": "demo_humanoid",
        "source_format": "builtin",
        "bone_count": len(joints),
        "root_joint": "Hips",
        "detected_convention": "mixamo",
        "scale_factor": 1.0,
        "joint_names": [j[0] for j in joints],
        "parents": [j[1] for j in joints],
        "rest_positions": [j[2] for j in joints],
        "rest_local_positions": [j[2] for j in joints],
        "rest_local_quaternions": [[0.0, 0.0, 0.0, 1.0] for _ in joints],
    }


def _make_quadruped_meta() -> dict:
    joints = [
        ("Pelvis", -1, [0.0, 0.6, 0.0]),
        ("Spine", 0, [0.0, 0.62, 0.28]),
        ("Neck", 1, [0.0, 0.72, 0.48]),
        ("Head", 2, [0.0, 0.80, 0.62]),
        ("FrontLeftLeg", 1, [0.18, 0.32, 0.30]),
        ("FrontRightLeg", 1, [-0.18, 0.32, 0.30]),
        ("BackLeftLeg", 0, [0.18, 0.32, -0.20]),
        ("BackRightLeg", 0, [-0.18, 0.32, -0.20]),
        ("Tail_01", 0, [0.0, 0.62, -0.35]),
    ]
    return {
        "asset_name": "demo_dog",
        "source_format": "glb",
        "bone_count": len(joints),
        "root_joint": "Pelvis",
        "detected_convention": "quadruped",
        "scale_factor": 1.0,
        "joint_names": [j[0] for j in joints],
        "parents": [j[1] for j in joints],
        "rest_positions": [j[2] for j in joints],
    }


def _make_arbitrary_meta() -> dict:
    joints = [
        ("BaseNode", -1, [0.0, 0.0, 0.0]),
        ("SegmentA", 0, [0.0, 0.4, 0.0]),
        ("SegmentB", 1, [0.0, 0.8, 0.0]),
        ("TipNode", 2, [0.0, 1.2, 0.0]),
    ]
    return {
        "asset_name": "tentacle",
        "source_format": "glb",
        "bone_count": len(joints),
        "root_joint": "BaseNode",
        "detected_convention": "generic_rigged",
        "scale_factor": 1.0,
        "joint_names": [j[0] for j in joints],
        "parents": [j[1] for j in joints],
        "rest_positions": [j[2] for j in joints],
    }


@pytest.fixture()
def client() -> TestClient:
    app = create_app(Settings(mode="mock", static_dist_dir=Path("/nonexistent/dist")))
    return TestClient(app)


def _assert_unit_quats(values: list[float], num_frames: int) -> None:
    assert len(values) == num_frames * 4
    for i in range(num_frames):
        x, y, z, w = values[i * 4 : (i + 1) * 4]
        norm = math.sqrt(x * x + y * y + z * z + w * w)
        assert abs(norm - 1.0) < 1e-3, f"Non-unit quaternion norm {norm} at frame {i}"


def test_metadata_endpoints(client: TestClient) -> None:
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["mode"] == "mock"

    gpu = client.get("/api/gpu")
    assert gpu.status_code == 200
    assert "device_name" in gpu.json()
    assert gpu.json()["engine_mode"] == "mock"

    purge = client.post("/api/gpu/purge")
    assert purge.status_code == 200

    models = client.get("/api/models")
    assert models.status_code == 200
    ids = [m["id"] for m in models.json()]
    assert "unimate_uniml3d_f60_v3" in ids

    rigs = client.get("/api/rigs")
    assert rigs.status_code == 200
    assert any(r["id"] == "auto" for r in rigs.json())


def test_generate_sync_humanoid(client: TestClient) -> None:
    meta = _make_humanoid_meta()
    resp = client.post(
        "/api/generate",
        json={
            "model_id": "unimate_uniml3d_f60_v3",
            "rig_config": {"preset": "humanoid_mixamo", "fps": 30, "num_frames": 60},
            "prompt": "Walk forward briskly and wave right hand",
            "skeleton_metadata": meta,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["backend_mode"] == "mock"
    assert data["rotation_space"] == "delta"
    assert data["num_frames"] == 60
    assert len(data["times"]) == 60
    assert len(data["root_positions"]) == 60 * 3
    for j_name in meta["joint_names"]:
        assert j_name in data["rotations"]
        _assert_unit_quats(data["rotations"][j_name], 60)


def test_generate_quadruped_and_arbitrary(client: TestClient) -> None:
    for meta, preset, prompt in [
        (_make_quadruped_meta(), "quadruped", "Trot forward happily"),
        (_make_arbitrary_meta(), "arbitrary", "Sway gently"),
    ]:
        resp = client.post(
            "/api/generate",
            json={
                "model_id": "unimate_truebones_f60_v2",
                "rig_config": {"preset": preset, "fps": 30, "num_frames": 30},
                "prompt": prompt,
                "skeleton_metadata": meta,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["num_frames"] == 30
        for j_name in meta["joint_names"]:
            _assert_unit_quats(data["rotations"][j_name], 30)


def test_async_job_poll_and_cancel(client: TestClient) -> None:
    meta = _make_humanoid_meta()
    submit = client.post(
        "/api/jobs/generate",
        json={
            "model_id": "unimate_uniml3d_f60_v3",
            "rig_config": {"preset": "auto", "fps": 30, "num_frames": 45},
            "prompt": "Dance with energy",
            "skeleton_metadata": meta,
        },
    )
    assert submit.status_code == 202
    job_id = submit.json()["job_id"]

    status_data = None
    for _ in range(40):
        poll = client.get(f"/api/jobs/{job_id}")
        assert poll.status_code == 200
        status_data = poll.json()
        if status_data["status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.05)

    assert status_data is not None
    assert status_data["status"] == "completed"
    assert status_data["progress"] == 1.0
    assert status_data["result"]["num_frames"] == 45

    # Submit a job and cancel it immediately
    submit2 = client.post(
        "/api/jobs/generate",
        json={
            "model_id": "unimate_uniml3d_f60_v3",
            "rig_config": {"preset": "auto", "fps": 30, "num_frames": 60},
            "prompt": "Jump high",
            "skeleton_metadata": meta,
        },
    )
    assert submit2.status_code == 202
    job_id2 = submit2.json()["job_id"]
    cancel = client.post(f"/api/jobs/{job_id2}/cancel")
    assert cancel.status_code == 200
    assert cancel.json()["status"] == "cancelled"


def test_reject_unrigged_and_cyclic_skeletons(client: TestClient) -> None:
    unrigged = client.post(
        "/api/jobs/generate",
        json={
            "model_id": "unimate_uniml3d_f60_v3",
            "rig_config": {"preset": "auto", "fps": 30, "num_frames": 60},
            "prompt": "Walk forward",
            "skeleton_metadata": {
                "asset_name": "cube",
                "source_format": "glb",
                "bone_count": 0,
                "root_joint": "",
                "joint_names": [],
                "parents": [],
                "rest_positions": [],
            },
        },
    )
    assert unrigged.status_code == 422
    assert unrigged.json()["detail"]["code"] == "INVALID_RIG"

    cyclic = client.post(
        "/api/generate",
        json={
            "model_id": "unimate_uniml3d_f60_v3",
            "rig_config": {"preset": "auto", "fps": 30, "num_frames": 60},
            "prompt": "Walk forward",
            "skeleton_metadata": {
                "asset_name": "bad_rig",
                "source_format": "glb",
                "bone_count": 3,
                "root_joint": "A",
                "joint_names": ["A", "B", "C"],
                "parents": [-1, 2, 1],
                "rest_positions": [[0, 0, 0], [0, 1, 0], [0, 2, 0]],
            },
        },
    )
    assert cyclic.status_code == 422
    assert "Cyclic" in cyclic.json()["detail"]["message"]


def test_rig_adapter_math() -> None:
    q_wxyz = np.array([[2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    q_xyzw = wxyz_to_xyzw(q_wxyz)
    np.testing.assert_allclose(q_xyzw[0], [0.0, 0.0, 0.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(q_xyzw[1], [0.0, 1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(q_xyzw[2], [0.0, 0.0, 0.0, 1.0], atol=1e-6)

    meta = SkeletonMetadata(**_make_humanoid_meta())
    cond = RigAdapter.build_unimate_cond(meta)
    assert len(cond) == 1
    entry = next(iter(cond.values()))
    assert len(entry["parents"]) == 19
    assert entry["tpos_first_frame"].shape == (19, 3)
    assert entry["offsets"].shape == (19, 3)
    assert entry["tpos_local_rotations"].shape == (19, 4)
    assert entry["tpos_global_rotations"].shape == (19, 4)
    assert entry["joint_graph_dists"].shape == (19, 19)
    assert entry["joint_relations"].shape == (19, 19)
    assert abs(float(entry["tpos_first_frame"][:, 1].min())) < 1e-5
    assert abs(float(entry["tpos_first_frame"][:, 1].max()) - 1.0) < 1e-5


def test_real_engine_reports_missing_deps_or_weights(tmp_path: Path) -> None:
    settings = Settings(
        mode="real",
        weights_dir=tmp_path / "weights",
        repo_dir=tmp_path / "UniMate",
        auto_download=False,
    )
    engine = RealUniMateEngine(settings)
    req = GenerateRequest(
        model_id="unimate_uniml3d_f60_v3",
        rig_config=RigConfig(preset="auto", fps=30, num_frames=30),
        prompt="Walk forward",
        skeleton_metadata=SkeletonMetadata(**_make_humanoid_meta()),
    )
    with pytest.raises((MissingDependencyError, WeightsNotFoundError)):
        engine.generate(req, CancellationToken())
