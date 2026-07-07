"""Tamper detection, disjointness, and freeze semantics for manifests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from csixenv import manifest


def _make_project(tmp: Path) -> Path:
    """Minimal fake project with e1_umi (6 users) and e2_uma (50 users)."""
    root = tmp / "proj"
    (root / "configs/environments").mkdir(parents=True)
    (root / "data/processed/_fitted").mkdir(parents=True)

    e1_cfg = {
        "env_id": "e1_umi",
        "role": "train",
        "simulator": "sionna",
        "scenario": "UMi",
    }
    e2_cfg = {
        "env_id": "e2_uma",
        "role": "zero_shot_test",
        "simulator": "sionna",
        "scenario": "UMa",
    }
    (root / "configs/environments/e1_umi.yaml").write_text(
        f"env_id: {e1_cfg['env_id']}\nrole: {e1_cfg['role']}\n"
        f"simulator: {e1_cfg['simulator']}\nscenario: {e1_cfg['scenario']}\n"
    )
    (root / "configs/environments/e2_uma.yaml").write_text(
        f"env_id: {e2_cfg['env_id']}\nrole: {e2_cfg['role']}\n"
        f"simulator: {e2_cfg['simulator']}\nscenario: {e2_cfg['scenario']}\n"
    )

    beam = np.arange(32, dtype=np.int64)
    np.save(root / "data/processed/_fitted/beam_indices.npy", beam)
    (root / "data/processed/_fitted/scale.json").write_text(
        json.dumps({"train_rms": 1.0})
    )
    (root / "data/processed/_fitted/fit_meta.json").write_text(
        json.dumps({"raw_h_sha256": "test", "fit_env": "e1_umi"})
    )

    for env, u in [("e1_umi", 6), ("e2_uma", 50)]:
        out = root / "data/processed" / env
        out.mkdir(parents=True)
        x = np.random.randn(u, 2, 32, 64).astype(np.float32)
        np.save(out / "x.npy", x)
        np.save(out / "user_scale.npy", np.ones(u, dtype=np.float64))
        raw = root / "data/raw" / env
        raw.mkdir(parents=True, exist_ok=True)
        H = (np.random.randn(u, 64, 256) + 1j * np.random.randn(u, 64, 256)).astype(
            np.complex64
        )
        np.save(raw / "H.npy", H)

    split = {"train": [0, 1, 2], "val": [3], "test": [4, 5]}
    (root / "data/processed/_fitted/e1_split.json").write_text(json.dumps(split))
    return root


def test_build_e1_splits_from_preprocessing(tmp_path):
    root = _make_project(tmp_path)
    out = manifest.build(root, "e1_umi")
    m = manifest.load(root, "e1_umi")
    assert out.exists()
    assert m["splits"]["train"] == [0, 1, 2]
    assert m["splits"]["val"] == [3]
    assert m["splits"]["test"] == [4, 5]
    assert len(m["files"]) == 7  # 2 processed + 1 raw + 4 fitted


def test_build_e2_adaptation_and_test_disjoint(tmp_path):
    root = _make_project(tmp_path)
    manifest.build(root, "e2_uma")
    m = manifest.load(root, "e2_uma")
    adapt = set(m["splits"]["adaptation"])
    test = set(m["splits"]["test"])
    assert adapt.isdisjoint(test)
    assert len(adapt) == 10  # 50 // 5
    assert len(test) == 40


def test_build_refuses_overwrite_without_force(tmp_path):
    root = _make_project(tmp_path)
    manifest.build(root, "e1_umi")
    with pytest.raises(manifest.ManifestError, match="already exists"):
        manifest.build(root, "e1_umi")
    manifest.build(root, "e1_umi", force=True)


def test_verify_passes_on_intact_files(tmp_path):
    root = _make_project(tmp_path)
    manifest.build(root, "e1_umi")
    manifest.verify(root, "e1_umi")


def test_verify_detects_tampering(tmp_path):
    root = _make_project(tmp_path)
    manifest.build(root, "e1_umi")
    x_path = root / "data/processed/e1_umi/x.npy"
    data = np.load(x_path)
    data[0, 0, 0, 0] += 1.0
    np.save(x_path, data)
    with pytest.raises(manifest.ManifestError, match="hash mismatch"):
        manifest.verify(root, "e1_umi")


def test_subset_indices_unknown_raises(tmp_path):
    root = _make_project(tmp_path)
    manifest.build(root, "e1_umi")
    m = manifest.load(root, "e1_umi")
    with pytest.raises(manifest.ManifestError, match="unknown subset"):
        manifest.subset_indices(m, "adaptation")


def test_assert_disjoint_train_vs_eval(tmp_path):
    root = _make_project(tmp_path)
    manifest.build(root, "e1_umi")
    manifest.build(root, "e2_uma")
    m1 = manifest.load(root, "e1_umi")
    m2 = manifest.load(root, "e2_uma")
    manifest.assert_disjoint(m1, m2)


def test_assert_disjoint_rejects_same_env(tmp_path):
    root = _make_project(tmp_path)
    manifest.build(root, "e1_umi")
    m = manifest.load(root, "e1_umi")
    with pytest.raises(manifest.ManifestError, match="against itself"):
        manifest.assert_disjoint(m, m)


def test_assert_disjoint_detects_copied_data(tmp_path):
    root = _make_project(tmp_path)
    manifest.build(root, "e1_umi")
    # Copy e1 tensors into a fake e3 env (byte-identical leakage).
    e3 = root / "data/processed/e3_copy"
    e3.mkdir(parents=True)
    (root / "configs/environments/e3_copy.yaml").write_text(
        "env_id: e3_copy\nrole: test\nsimulator: sionna\nscenario: copy\n"
    )
    import shutil

    shutil.copy(root / "data/processed/e1_umi/x.npy", e3 / "x.npy")
    shutil.copy(root / "data/processed/e1_umi/user_scale.npy", e3 / "user_scale.npy")
    raw3 = root / "data/raw/e3_copy"
    raw3.mkdir(parents=True)
    shutil.copy(root / "data/raw/e1_umi/H.npy", raw3 / "H.npy")
    manifest.build(root, "e3_copy")
    m1 = manifest.load(root, "e1_umi")
    m3 = manifest.load(root, "e3_copy")
    with pytest.raises(manifest.ManifestError, match="shared file content"):
        manifest.assert_disjoint(m1, m3)
