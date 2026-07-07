"""Gate test: namespaced _fitted refactor preserves Protocol v1 E1 artifacts."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from csixenv.baselines.pca import fit_pca, load_normalized, load_pca, train_rms
from csixenv.fitted import (
    DEFAULT_FIT_ID,
    NAMESPACED_SPLIT_NAME,
    canon_sign,
    fitted_dir,
    sha256_file,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
V1_MANIFEST = REPO_ROOT / "data/manifests/e1_umi_manifest.json"

V1_BEAM_SHA = "ec34c78570a3dfccbde55a51d70de7c50db1df529280616de9531ed44b0ba659"
V1_SCALE_SHA = "9f8598de563f04a25c13b1a24edcb4a7397b4ae6478d98de715ec116fb45f67d"
V1_SPLIT_SHA = "a6417375d2d7b0d8d02d0bda60057ceae508f4711db401fb49b083c21fa9c1fa"
V1_META_SHA = "396bc8acb31cc2bd41906ba2db2ccaa05eb9bb82e13e538945de7009d779d030"

SWEEP_R = (32, 64, 128, 256)


def _v1_hashes_from_manifest() -> dict[str, str]:
    if not V1_MANIFEST.exists():
        return {
            "beam_indices.npy": V1_BEAM_SHA,
            "scale.json": V1_SCALE_SHA,
            NAMESPACED_SPLIT_NAME: V1_SPLIT_SHA,
            "fit_meta.json": V1_META_SHA,
        }
    files = json.loads(V1_MANIFEST.read_text())["files"]
    return {
        "beam_indices.npy": files["data/processed/_fitted/beam_indices.npy"],
        "scale.json": files["data/processed/_fitted/scale.json"],
        NAMESPACED_SPLIT_NAME: files["data/processed/_fitted/e1_split.json"],
        "fit_meta.json": files["data/processed/_fitted/fit_meta.json"],
    }


def _run_preprocess_refit_fitted(root: Path) -> None:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts/preprocess.py"),
        "--fit-env",
        DEFAULT_FIT_ID,
        "--envs",
        DEFAULT_FIT_ID,
        "--refit-fitted",
        "--root",
        str(root),
    ]
    subprocess.run(cmd, check=True, cwd=REPO_ROOT)


@pytest.fixture
def v1_repo_copy(tmp_path):
    """Copy minimal E1 raw + legacy fitted artifacts into an isolated project root."""
    root = tmp_path / "proj"
    shutil.copytree(REPO_ROOT / "data/raw/e1_umi", root / "data/raw/e1_umi")
    shutil.copytree(REPO_ROOT / "configs", root / "configs")
    legacy = root / "data/processed/_fitted"
    legacy.mkdir(parents=True)
    src_legacy = REPO_ROOT / "data/processed/_fitted"
    for name in ("beam_indices.npy", "scale.json", "e1_split.json", "fit_meta.json"):
        shutil.copy2(src_legacy / name, legacy / name)
    if (REPO_ROOT / "data/processed/e1_umi").exists():
        shutil.copytree(REPO_ROOT / "data/processed/e1_umi", root / "data/processed/e1_umi")
    return root


@pytest.mark.skipif(
    not (REPO_ROOT / "data/raw/e1_umi/H.npy").exists(),
    reason="E1 raw H.npy not present",
)
def test_v1_e1_fitted_reproduces_on_real_repo():
    """Strict byte gate on beams/scale/split/meta; PCA numerical bridge vs lazy fit."""
    root = REPO_ROOT
    namespaced = fitted_dir(root, DEFAULT_FIT_ID)
    if namespaced.exists():
        shutil.rmtree(namespaced)

    _run_preprocess_refit_fitted(root)

    expected = _v1_hashes_from_manifest()
    fitted_root = fitted_dir(root, DEFAULT_FIT_ID)
    assert sha256_file(fitted_root / "beam_indices.npy") == expected["beam_indices.npy"]
    assert sha256_file(fitted_root / "scale.json") == expected["scale.json"]
    assert sha256_file(fitted_root / NAMESPACED_SPLIT_NAME) == expected[NAMESPACED_SPLIT_NAME]
    assert sha256_file(fitted_root / "fit_meta.json") == expected["fit_meta.json"]

    rms = train_rms(root, DEFAULT_FIT_ID)
    ref_train_x = load_normalized(root, DEFAULT_FIT_ID, "train", rms=rms, fit_id=DEFAULT_FIT_ID)
    for r in SWEEP_R:
        eager = load_pca(fitted_root / f"pca_r{r}.npz")
        ref = fit_pca(ref_train_x, r)
        assert np.allclose(eager["mu"], ref["mu"], atol=1e-6)
        assert np.allclose(
            canon_sign(eager["components"]),
            canon_sign(ref["components"]),
            atol=1e-6,
        )
        assert (fitted_root / f"pca_r{r}.npz").exists()


@pytest.mark.skipif(
    not (REPO_ROOT / "data/raw/e1_umi/H.npy").exists(),
    reason="E1 raw H.npy not present",
)
def test_v1_manifest_still_verifies_after_namespaced_refit():
    root = REPO_ROOT
    from csixenv import manifest

    manifest.verify(root, DEFAULT_FIT_ID)


def test_v1_e1_fitted_reproduces_isolated(v1_repo_copy):
    root = v1_repo_copy
    _run_preprocess_refit_fitted(root)

    expected = _v1_hashes_from_manifest()
    fitted_root = fitted_dir(root, DEFAULT_FIT_ID)
    assert sha256_file(fitted_root / "beam_indices.npy") == expected["beam_indices.npy"]
    assert sha256_file(fitted_root / "scale.json") == expected["scale.json"]
    assert sha256_file(fitted_root / NAMESPACED_SPLIT_NAME) == expected[NAMESPACED_SPLIT_NAME]
    assert sha256_file(fitted_root / "fit_meta.json") == expected["fit_meta.json"]

    rms = train_rms(root, DEFAULT_FIT_ID)
    x = np.load(root / "data/processed/e1_umi/x.npy")
    split = json.loads((fitted_root / NAMESPACED_SPLIT_NAME).read_text())
    ref_train_x = (x[split["train"]] / rms).reshape(len(split["train"]), -1)
    for r in SWEEP_R:
        eager = load_pca(fitted_root / f"pca_r{r}.npz")
        ref = fit_pca(ref_train_x, r)
        assert np.allclose(eager["mu"], ref["mu"], atol=1e-6)
        assert np.allclose(
            canon_sign(eager["components"]),
            canon_sign(ref["components"]),
            atol=1e-6,
        )
