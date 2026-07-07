"""Evaluation runner and aggregation tests."""

from __future__ import annotations

import json

from pathlib import Path

import numpy as np
import pytest
import torch

from csixenv.eval.runner import (
    ENV_ALIASES,
    aggregate_seed_metrics,
    resolve_env,
    run_evaluation,
    to_latex_table,
)
from tests.test_manifest import _make_project


def _eval_project(tmp_path):
    import shutil

    root = _make_project(tmp_path)
    real = Path(__file__).resolve().parents[1]
    shutil.copy(real / "configs/default.yaml", root / "configs/default.yaml")
    return root


def test_resolve_env_aliases():
    assert resolve_env("e1") == "e1_umi"
    assert resolve_env("e4") == "e4_raymobtime"
    with pytest.raises(ValueError):
        resolve_env("e99")


def test_aggregate_seed_metrics():
    rows = [{"nmse_mean": 0.1}, {"nmse_mean": 0.3}]
    agg = aggregate_seed_metrics(rows, "nmse_mean")
    assert agg["n"] == 2
    assert agg["mean"] == pytest.approx(0.2)
    assert agg["std"] == pytest.approx(0.1)


def test_latex_table_nonempty():
    summary = {
        "by_loss_env": {
            "nmse": {
                "e2_uma/zero_shot": {
                    "nmse_mean": {"mean": 0.12, "std": 0.01},
                    "zf_se_rec": {"mean": 3.4},
                    "zf_se_loss_pct": {"mean": 5.0},
                    "mrt_se_loss_pct": {"mean": 2.0},
                }
            }
        }
    }
    tex = to_latex_table(summary)
    assert r"\begin{tabular}" in tex
    assert "e2_uma/zero_shot" in tex


def _save_tiny_checkpoint(root, name: str, seed: int = 42):
    from csixenv.models.autoencoder import CSIAutoencoder

    ckpt_dir = root / "results/checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    mcfg = {
        "latent_dim": 8,
        "in_shape": (2, 32, 64),
    }
    model = CSIAutoencoder(
        latent_dim=mcfg["latent_dim"],
        in_shape=mcfg["in_shape"],
    )
    path = ckpt_dir / name
    torch.save(
        {
            "loss": "nmse" if "nmse" in name else "precoding",
            "seed": seed,
            "manifest_sha256": "test",
            "model_state_dict": model.state_dict(),
            "model_config": {
                "latent_dim": mcfg["latent_dim"],
                "in_shape": list(mcfg["in_shape"]),
                "architecture": "csinet_linear_pca_init",
            },
            "train_rms": 1.0,
        },
        path,
    )
    return path


def test_zero_shot_evaluation_smoke(tmp_path):
    root = _eval_project(tmp_path)
    from csixenv import manifest

    manifest.build(root, "e1_umi")
    manifest.build(root, "e2_uma")
    _save_tiny_checkpoint(root, "nmse_seed42.pt")

    report = run_evaluation(
        root,
        ["e1", "e2"],
        "zero-shot",
        checkpoint_paths=[root / "results/checkpoints/nmse_seed42.pt"],
        device="cpu",
    )
    assert report["mode"] == "zero-shot"
    assert len(report["checkpoints"]) == 1
    assert "e1_umi" in report["checkpoints"][0]["environments"]
    assert "zero_shot" in report["checkpoints"][0]["environments"]["e2_uma"]
    assert "by_loss_env" in report


def test_few_shot_evaluation_smoke(tmp_path):
    root = _eval_project(tmp_path)
    from csixenv import manifest

    manifest.build(root, "e1_umi")
    manifest.build(root, "e2_uma")
    _save_tiny_checkpoint(root, "nmse_seed42.pt")

    report = run_evaluation(
        root,
        ["e2"],
        "few-shot",
        shots=[3],
        checkpoint_paths=[root / "results/checkpoints/nmse_seed42.pt"],
        device="cpu",
    )
    key = "few_shot_3"
    assert key in report["checkpoints"][0]["environments"]["e2_uma"]
