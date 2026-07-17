"""Regression: factorial Cell A NMSE matches direct tensor + checkpoint path."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from csixenv.baselines.pca import train_rms  # noqa: E402
from csixenv.datasets import CSIDataset  # noqa: E402
from csixenv.eval.factorial import (  # noqa: E402
    CELLS,
    discover_e1_checkpoints,
    eval_model_on_x,
    load_normalized_tensor,
    parse_seed,
    per_user_nmse_on_x,
    verify_v2,
)
from csixenv.eval.runner import load_checkpoint  # noqa: E402
from csixenv.models.losses import nmse_loss  # noqa: E402


@pytest.mark.skipif(
    not (REPO / "results/checkpoints/nmse_aligned_r128_seed42.pt").exists(),
    reason="E1 r=128 checkpoints missing",
)
def test_cell_a_five_user_nmse_matches_eval_path():
    """Cell A: five-user NMSE from stored x / s_fit + checkpoint matches factorial."""
    pytest.importorskip("torch")
    import torch

    root = REPO
    cell = CELLS["A"]
    verify_v2(root)
    x_norm = load_normalized_tensor(root, cell)
    ckpt = discover_e1_checkpoints(root, r=128)[0]
    model, _ = load_checkpoint(ckpt, device="cpu")
    model.eval()

    # Direct path: per-user x from preprocess (includes s_u), then divide by E1 s_fit.
    x_store, _, _ = CSIDataset(root, "e4_raymobtime", "test", fit_id=cell.tensor_fit).numpy()
    s_fit = train_rms(root, cell.scale_fit)
    x_manual = x_store[:5] / s_fit

    # Per-user NMSE for first five users.
    pu = per_user_nmse_on_x(model, x_norm, device="cpu")
    manual: list[float] = []
    with torch.no_grad():
        for i in range(5):
            xb = torch.from_numpy(x_manual[i : i + 1].astype(np.float32))
            x_hat, _ = model(xb)
            manual.append(float(nmse_loss(x_hat, xb)))

    assert np.allclose(x_manual, x_norm[:5], rtol=0, atol=1e-6)
    assert np.allclose(manual, pu[:5], rtol=0, atol=1e-5)
    assert float(np.mean(pu[:5])) == pytest.approx(
        eval_model_on_x(model, x_norm[:5], device="cpu")[0], rel=0, abs=1e-6
    )
    assert parse_seed(ckpt) == 42


def test_train_rms_differs_between_e1_and_e4_namespaces():
    """Factorial scale axis swaps dataset-level train_rms, not per-user user_scale."""
    root = REPO
    e1_rms = train_rms(root, "e1_umi")
    e4_rms = train_rms(root, "e4_raymobtime")
    assert e1_rms > 0 and e4_rms > 0
    assert e1_rms != pytest.approx(e4_rms, rel=0.01)
