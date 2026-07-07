"""Compressibility metrics: MSE-PCA reference, ρ_NMSE, user-power CV.

ρ_NMSE = AE_NMSE / linear_NMSE_AE  — does the conv path help? (1.0 = no gain)
ρ_MSE_REF = AE_NMSE / MSE_PCA_NMSE — vs Frobenius-optimal PCA scored with NMSE;
    not the NMSE floor; diverges from ρ_NMSE when per-user power CV is large.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from csixenv.baselines.pca import (
    load_normalized,
    load_pca,
    pca_artifact_path,
    pca_nmse,
    reconstruct_pca,
    train_rms,
)
from csixenv.datasets import CSIDataset
from csixenv.eval.runner import load_checkpoint
from csixenv.fitted import DEFAULT_FIT_ID
from csixenv.models.losses import nmse_loss

METRIC_DEFINITIONS = {
    "rho_nmse": "AE transform NMSE / linear-NMSE-AE at same r (1.0 = conv adds nothing)",
    "rho_mse_ref": "AE transform NMSE / MSE-PCA reference scored with NMSE (not the NMSE floor)",
    "mse_pca_reference_nmse": "Rank-r PCA fit on train MSE (SVD); reconstruction scored with per-user NMSE",
    "user_power_cv": "std(||x_i||^2) / mean(||x_i||^2) on normalized beam-DCT rows (predicts ρ_MSE_REF vs ρ_NMSE gap)",
}

ENV_EVAL_FIT = {
    "e1_umi": DEFAULT_FIT_ID,
    "e2_uma": DEFAULT_FIT_ID,
    "e3_rma": DEFAULT_FIT_ID,
    "e4_raymobtime": DEFAULT_FIT_ID,
}


def user_power_cv(
    root: str | Path,
    env_id: str,
    subset: str = "test",
    *,
    fit_id: str | None = None,
) -> dict[str, float]:
    """Per-user squared-norm CV on normalized transform-domain rows."""
    root = Path(root)
    fit_id = fit_id or ENV_EVAL_FIT.get(env_id, DEFAULT_FIT_ID)
    rms = train_rms(root, fit_id)
    x = load_normalized(root, env_id, subset, rms=rms, fit_id=fit_id)
    norms = np.sum(x**2, axis=1)
    mean = float(norms.mean())
    std = float(norms.std())
    return {
        "env_id": env_id,
        "fit_id": fit_id,
        "subset": subset,
        "mean_sq_norm": mean,
        "std_sq_norm": std,
        "cv": float(std / mean) if mean > 0 else float("nan"),
        "min_sq_norm": float(norms.min()),
        "max_sq_norm": float(norms.max()),
    }


def user_power_cv_table(
    root: str | Path,
    envs: tuple[str, ...],
    subset: str = "test",
    *,
    extra: tuple[tuple[str, str], ...] = (),
) -> dict[str, Any]:
    """CV table for default zero-shot fit_id per env plus optional (env, fit_id) pairs."""
    root = Path(root)
    rows: list[dict[str, Any]] = []
    for env_id in envs:
        rows.append(user_power_cv(root, env_id, subset))
    for env_id, fit_id in extra:
        rows.append(user_power_cv(root, env_id, subset, fit_id=fit_id))
    return {
        "subset": subset,
        "metric": "user_power_cv",
        "definition": METRIC_DEFINITIONS["user_power_cv"],
        "rows": rows,
    }


def mse_pca_reference_nmse(
    root: str | Path,
    env_id: str,
    subset: str,
    r: int,
    *,
    fit_id: str,
    rms: float | None = None,
) -> float:
    """MSE-optimal rank-r PCA reconstruction, scored with per-user NMSE."""
    root = Path(root)
    if rms is None:
        rms = train_rms(root, fit_id)
    x = load_normalized(root, env_id, subset, rms=rms, fit_id=fit_id)
    model = load_pca(pca_artifact_path(root, r, fit_id=fit_id))
    return pca_nmse(x, reconstruct_pca(x, model))


class _NormalizedSet(torch.utils.data.Dataset):
    def __init__(self, base: CSIDataset, rms: float):
        self.base = base
        self.rms = rms

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, user = self.base[idx]
        return x / self.rms, user


def eval_checkpoint_nmse(
    ckpt_path: Path,
    root: Path,
    env_id: str,
    subset: str,
    fit_id: str,
    rms: float,
    device: str = "cpu",
) -> float:
    model, _ = load_checkpoint(ckpt_path, device)
    ds = _NormalizedSet(CSIDataset(root, env_id, subset, fit_id=fit_id), rms)
    loader = DataLoader(ds, batch_size=64, shuffle=False)
    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for batch in loader:
            x = batch[0].to(device)
            x_hat, _ = model(x)
            losses.append(float(nmse_loss(x_hat, x)))
    return float(np.mean(losses))


def discover_linear_nmse_checkpoints(root: Path, fit_id: str) -> dict[int, list[Path]]:
    """Map r -> linear-only NMSE checkpoints for fit_id (e.g. nmse_e4_raymobtime_linear_r128_seed42.pt)."""
    tag = "" if fit_id == DEFAULT_FIT_ID else f"_{fit_id}"
    pattern = re.compile(rf"^nmse{re.escape(tag)}_linear_r(\d+)_seed(\d+)$")
    by_r: dict[int, list[Path]] = {}
    for path in sorted((root / "results/checkpoints").glob(f"nmse{tag}_linear_r*_seed*.pt")):
        m = pattern.match(path.stem)
        if not m:
            continue
        r = int(m.group(1))
        by_r.setdefault(r, []).append(path)
    return by_r


def linear_nmse_baseline_by_r(
    root: Path,
    env_id: str,
    subset: str,
    fit_id: str,
    r_values: tuple[int, ...],
    *,
    device: str = "cpu",
) -> dict[int, dict[str, Any]]:
    """Mean test NMSE of linear-only (conv frozen) checkpoints per rank."""
    rms = train_rms(root, fit_id)
    ckpts = discover_linear_nmse_checkpoints(root, fit_id)
    out: dict[int, dict[str, Any]] = {}
    for r in r_values:
        paths = ckpts.get(r, [])
        if not paths:
            out[r] = {"n": 0, "mean": None, "std": None, "checkpoints": []}
            continue
        vals = [
            eval_checkpoint_nmse(p, root, env_id, subset, fit_id, rms, device=device)
            for p in paths
        ]
        out[r] = {
            "n": len(vals),
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "checkpoints": [str(p.name) for p in paths],
        }
    return out


def rho_summary(
    ae_mean: float,
    linear_mean: float | None,
    mse_pca_ref: float,
) -> dict[str, float | None]:
    return {
        "rho_nmse": ae_mean / linear_mean if linear_mean and linear_mean > 0 else None,
        "rho_mse_ref": ae_mean / mse_pca_ref if mse_pca_ref > 0 else None,
    }
