from __future__ import annotations

from pathlib import Path

import numpy as np

from ..fitted import DEFAULT_FIT_ID
from ..precoding import se_mismatched
from .nmse import reconstruct_antenna


def frozen_groups(num_users: int, group_size: int, seed: int) -> list[np.ndarray]:
    """Non-overlapping user groups within a test pool (deterministic)."""
    if num_users < group_size:
        return []
    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_users)
    return [perm[i : i + group_size] for i in range(0, len(perm) - group_size + 1, group_size)]


def _se_loss_pct(se_true: np.ndarray, se_rec: np.ndarray) -> float:
    loss = se_true - se_rec
    return float(100.0 * np.mean(loss) / (np.mean(se_true) + 1e-12))


def evaluate_se_grouped(
    root,
    env_id: str,
    subset: str,
    model,
    nsc: int,
    sigma2: float,
    group_size: int = 8,
    group_seed: int = 42,
    precoders=("zf", "mrt"),
    device: str = "cpu",
    *,
    fit_id: str = DEFAULT_FIT_ID,
) -> dict:
    """Grouped mismatched precoding: primary metric is SE-loss-% per group, averaged."""
    H_hat, H_true, idx = reconstruct_antenna(
        root, env_id, subset, model, nsc, device, fit_id=fit_id
    )
    groups = frozen_groups(len(idx), group_size, group_seed)
    if not groups and len(idx) >= 2:
        groups = [np.arange(len(idx))]
    if not groups:
        raise ValueError(f"test pool too small for group_size={group_size}")

    out = {
        "env_id": env_id,
        "subset": subset,
        "num_users": int(len(idx)),
        "num_groups": len(groups),
        "group_size": int(group_size),
        "group_seed": int(group_seed),
        "sigma2": float(sigma2),
        "users_scored": int(len(groups) * group_size),
    }
    for prec in precoders:
        loss_pcts = []
        true_ses = []
        rec_ses = []
        for g in groups:
            Hg = H_true[g]
            Hhat_g = H_hat[g]
            se_true = se_mismatched(Hg, Hg, sigma2, prec)
            se_rec = se_mismatched(Hg, Hhat_g, sigma2, prec)
            loss_pcts.append(_se_loss_pct(se_true, se_rec))
            true_ses.append(float(np.mean(se_true)))
            rec_ses.append(float(np.mean(se_rec)))
        out[prec] = {
            "se_loss_pct_mean": float(np.mean(loss_pcts)),
            "se_loss_pct_std": float(np.std(loss_pcts)),
            "true_se_mean": float(np.mean(true_ses)),
            "rec_se_mean": float(np.mean(rec_ses)),
            "sum_se_true_mean": float(np.mean(true_ses) * group_size),
            "sum_se_rec_mean": float(np.mean(rec_ses) * group_size),
        }
    return out


def evaluate_se(
    root,
    env_id: str,
    subset: str,
    model,
    nsc: int,
    sigma2: float,
    precoders=("zf", "mrt"),
    device: str = "cpu",
    group_size: int = 8,
    group_seed: int = 42,
    *,
    fit_id: str = DEFAULT_FIT_ID,
) -> dict:
    """Grouped SE eval; SE-loss-% is the primary headline metric."""
    grouped = evaluate_se_grouped(
        root,
        env_id,
        subset,
        model,
        nsc,
        sigma2,
        group_size=group_size,
        group_seed=group_seed,
        precoders=precoders,
        device=device,
        fit_id=fit_id,
    )
    out = {
        "env_id": grouped["env_id"],
        "subset": grouped["subset"],
        "num_users": grouped["num_users"],
        "sigma2": grouped["sigma2"],
        "num_groups": grouped["num_groups"],
        "group_size": grouped["group_size"],
    }
    for prec in precoders:
        g = grouped[prec]
        out[prec] = {
            "true_se_mean": g["true_se_mean"],
            "rec_se_mean": g["rec_se_mean"],
            "se_loss_mean": g["true_se_mean"] - g["rec_se_mean"],
            "se_loss_pct": g["se_loss_pct_mean"],
            "se_loss_pct_group_std": g["se_loss_pct_std"],
            "sum_se_true_mean": g["sum_se_true_mean"],
            "sum_se_rec_mean": g["sum_se_rec_mean"],
        }
    return out
