#!/usr/bin/env python
"""Go bundle: M, D_scratch, normalized PCA, Phase-3 frontier + uncentered k=0.

Primary metric: antenna NMSE on full E4 test (see docs/phase3_metric_lock.md).

Usage:
  MPLCONFIGDIR=.mplconfig PYTHONPATH=src python scripts/run_go_experiments.py
  MPLCONFIGDIR=.mplconfig PYTHONPATH=src python scripts/run_go_experiments.py --only m,uncentered,norm_pca
  MPLCONFIGDIR=.mplconfig PYTHONPATH=src python scripts/run_go_experiments.py --only d_scratch --seeds 42
  MPLCONFIGDIR=.mplconfig PYTHONPATH=src python scripts/run_go_experiments.py --only frontier --k 0 8 32
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from csixenv.baselines.pca import (  # noqa: E402
    fit_pca,
    load_pca,
    pca_artifact_path,
    reconstruct_pca,
    train_rms,
)
from csixenv.datasets import CSIDataset, EpisodeBlockedSubsetDataset  # noqa: E402
from csixenv.eval.bootstrap import test_episode_ids  # noqa: E402
from csixenv.eval.deployment import (  # noqa: E402
    evaluate,
    make_gphi_zero_codec,
    make_linear_codec,
    make_torch_codec,
    make_uncentered_pca_codec,
    weights_label,
)
from csixenv.eval.factorial import (  # noqa: E402
    discover_e1_checkpoints,
    verify_v2,
)
from csixenv.eval.runner import load_checkpoint  # noqa: E402
from csixenv.fitted import DEFAULT_FIT_ID, resolve_fitted_dir  # noqa: E402
from csixenv.models.autoencoder import CSIAutoencoder  # noqa: E402
from csixenv.models.losses import nmse_loss  # noqa: E402
from csixenv.splits import (  # noqa: E402
    assert_subset_disjoint_from_test,
    draw_episode_blocked_subset,
    max_episode_blocked_k,
)
from csixenv.transforms import forward  # noqa: E402

E1 = DEFAULT_FIT_ID
E4 = "e4_raymobtime"
SUBSET_SEEDS = (100, 101, 102, 103, 104)
# Interior k-points use 5 subset seeds. Max k (= eligible after 2-episode holdout)
# is appended at runtime and reported as one point (no subset variance).
K_GRID_INTERIOR = (0, 8, 32, 128, 256)
N_HOLDOUT_EPISODES = 2
HOLDOUT_SEED = 0
# Locked in docs/phase3_metric_lock.md — do not change after frontier starts.
INCLUSION_LOG10_H2 = -13.0


def _log10_h2(root: Path, user_ids: list[int]) -> np.ndarray:
    H = np.load(root / "data/raw" / E4 / "H.npy", mmap_mode="r")
    h2 = np.sum(np.abs(np.asarray(H[user_ids])) ** 2, axis=(1, 2))
    return np.log10(np.maximum(h2, 1e-30))


def included_train_pool(root: Path) -> list[int]:
    """Phase-3 adaptation pool: train users passing the locked inclusion cut."""
    import csixenv.manifest as man

    train = list(man.load(root, E4)["splits"]["train"])
    log_h2 = _log10_h2(root, train)
    return [u for u, lh in zip(train, log_h2) if lh >= INCLUSION_LOG10_H2]


def episode_ids_e4(root: Path) -> np.ndarray:
    pos = np.load(root / "data/raw" / E4 / "positions.npy", mmap_mode="r")
    return np.asarray(pos[:, 0], dtype=np.int64)


def phase3_holdout_episodes(root: Path, train_pool: list[int]) -> set[int]:
    """Fixed adaptation-validation episodes (same for all subset seeds)."""
    ep = episode_ids_e4(root)
    pool_eps = sorted({int(ep[u]) for u in train_pool})
    n_hold = min(N_HOLDOUT_EPISODES, len(pool_eps))
    rng = np.random.default_rng(HOLDOUT_SEED)
    return set(int(e) for e in rng.choice(pool_eps, size=n_hold, replace=False))


def phase3_k_grid(root: Path, train_pool: list[int]) -> tuple[list[int], int]:
    """Interior grid + max eligible k after episode holdout."""
    ep = episode_ids_e4(root)
    k_max = max_episode_blocked_k(
        train_pool, ep, n_holdout_episodes=N_HOLDOUT_EPISODES, holdout_seed=HOLDOUT_SEED
    )
    grid = [k for k in K_GRID_INTERIOR if k <= k_max]
    if k_max > 0 and k_max not in grid:
        grid.append(k_max)
    return grid, k_max


def load_H_test(root: Path):
    idx = verify_v2(root)
    H_full = np.asarray(
        np.load(root / "data/raw" / E4 / "H.npy", mmap_mode="r")[idx],
        dtype=np.complex128,
    )
    h2 = np.sum(np.abs(H_full) ** 2, axis=(1, 2))
    log_h2 = np.log10(np.maximum(h2, 1e-30))
    mask = log_h2 >= INCLUSION_LOG10_H2
    included_local = np.where(mask)[0]
    included_user_ids = [idx[i] for i in included_local]
    H = H_full[mask]
    return H, idx, included_user_ids, mask


def score(root, H, S, s_fit, codec, cell, ns_w, seed, k_dct, panel) -> dict:
    ev = evaluate(
        H, S, s_fit, codec,
        cell=cell, env=E4, ns_prep=E1,
        ns_weights=ns_w, seed=seed, k_dct=k_dct, panel=panel,
    )
    rho, et, ea = ev["rho"], ev["eps_tr"], ev["eps_ant"]
    return {
        "antenna_nmse": float(np.mean(ea)),
        "transform_nmse": float(np.mean(et)),
        "weighted_transform_nmse": float(np.sum(rho * et) / np.sum(rho)),
        "mean_rho": float(np.mean(rho)),
        "n_users": int(len(ea)),
    }


def sync_bits_approx(refit_s: bool, refit_S: bool, n_param_changed: int = 0) -> int:
    bits = 32 * int(n_param_changed)
    bits += 32 * int(refit_s)
    bits += 61 * int(refit_S)  # log2 C(64,32) ≈ 61
    return bits


# ---------------------------------------------------------------------------
# Closed-form / cheap arms
# ---------------------------------------------------------------------------


def run_uncentered_k0(root, H, k_dct, panel) -> dict:
    print("\n=== Uncentered E1 codec (k=0 zero-cost fix) ===", flush=True)
    S = np.load(resolve_fitted_dir(root, E1) / "beam_indices.npy")
    s_e1 = float(train_rms(root, E1))
    x_tr = CSIDataset(root, E1, "train", fit_id=E1).numpy()[0] / s_e1
    codec, _ = make_uncentered_pca_codec(x_tr, r=128)
    # Also bias-zero centered PCA (= drop (I-P)μ)
    pca = load_pca(pca_artifact_path(root, 128, fit_id=E1))
    V = pca["components"]  # (r, D)

    def bias_zero_codec(x):
        shape = x.shape
        flat = np.asarray(x, dtype=np.float64).reshape(len(x), -1)
        rec = (flat @ V.T) @ V  # no +μ; pure P x
        return rec.reshape(shape).astype(np.float32)

    rows = {}
    for name, c in (("uncentered_pca", codec), ("centered_bias_zero", bias_zero_codec)):
        # evaluate at s_e1 (deployment scale) — uncentered is scale-homogeneous
        sc = score(
            root, H, S, s_e1, c, name, "pca_uncentered_E1|P_E1", -1, k_dct, panel
        )
        rows[name] = {
            "k": 0,
            "arm": name,
            "antenna_nmse": sc["antenna_nmse"],
            "transform_nmse": sc["transform_nmse"],
            "weighted_transform_nmse": sc["weighted_transform_nmse"],
            "sync_bits": 0,
        }
        print(
            f"  {name}: ant={sc['antenna_nmse']:.4f} tr={sc['transform_nmse']:.4f} "
            f"w_tr={sc['weighted_transform_nmse']:.4f}",
            flush=True,
        )
    return rows


def run_normalized_pca(root, H, k_dct, panel) -> dict:
    """Row-normalized (correlation) PCA on E1 train; zero-shot on E4."""
    print("\n=== Normalized PCA (row L2-norm then SVD) ===", flush=True)
    S = np.load(resolve_fitted_dir(root, E1) / "beam_indices.npy")
    s_e1 = float(train_rms(root, E1))
    X = CSIDataset(root, E1, "train", fit_id=E1).numpy()[0] / s_e1
    Xf = X.reshape(len(X), -1).astype(np.float64)
    norms = np.linalg.norm(Xf, axis=1, keepdims=True)
    Xn = Xf / np.maximum(norms, 1e-30)
    _, _, Vt = np.linalg.svd(Xn, full_matrices=False)
    V = Vt[:128].T  # (D, r)

    def codec(x):
        shape = x.shape
        flat = np.asarray(x, dtype=np.float64).reshape(len(x), -1)
        n = np.linalg.norm(flat, axis=1, keepdims=True)
        xn = flat / np.maximum(n, 1e-30)
        rec = (xn @ V @ V.T) * n
        return rec.reshape(shape).astype(np.float32)

    sc = score(root, H, S, s_e1, codec, "norm_pca", "norm_pca_E1|P_E1", -1, k_dct, panel)
    print(
        f"  norm_pca: ant={sc['antenna_nmse']:.4f} tr={sc['transform_nmse']:.4f}",
        flush=True,
    )
    return {
        "k": 0,
        "arm": "normalized_pca",
        "antenna_nmse": sc["antenna_nmse"],
        "transform_nmse": sc["transform_nmse"],
        "weighted_transform_nmse": sc["weighted_transform_nmse"],
        "sync_bits": 0,
    }


def run_mean_only_M(root, H, k_dct, panel, k_list, subset_seeds) -> list[dict]:
    """Arm M: keep E1 centered-PCA subspace P; refit μ from k E4 users."""
    print("\n=== Arm M: mean-only (refit μ, keep P_E1) ===", flush=True)
    S = np.load(resolve_fitted_dir(root, E1) / "beam_indices.npy")
    s_e1 = float(train_rms(root, E1))
    pca = load_pca(pca_artifact_path(root, 128, fit_id=E1))
    V = pca["components"]  # (r, D)
    episode_ids = episode_ids_e4(root)
    m = __import__("csixenv.manifest", fromlist=["load"]).load(root, E4)
    train_pool = included_train_pool(root)
    test_ids = list(m["splits"]["test"])
    holdout = phase3_holdout_episodes(root, train_pool)
    k_max = max_episode_blocked_k(
        train_pool, episode_ids, n_holdout_episodes=N_HOLDOUT_EPISODES, holdout_seed=HOLDOUT_SEED
    )

    rows = []
    for k in k_list:
        if k == 0:
            # μ = E1 μ (Cell A init)
            mu = pca["mu"]

            def codec(x, mu=mu):
                shape = x.shape
                flat = np.asarray(x, dtype=np.float64).reshape(len(x), -1)
                rec = (flat - mu) @ V.T @ V + mu
                return rec.reshape(shape).astype(np.float32)

            sc = score(root, H, S, s_e1, codec, "M", "M_muE1|P_E1", -1, k_dct, panel)
            rows.append(
                {
                    "k": 0,
                    "subset_seed": None,
                    "arm": "M",
                    "antenna_nmse": sc["antenna_nmse"],
                    "transform_nmse": sc["transform_nmse"],
                    "weighted_transform_nmse": sc["weighted_transform_nmse"],
                    "sync_bits": sync_bits_approx(False, False, 0),
                }
            )
            print(f"  M k=0: ant={sc['antenna_nmse']:.4f} tr={sc['transform_nmse']:.4f}", flush=True)
            continue
        if k > k_max:
            raise ValueError(f"k={k} > max eligible {k_max} after {N_HOLDOUT_EPISODES}-ep holdout")
        # At max k every subset seed draws the same eligible pool — one seed only.
        seeds_for_k = (subset_seeds[0],) if k == k_max else subset_seeds
        for ss in seeds_for_k:
            users = draw_episode_blocked_subset(
                train_pool, episode_ids, k, ss, holdout_episodes=holdout
            )
            assert len(users) == k
            assert_subset_disjoint_from_test(
                users, test_ids, episode_ids, also_train=m["splits"]["train"], label="M"
            )
            x_phys, _ = forward(
                np.asarray(
                    np.load(root / "data/raw" / E4 / "H.npy", mmap_mode="r")[users]
                ),
                S,
                k_dct=k_dct,
                panel=panel,
            )
            x = (x_phys / s_e1).reshape(len(users), -1).astype(np.float64)
            mu_k = x.mean(axis=0)

            def codec(x, mu=mu_k):
                shape = x.shape
                flat = np.asarray(x, dtype=np.float64).reshape(len(x), -1)
                rec = (flat - mu) @ V.T @ V + mu
                return rec.reshape(shape).astype(np.float32)

            sc = score(root, H, S, s_e1, codec, "M", "M_muE4k|P_E1", ss, k_dct, panel)
            rows.append(
                {
                    "k": k,
                    "subset_seed": ss,
                    "arm": "M",
                    "antenna_nmse": sc["antenna_nmse"],
                    "transform_nmse": sc["transform_nmse"],
                    "weighted_transform_nmse": sc["weighted_transform_nmse"],
                    "sync_bits": sync_bits_approx(False, False, int(mu_k.size)),  # send μ
                }
            )
        ants = [r["antenna_nmse"] for r in rows if r["k"] == k]
        print(f"  M k={k}: ant={np.mean(ants):.4f}±{np.std(ants):.4f}", flush=True)
    return rows


# ---------------------------------------------------------------------------
# D_scratch
# ---------------------------------------------------------------------------


def train_d_scratch(root, cfg, seed, device, max_epochs=None) -> Path:
    """Train θ_{E4|P_E1} from pca_E4|P_E1 init (0.602)."""
    print(f"\n=== D_scratch seed={seed} ===", flush=True)
    r = 128
    rms = train_rms(root, E1)
    x_tr = CSIDataset(root, E4, "train", fit_id=E1).numpy()[0] / rms
    x_va = CSIDataset(root, E4, "val", fit_id=E1).numpy()[0] / rms
    pca = fit_pca(x_tr.reshape(len(x_tr), -1).astype(np.float64), r)
    model = CSIAutoencoder(latent_dim=r, in_shape=(2, 32, 64)).to(device)
    model.init_from_pca(pca["mu"], pca["components"])
    t0 = float(
        nmse_loss(
            model(torch.from_numpy(x_va[:64].astype(np.float32)).to(device))[0],
            torch.from_numpy(x_va[:64].astype(np.float32)).to(device),
        ).item()
    )
    print(f"  t0 val~ {t0:.4f} (expect ~0.60)", flush=True)

    dl = DataLoader(
        TensorDataset(torch.from_numpy(x_tr.astype(np.float32))),
        batch_size=int(cfg["train"]["batch_size"]),
        shuffle=True,
    )
    opt = torch.optim.Adam(
        [
            {"params": model.linear_parameters, "weight_decay": 0.0},
            {"params": model.conv_parameters, "weight_decay": float(cfg["train"]["weight_decay"])},
        ],
        lr=float(cfg["train"]["lr"]),
    )
    best = float("inf")
    best_state = None
    bad = 0
    patience = int(cfg["train"]["early_stop_patience"])
    epochs = int(max_epochs or cfg["train"]["max_epochs"])
    history = []
    for ep in range(1, epochs + 1):
        model.train()
        for (xb,) in dl:
            xb = xb.to(device)
            opt.zero_grad(set_to_none=True)
            xh, _ = model(xb)
            loss = nmse_loss(xh, xb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            chunks = []
            for i in range(0, len(x_va), 64):
                xb = torch.from_numpy(x_va[i : i + 64].astype(np.float32)).to(device)
                xh, _ = model(xb)
                chunks.append(nmse_loss(xh, xb, reduction="none").cpu().numpy())
            val = float(np.mean(np.concatenate(chunks)))
        history.append({"epoch": ep, "val": val})
        if val < best:
            best = val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
        if ep % 20 == 0 or ep == 1:
            print(f"  ep {ep}: val={val:.4f} best={best:.4f}", flush=True)
    model.load_state_dict(best_state)
    out = root / "results/checkpoints" / f"nmse_d_scratch_r{r}_seed{seed}.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "seed": seed,
            "latent_dim": r,
            "fit_id": E1,
            "train_env": E4,
            "prep_env": E1,
            "weights": weights_label(E4, E1),
            "init": "pca_E4|P_E1",
            "train_rms": rms,
            "best_val_metric": best,
            "t0_val_nmse": t0,
            "history": history,
            "cell": "D_scratch",
        },
        out,
    )
    print(f"  wrote {out.relative_to(root)} best_val={best:.4f}", flush=True)
    return out


def eval_d_scratch(root, H, k_dct, panel, seeds) -> list[dict]:
    S = np.load(resolve_fitted_dir(root, E1) / "beam_indices.npy")
    s_e1 = float(train_rms(root, E1))
    rows = []
    for seed in seeds:
        path = root / "results/checkpoints" / f"nmse_d_scratch_r128_seed{seed}.pt"
        if not path.exists():
            print(f"  missing {path.name}", flush=True)
            continue
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = CSIAutoencoder(latent_dim=128, in_shape=(2, 32, 64))
        model.load_state_dict(ckpt["model"])
        model.eval()
        sc = score(
            root, H, S, s_e1, make_torch_codec(model, "cpu"),
            "D_scratch", weights_label(E4, E1), seed, k_dct, panel,
        )
        rows.append(
            {
                "seed": seed,
                "arm": "D_scratch",
                "antenna_nmse": sc["antenna_nmse"],
                "transform_nmse": sc["transform_nmse"],
                "weighted_transform_nmse": sc["weighted_transform_nmse"],
                "best_val": ckpt.get("best_val_metric"),
                "t0_val": ckpt.get("t0_val_nmse"),
            }
        )
        print(
            f"  D_scratch seed{seed}: ant={sc['antenna_nmse']:.4f} "
            f"tr={sc['transform_nmse']:.4f}",
            flush=True,
        )
    return rows


# ---------------------------------------------------------------------------
# Phase 3 frontier arms
# ---------------------------------------------------------------------------


def fine_tune(model, x_train, x_val, device, max_epochs, freeze_decoder=False, freeze_encoder=False):
    if freeze_decoder:
        for p in model.decoder.parameters():
            p.requires_grad = False
    if freeze_encoder:
        for p in list(model.encoder_fc.parameters()) + list(model.encoder_conv.parameters()):
            p.requires_grad = False
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return 0
    opt = torch.optim.Adam(params, lr=1e-3)
    dl = DataLoader(
        TensorDataset(torch.from_numpy(x_train.astype(np.float32))),
        batch_size=min(64, len(x_train)),
        shuffle=True,
    )
    best, best_state, bad = float("inf"), None, 0
    ran = 0
    for ep in range(max_epochs):
        model.train()
        for (xb,) in dl:
            xb = xb.to(device)
            opt.zero_grad(set_to_none=True)
            xh, _ = model(xb)
            nmse_loss(xh, xb).backward()
            opt.step()
        ran = ep + 1
        if x_val is None or len(x_val) == 0:
            continue
        model.eval()
        with torch.no_grad():
            xb = torch.from_numpy(x_val.astype(np.float32)).to(device)
            val = float(nmse_loss(model(xb)[0], xb).item())
        if val < best:
            best, best_state, bad = val, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= 10:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return ran


def run_frontier(root, H, k_dct, panel, device, k_list, subset_seeds, arms) -> list[dict]:
    print("\n=== Phase 3 frontier ===", flush=True)
    S = np.load(resolve_fitted_dir(root, E1) / "beam_indices.npy")
    s_e1 = float(train_rms(root, E1))
    # base E1 checkpoint (seed 42)
    base_ckpt = discover_e1_checkpoints(root, 128)[0]
    episode_ids = episode_ids_e4(root)
    import csixenv.manifest as man

    m = man.load(root, E4)
    train_pool = included_train_pool(root)
    test_ids = list(m["splits"]["test"])
    holdout = phase3_holdout_episodes(root, train_pool)
    k_max = max_episode_blocked_k(
        train_pool, episode_ids, n_holdout_episodes=N_HOLDOUT_EPISODES, holdout_seed=HOLDOUT_SEED
    )
    print(
        f"  adaptation pool (included train): {len(train_pool)} / "
        f"{len(m['splits']['train'])}; holdout episodes {sorted(holdout)}; "
        f"k_max={k_max}",
        flush=True,
    )
    rows = []

    # Cell A reference at k=0
    if 0 in k_list:
        model, meta = load_checkpoint(base_ckpt, device)
        sc = score(
            root, H, S, s_e1, make_torch_codec(model, device),
            "A", weights_label(E1, E1), int(meta.get("seed", 42)), k_dct, panel,
        )
        rows.append(
            {
                "k": 0,
                "subset_seed": None,
                "arm": "A_zeroshot",
                "antenna_nmse": sc["antenna_nmse"],
                "transform_nmse": sc["transform_nmse"],
                "weighted_transform_nmse": sc["weighted_transform_nmse"],
                "sync_bits": 0,
            }
        )

    for k in k_list:
        if k == 0:
            continue
        if k > k_max:
            raise ValueError(f"k={k} > max eligible {k_max} after {N_HOLDOUT_EPISODES}-ep holdout")
        seeds_for_k = (subset_seeds[0],) if k == k_max else subset_seeds
        for ss in seeds_for_k:
            users = draw_episode_blocked_subset(
                train_pool, episode_ids, k, ss, holdout_episodes=holdout
            )
            assert len(users) == k
            assert_subset_disjoint_from_test(
                users, test_ids, episode_ids, also_train=m["splits"]["train"], label="frontier"
            )
            # Adaptation-val is the held-out episodes (users not in `users`).
            # Fine-tune on all drawn users; no in-subset random user hold-out.
            tr_u, val_u = users, []

            def load_x(uids):
                if not uids:
                    return np.zeros((0, 2, 32, 64), dtype=np.float32)
                Hp = np.asarray(
                    np.load(root / "data/raw" / E4 / "H.npy", mmap_mode="r")[uids]
                )
                x, _ = forward(Hp, S, k_dct=k_dct, panel=panel)
                return (x / s_e1).astype(np.float32)

            x_tr_e1scale = load_x(tr_u)
            x_va_e1scale = load_x(val_u)

            # S0: refit s_fit only
            if "S0" in arms:
                x_phys, _ = forward(
                    np.asarray(np.load(root / "data/raw" / E4 / "H.npy", mmap_mode="r")[users]),
                    S, k_dct=k_dct, panel=panel,
                )
                s_s0 = float(np.sqrt(np.mean(x_phys.astype(np.float64) ** 2)))
                model, _ = load_checkpoint(base_ckpt, device)
                sc = score(
                    root, H, S, s_s0, make_torch_codec(model, device),
                    "S0", weights_label(E1, E1), ss, k_dct, panel,
                )
                rows.append(
                    {
                        "k": k, "subset_seed": ss, "arm": "S0",
                        "antenna_nmse": sc["antenna_nmse"],
                        "transform_nmse": sc["transform_nmse"],
                        "weighted_transform_nmse": sc["weighted_transform_nmse"],
                        "sync_bits": sync_bits_approx(True, False, 0),
                        "s_fit": s_s0,
                    }
                )

            # W: full fine-tune frozen prep
            if "W" in arms:
                model, _ = load_checkpoint(base_ckpt, device)
                # Cap epochs on CPU: large-k runs hit early-stop well before 100.
                if k < 32:
                    epochs = 40
                elif k < 128:
                    epochs = 60
                elif k < 512:
                    epochs = 80
                else:
                    epochs = 60
                fine_tune(model, x_tr_e1scale, x_va_e1scale, device, epochs)
                sc = score(
                    root, H, S, s_e1, make_torch_codec(model, device),
                    "W", weights_label(E4, E1), ss, k_dct, panel,
                )
                rows.append(
                    {
                        "k": k, "subset_seed": ss, "arm": "W",
                        "antenna_nmse": sc["antenna_nmse"],
                        "transform_nmse": sc["transform_nmse"],
                        "weighted_transform_nmse": sc["weighted_transform_nmse"],
                        "sync_bits": sync_bits_approx(False, False, sum(p.numel() for p in model.parameters())),
                    }
                )

            # U: encoder-only
            if "U" in arms:
                model, _ = load_checkpoint(base_ckpt, device)
                fine_tune(model, x_tr_e1scale, x_va_e1scale, device, 50, freeze_decoder=True)
                sc = score(
                    root, H, S, s_e1, make_torch_codec(model, device),
                    "U", weights_label(E4, E1), ss, k_dct, panel,
                )
                rows.append(
                    {
                        "k": k, "subset_seed": ss, "arm": "U",
                        "antenna_nmse": sc["antenna_nmse"],
                        "transform_nmse": sc["transform_nmse"],
                        "weighted_transform_nmse": sc["weighted_transform_nmse"],
                        "sync_bits": 0,  # UE-side; 0 to gNB
                    }
                )

            # G: decoder-only
            if "G" in arms:
                model, _ = load_checkpoint(base_ckpt, device)
                fine_tune(model, x_tr_e1scale, x_va_e1scale, device, 50, freeze_encoder=True)
                sc = score(
                    root, H, S, s_e1, make_torch_codec(model, device),
                    "G", weights_label(E4, E1), ss, k_dct, panel,
                )
                n_wd = sum(p.numel() for p in model.decoder.parameters())
                rows.append(
                    {
                        "k": k, "subset_seed": ss, "arm": "G",
                        "antenna_nmse": sc["antenna_nmse"],
                        "transform_nmse": sc["transform_nmse"],
                        "weighted_transform_nmse": sc["weighted_transform_nmse"],
                        "sync_bits": sync_bits_approx(False, False, n_wd),
                    }
                )

            print(
                f"  k={k} seed={ss}: "
                + " ".join(
                    f"{r['arm']}={r['antenna_nmse']:.4f}"
                    for r in rows
                    if r.get("k") == k and r.get("subset_seed") == ss
                ),
                flush=True,
            )
    return rows


def aggregate(rows: list[dict]) -> dict:
    from collections import defaultdict

    g = defaultdict(list)
    for r in rows:
        g[(r["arm"], r["k"])].append(r)
    out = {}
    for (arm, k), rs in sorted(g.items()):
        out[f"{arm}|k={k}"] = {
            "arm": arm,
            "k": k,
            "n": len(rs),
            "antenna_nmse_mean": float(np.mean([r["antenna_nmse"] for r in rs])),
            "antenna_nmse_std": float(np.std([r["antenna_nmse"] for r in rs])),
            "transform_nmse_mean": float(np.mean([r["transform_nmse"] for r in rs])),
            "weighted_transform_nmse_mean": float(
                np.mean([r["weighted_transform_nmse"] for r in rs])
            ),
            "sync_bits_mean": float(np.mean([r.get("sync_bits", 0) for r in rs])),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--device", default="cpu")
    ap.add_argument(
        "--only",
        default="uncentered,norm_pca,m,d_scratch,frontier",
        help="comma list: uncentered,norm_pca,m,d_scratch,frontier",
    )
    ap.add_argument("--seeds", nargs="*", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument(
        "--k",
        nargs="*",
        type=int,
        default=None,
        help="k grid; default = interior {0,8,32,128,256} + max eligible after 2-ep holdout",
    )
    ap.add_argument("--subset-seeds", nargs="*", type=int, default=list(SUBSET_SEEDS))
    ap.add_argument(
        "--frontier-arms",
        default="S0,U,G,W",
        help="S0,U,G,W (S1/R deferred: need beam refit namespaces)",
    )
    ap.add_argument("--d-scratch-epochs", type=int, default=None)
    args = ap.parse_args()
    root = Path(args.root).resolve()
    cfg = yaml.safe_load((root / "configs/default.yaml").read_text())
    k_dct = int(cfg["transform"]["k_dct"])
    panel = tuple(cfg["system"]["panel"])
    only = {x.strip() for x in args.only.split(",") if x.strip()}
    H, test_idx, included_ids, mask = load_H_test(root)
    train_pool = included_train_pool(root)
    k_grid, k_max = phase3_k_grid(root, train_pool)
    if args.k is None:
        args.k = k_grid
    print(
        f"Population: {int(mask.sum())}/{len(test_idx)} included "
        f"(log10‖H‖²≥{INCLUSION_LOG10_H2}); included train={len(train_pool)}; "
        f"k_grid={args.k} (k_max after {N_HOLDOUT_EPISODES}-ep holdout={k_max})",
        flush=True,
    )

    report = {
        "eval_type": "go_experiments",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "metric_lock": "docs/phase3_metric_lock.md",
        "primary_metric": "antenna_nmse",
        "population": {
            "env": E4,
            "subset": "test",
            "n_full": len(test_idx),
            "n_included": int(mask.sum()),
            "inclusion_log10_H2": INCLUSION_LOG10_H2,
            "included_user_ids": included_ids,
            "included_train_n": len(train_pool),
            "k_max_after_holdout": k_max,
            "n_holdout_episodes": N_HOLDOUT_EPISODES,
        },
        "results": {},
    }

    if "uncentered" in only:
        report["results"]["uncentered_k0"] = run_uncentered_k0(root, H, k_dct, panel)
    if "norm_pca" in only:
        report["results"]["normalized_pca"] = run_normalized_pca(root, H, k_dct, panel)
    if "m" in only:
        report["results"]["M"] = run_mean_only_M(
            root, H, k_dct, panel, args.k, args.subset_seeds
        )
        report["results"]["M_aggregate"] = aggregate(report["results"]["M"])
    if "d_scratch" in only:
        for seed in args.seeds:
            path = root / "results/checkpoints" / f"nmse_d_scratch_r128_seed{seed}.pt"
            if not path.exists():
                train_d_scratch(root, cfg, seed, args.device, args.d_scratch_epochs)
        report["results"]["D_scratch"] = eval_d_scratch(
            root, H, k_dct, panel, args.seeds
        )
    if "frontier" in only:
        arms = {a.strip() for a in args.frontier_arms.split(",") if a.strip()}
        fr = run_frontier(
            root, H, k_dct, panel, args.device, args.k, args.subset_seeds, arms
        )
        # merge uncentered into frontier table at k=0 if present
        if "uncentered_k0" in report["results"]:
            for name, row in report["results"]["uncentered_k0"].items():
                fr.append({**row, "subset_seed": None})
        if "M" in report["results"]:
            fr.extend(report["results"]["M"])
        report["results"]["frontier"] = fr
        report["results"]["frontier_aggregate"] = aggregate(fr)

    out = root / "results/logs/go_experiments_latest.json"
    # Merge with prior partial runs so --only does not wipe siblings.
    if out.exists():
        try:
            prev = json.loads(out.read_text())
            merged = dict(prev.get("results") or {})
            # Prefer new values for keys we just computed; keep all prior keys.
            for k, v in report["results"].items():
                if k in ("frontier",) and "frontier_salvaged" in merged and not v:
                    continue
                merged[k] = v
            # Append new frontier rows onto salvaged if both exist
            if "frontier" in report["results"] and "frontier_salvaged" in merged:
                seen = {
                    (r.get("arm"), r.get("k"), r.get("subset_seed"))
                    for r in merged.get("frontier_salvaged") or []
                }
                for r in report["results"]["frontier"]:
                    key = (r.get("arm"), r.get("k"), r.get("subset_seed"))
                    if key not in seen:
                        merged.setdefault("frontier_salvaged", []).append(r)
                # refresh aggregate over combined
                merged["frontier_aggregate"] = aggregate(
                    list(merged.get("frontier_salvaged") or [])
                    + list(report["results"].get("frontier") or [])
                )
            report["results"] = merged
            if prev.get("population") and not report.get("population"):
                report["population"] = prev["population"]
        except Exception:
            pass

    def scrub(o):
        if isinstance(o, dict):
            return {k: scrub(v) for k, v in o.items() if k not in ("eps_ant", "eps_tr", "rho")}
        if isinstance(o, list):
            return [scrub(x) for x in o]
        if isinstance(o, np.ndarray):
            return o.tolist()
        return o

    text = json.dumps(scrub(report), indent=2) + "\n"
    out.write_text(text)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (root / "results/logs" / f"go_experiments_{stamp}.json").write_text(text)
    print(f"\nwrote {out.relative_to(root)}", flush=True)
    if "frontier_aggregate" in report["results"]:
        print("\nFrontier aggregate (primary = antenna NMSE):", flush=True)
        for key, row in report["results"]["frontier_aggregate"].items():
            print(
                f"  {key}: ant={row['antenna_nmse_mean']:.4f}±{row['antenna_nmse_std']:.4f}  "
                f"tr={row['transform_nmse_mean']:.4f}  bits~{row['sync_bits_mean']:.0f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
