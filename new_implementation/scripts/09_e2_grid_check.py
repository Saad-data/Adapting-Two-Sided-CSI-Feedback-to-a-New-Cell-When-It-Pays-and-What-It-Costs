#!/usr/bin/env python
"""Confirm E2 is not grid-limited: push k toward 350; paired CI for swap − A."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "new_implementation"))

from adapt.constants import E1, Q_GRID, RANK, SUBSET_SEEDS  # noqa: E402
from adapt.pools import (  # noqa: E402
    eligible_collect_pool,
    included_ids,
    load_H_included_test,
    load_cfg,
    load_x_e1,
    pool_summary,
    repo_root,
)
from adapt.stats import paired_episode_delta_ci, summarize_with_ci  # noqa: E402
from adapt.subspace_swap import (  # noqa: E402
    fixed_rank_swap,
    make_projector_codec,
    orthonormal_basis_from_svd,
    projector_nmse,
)
from csixenv.baselines.pca import train_rms  # noqa: E402
from csixenv.datasets import CSIDataset  # noqa: E402
from csixenv.eval.deployment import evaluate  # noqa: E402
from csixenv.fitted import resolve_fitted_dir  # noqa: E402

ENV = "e2_uma"


def choose_q(V0, X_fit, X_val) -> int:
    q_max = min(len(X_fit), RANK)
    best_q, best_val = 0, float("inf")
    for q in [0] + [q for q in Q_GRID if 0 < q <= q_max]:
        out = fixed_rank_swap(V0, X_fit, q)
        v = float(np.mean(projector_nmse(out["V"], X_val))) if len(X_val) else 0.0
        if v < best_val - 1e-12:
            best_val, best_q = v, q
    return int(best_q)


def q_val_cv(V0, X_all, n_folds: int = 5, seed: int = 0) -> int:
    """Choose q by mean val NMSE over folds (needed when k = |train|)."""
    n = len(X_all)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    folds = np.array_split(idx, n_folds)
    scores = {q: [] for q in Q_GRID if q <= min(n, RANK)}
    scores[0] = []
    for fi, va_idx in enumerate(folds):
        tr_idx = np.concatenate([folds[j] for j in range(n_folds) if j != fi])
        X_tr, X_va = X_all[tr_idx], X_all[va_idx]
        for q in list(scores):
            if q > len(X_tr):
                continue
            out = fixed_rank_swap(V0, X_tr, q)
            scores[q].append(float(np.mean(projector_nmse(out["V"], X_va))))
    means = {q: float(np.mean(v)) for q, v in scores.items() if v}
    return int(min(means, key=means.get))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset-seeds", nargs="*", type=int, default=list(SUBSET_SEEDS))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    root = repo_root()
    cfg = load_cfg(root)
    k_dct = int(cfg["transform"]["k_dct"])
    panel = tuple(cfg["system"]["panel"])
    S = np.load(resolve_fitted_dir(root, E1) / "beam_indices.npy")
    s_fit = float(train_rms(root, E1))
    rms = train_rms(root, E1)
    x_e1, _, _ = CSIDataset(root, E1, "train", fit_id=E1).numpy()
    V0 = orthonormal_basis_from_svd((x_e1 / rms).astype(np.float64), RANK)

    std_pool = pool_summary(root, ENV)
    collect_std, _, val_std = eligible_collect_pool(root, ENV)
    train_all = included_ids(root, "train", ENV)
    print(
        f"E2 standard: included_train={std_pool['included_train']} "
        f"collect={std_pool['collect_pool']} (20% val) → k_max={std_pool['k_max']}",
        flush=True,
    )
    print(
        f"E2 extended: use all included_train={len(train_all)} with "
        f"fixed val=50 (k≤300) or 5-fold CV at k=350",
        flush=True,
    )

    H_test, _, test_ids = load_H_included_test(root, ENV)
    # E2 has no real episodes — synthesize singleton episode ids for bootstrap over users.
    test_ep = np.arange(len(H_test), dtype=np.int64)

    def eval_V(V):
        codec = make_projector_codec(V)
        ev = evaluate(
            H_test, S, s_fit, codec,
            cell="completion", env=ENV, ns_prep=E1, ns_weights="V",
            seed=-1, k_dct=k_dct, panel=panel,
        )
        return ev

    a_ev = eval_V(V0)
    a_ant = summarize_with_ci(a_ev["eps_ant"], test_ep, seed=0)
    print(f"A ant={a_ant['mean']:.4f}", flush=True)

    seeds = [100] if args.quick else list(args.subset_seeds)
    # Extended pool: hold out 50 for val, collect = 300; plus k=350 via CV.
    rng = np.random.default_rng(0)
    perm = rng.permutation(train_all)
    val_ext = sorted(int(u) for u in perm[:50])
    collect_ext = sorted(int(u) for u in perm[50:])
    X_val_ext = load_x_e1(root, val_ext, env=ENV)
    X_train_all = load_x_e1(root, train_all, env=ENV)

    k_grid = [8, 32, 64, 128, 200, 256, 280, 300, 350]
    if args.quick:
        k_grid = [128, 280, 350]

    rows = []
    for k in k_grid:
        for ss in seeds:
            if k <= len(collect_ext):
                rng_k = np.random.default_rng(ss)
                users = sorted(int(u) for u in rng_k.choice(collect_ext, size=k, replace=False))
                X = load_x_e1(root, users, env=ENV)
                qv = choose_q(V0, X, X_val_ext)
                out = fixed_rank_swap(V0, X, qv)
                protocol = "fixed_val50"
            elif k == len(train_all):
                qv = q_val_cv(V0, X_train_all, n_folds=5, seed=ss)
                out = fixed_rank_swap(V0, X_train_all, qv)
                protocol = "cv5_k350"
            else:
                print(f"  skip k={k} (no protocol)", flush=True)
                continue

            ev = eval_V(out["V"])
            delta = paired_episode_delta_ci(ev["eps_ant"], a_ev["eps_ant"], test_ep, seed=ss)
            ant = summarize_with_ci(ev["eps_ant"], test_ep, seed=ss)
            rec = {
                "k": k,
                "subset_seed": ss,
                "protocol": protocol,
                "q_val": qv,
                "antenna_nmse": ant["mean"],
                "delta_swap_minus_A": delta,
            }
            rows.append(rec)
            print(
                f"  k={k} seed={ss} [{protocol}]: q_val={qv} ant={ant['mean']:.4f} "
                f"Δ(A)={delta['mean']:+.4f} [{delta['lo']:+.4f},{delta['hi']:+.4f}]",
                flush=True,
            )

    # Also report standard-protocol max for comparison
    X_val_std = load_x_e1(root, val_std, env=ENV)
    std_rows = []
    for k in [k for k in (128, 200, 256, 280) if k <= len(collect_std)]:
        for ss in seeds[:1]:
            rng_k = np.random.default_rng(ss)
            users = sorted(int(u) for u in rng_k.choice(collect_std, size=k, replace=False))
            X = load_x_e1(root, users, env=ENV)
            qv = choose_q(V0, X, X_val_std)
            std_rows.append({"k": k, "subset_seed": ss, "q_val": qv, "protocol": "standard_20pct_val"})

    q_at_max = [r for r in rows if r["k"] == max(r["k"] for r in rows)]
    q_star_max = int(max(set(r["q_val"] for r in q_at_max), key=[r["q_val"] for r in q_at_max].count))
    grid_limited = q_star_max == 0 and max(r["k"] for r in rows) < 350

    report = {
        "eval_type": "e2_grid_check",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "standard_pool": std_pool,
        "extended_collect": len(collect_ext),
        "extended_val": len(val_ext),
        "included_train": len(train_all),
        "A": {"antenna": a_ant},
        "rows": rows,
        "standard_protocol_spot": std_rows,
        "verdict": {
            "k_max_reached": max(r["k"] for r in rows),
            "q_star_at_k_max_mode": q_star_max,
            "grid_limited": bool(grid_limited),
            "dont_adapt_case": q_star_max == 0 and not grid_limited,
            "note": (
                "Standard 20% val freeze gives collect=280 < 350. "
                "Extended protocol reaches k=350 via 5-fold CV on all included train. "
                "If q*=0 at k=350, E2 is a genuine don't-adapt case, not grid-limited."
            ),
        },
    }
    dest = root / "new_implementation/results/logs/e2_grid_check_latest.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print("\n=== verdict ===", flush=True)
    print(json.dumps(report["verdict"], indent=2), flush=True)
    print(f"\nwrote {dest.relative_to(root)}")


if __name__ == "__main__":
    main()
