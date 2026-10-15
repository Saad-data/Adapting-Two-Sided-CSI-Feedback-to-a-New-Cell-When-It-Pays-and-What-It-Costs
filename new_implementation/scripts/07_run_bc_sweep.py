#!/usr/bin/env python
"""Uplink quantization sweep b_c ∈ {8, 16} for cell completion on E4."""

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

from adapt.constants import E1, RANK, SUBSET_SEEDS  # noqa: E402
from adapt.cost_ledger import cell_swap_cost  # noqa: E402
from adapt.pools import (  # noqa: E402
    draw_collection,
    eligible_collect_pool,
    load_H_included_test,
    load_cfg,
    load_x_e1,
    repo_root,
)
from adapt.stats import summarize_with_ci  # noqa: E402
from adapt.subspace_swap import (  # noqa: E402
    fixed_rank_swap,
    make_projector_codec,
    orthonormal_basis_from_svd,
    projector_nmse,
    quantize_matrix,
)
from csixenv.baselines.pca import train_rms  # noqa: E402
from csixenv.datasets import CSIDataset  # noqa: E402
from csixenv.eval.deployment import evaluate  # noqa: E402
from csixenv.fitted import resolve_fitted_dir  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", nargs="*", type=int, default=[32, 128, 256, 1024])
    ap.add_argument("--b-c", nargs="*", type=int, default=[8, 16])
    ap.add_argument("--b-w", type=int, default=16)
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

    k_grid = list(args.k)
    seeds = list(args.subset_seeds)
    if args.quick:
        k_grid = [32, 128]
        seeds = [100, 101]

    collect, hold, val_users = eligible_collect_pool(root)
    X_val = load_x_e1(root, val_users)
    H_test, _, test_ep = load_H_included_test(root)

    rows = []
    for b_c in args.b_c:
        for k in k_grid:
            if k > len(collect):
                continue
            seeds_k = seeds if k < len(collect) else seeds[:1]
            for ss in seeds_k:
                users = draw_collection(root, collect, k, ss, hold)
                X = load_x_e1(root, users)
                Xq = quantize_matrix(X.reshape(len(X), -1), b_c).reshape(X.shape)
                q_grid = [0] + [q for q in (8, 16, 32, 64, 128) if q <= min(k, RANK)]
                best_q, best_val, best_V = 0, float("inf"), V0
                for q in q_grid:
                    out = fixed_rank_swap(V0, Xq, q)
                    V = out["V"]
                    if q > 0:
                        V = quantize_matrix(V, args.b_w)
                        V, _ = np.linalg.qr(V, mode="reduced")
                        V = V[:, :RANK]
                    v = float(np.mean(projector_nmse(V, X_val))) if len(X_val) else 0
                    if v < best_val - 1e-12:
                        best_val, best_q, best_V = v, q, V
                codec = make_projector_codec(best_V)
                ev = evaluate(
                    H_test, S, s_fit, codec,
                    cell=f"bc{b_c}", env="e4_raymobtime", ns_prep=E1,
                    ns_weights="swap", seed=ss, k_dct=k_dct, panel=panel,
                )
                ant = summarize_with_ci(ev["eps_ant"], test_ep, seed=ss)
                cost = cell_swap_cost(k, best_q, b_c=b_c, b_w=args.b_w, N=100)
                rows.append(
                    {
                        "b_c": b_c,
                        "k": k,
                        "subset_seed": ss,
                        "q_val": best_q,
                        "antenna_nmse": ant["mean"],
                        "antenna_ci": ant["episode_ci"],
                        "uplink_bits": cost["uplink_bits"],
                        "downlink_bits": cost["downlink_bits"],
                        "per_ue_bits_N100": cost["per_ue_bits"],
                    }
                )
                print(
                    f"  b_c={b_c} k={k} seed={ss}: q_val={best_q} "
                    f"ant={ant['mean']:.4f} UL={cost['uplink_bits']}",
                    flush=True,
                )

    # Aggregate
    agg = []
    for b_c in args.b_c:
        for k in k_grid:
            sel = [r for r in rows if r["b_c"] == b_c and r["k"] == k]
            if not sel:
                continue
            agg.append(
                {
                    "b_c": b_c,
                    "k": k,
                    "antenna_nmse_mean": float(np.mean([r["antenna_nmse"] for r in sel])),
                    "q_val_mode": int(max(set(r["q_val"] for r in sel), key=[r["q_val"] for r in sel].count)),
                    "uplink_bits": sel[0]["uplink_bits"],
                    "per_ue_bits_N100_mean": float(np.mean([r["per_ue_bits_N100"] for r in sel])),
                    "n": len(sel),
                }
            )

    report = {
        "eval_type": "bc_sweep",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "b_w": args.b_w,
        "rows": rows,
        "aggregate": agg,
    }
    dest = root / "new_implementation/results/logs/bc_sweep_latest.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nwrote {dest.relative_to(root)}")


if __name__ == "__main__":
    main()
