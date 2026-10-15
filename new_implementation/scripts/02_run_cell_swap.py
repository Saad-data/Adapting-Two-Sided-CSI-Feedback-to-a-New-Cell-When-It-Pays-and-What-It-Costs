#!/usr/bin/env python
"""Step 2 — cell-level fixed-rank swap over (k, subset_seed, q); choose q_val."""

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

from adapt.constants import (  # noqa: E402
    E1,
    K_GRID,
    Q_GRID,
    RANK,
    SUBSET_SEEDS,
)
from adapt.cost_ledger import N_VAL_E4, cell_swap_cost, summarize_cost  # noqa: E402
from adapt.pools import (  # noqa: E402
    draw_collection,
    eligible_collect_pool,
    included_ids,
    load_H_included_test,
    load_x_e1,
    load_cfg,
    repo_root,
)
from adapt.subspace_swap import (  # noqa: E402
    fixed_rank_swap,
    make_projector_codec,
    orthonormal_basis_from_svd,
    quantize_matrix,
    unit_normalize,
)
from csixenv.baselines.pca import train_rms  # noqa: E402
from csixenv.datasets import CSIDataset  # noqa: E402
from csixenv.eval.deployment import evaluate  # noqa: E402
from csixenv.fitted import resolve_fitted_dir  # noqa: E402


def mean_stats(ev: dict) -> dict:
    tr, ant, rho = ev["eps_tr"], ev["eps_ant"], ev["rho"]
    return {
        "transform_nmse": float(np.mean(tr)),
        "antenna_nmse": float(np.mean(ant)),
        "weighted_transform_nmse": float(np.sum(rho * tr) / max(np.sum(rho), 1e-30)),
        "rho_mean": float(np.mean(rho)),
        "n": int(len(tr)),
    }


def eval_V(root, H, S, s_fit, V, k_dct, panel, cell: str) -> dict:
    codec = make_projector_codec(V)
    ev = evaluate(
        H, S, s_fit, codec,
        cell=cell, env="e4_raymobtime", ns_prep=E1,
        ns_weights=f"swap_{cell}", seed=-1, k_dct=k_dct, panel=panel,
    )
    return mean_stats(ev)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", nargs="*", type=int, default=None)
    ap.add_argument("--q", nargs="*", type=int, default=None)
    ap.add_argument("--subset-seeds", nargs="*", type=int, default=None)
    ap.add_argument("--b-c", type=int, default=16)
    ap.add_argument("--b-w", type=int, default=16)
    ap.add_argument("--quick", action="store_true", help="tiny grid for smoke test")
    args = ap.parse_args()

    root = repo_root()
    cfg = load_cfg(root)
    k_dct = int(cfg["transform"]["k_dct"])
    panel = tuple(cfg["system"]["panel"])
    S = np.load(resolve_fitted_dir(root, E1) / "beam_indices.npy")
    s_fit = float(train_rms(root, E1))

    k_grid = list(args.k or K_GRID)
    q_grid = list(args.q or Q_GRID)
    seeds = list(args.subset_seeds or SUBSET_SEEDS)
    if args.quick:
        k_grid = [8, 32, 128, 256]
        q_grid = [0, 4, 8, 16, 32]
        seeds = [100, 101]

    print("fitting source V from E1 train …", flush=True)
    rms = train_rms(root, E1)
    x_e1, _, _ = CSIDataset(root, E1, "train", fit_id=E1).numpy()
    V0 = orthonormal_basis_from_svd((x_e1 / rms).astype(np.float64), RANK)

    collect, hold, val_users = eligible_collect_pool(root)
    k_max = len(collect)
    k_grid = [k for k in k_grid if 0 < k <= k_max]
    print(
        f"collect={len(collect)} val_holdout={len(val_users)} ep={sorted(hold)} "
        f"k_grid={k_grid} q_grid={q_grid} seeds={seeds}",
        flush=True,
    )

    X_val_raw = load_x_e1(root, val_users)
    # Match review/: held-out used for q_val sees the same uplink quantizer.
    Xvf = unit_normalize(X_val_raw.reshape(len(X_val_raw), -1))
    if args.b_c < 32:
        from review.methods import quantize_rows

        Xvf = unit_normalize(quantize_rows(Xvf, args.b_c))
    X_val = Xvf.reshape(X_val_raw.shape) if len(X_val_raw) else X_val_raw
    H_test, test_ids, test_ep = load_H_included_test(root)
    print(f"test included {len(H_test)}; val tensors {len(X_val)} b_c={args.b_c}", flush=True)

    # No-adapt baseline on test
    base = eval_V(root, H_test, S, s_fit, V0, k_dct, panel, "A_noadapt")
    print(
        f"A no-adapt: ant={base['antenna_nmse']:.4f} tr={base['transform_nmse']:.4f}",
        flush=True,
    )

    rows = []
    for k in k_grid:
        seeds_k = seeds if k < k_max else seeds[:1]
        for ss in seeds_k:
            users = draw_collection(root, collect, k, ss, hold)
            X_raw = load_x_e1(root, users)
            # Uplink quantizer matches review/: unit-normalize, then symmetric
            # per-row max-abs uniform quantize (not global matrix min/max).
            Xf = unit_normalize(X_raw.reshape(len(X_raw), -1))
            if args.b_c < 32:
                from review.methods import quantize_rows

                Xf = unit_normalize(quantize_rows(Xf, args.b_c))
            X_up = Xf.reshape(X_raw.shape)

            best_q, best_val = 0, float("inf")
            per_q = []
            for q in q_grid:
                if q > 0 and k < q:
                    continue
                out = fixed_rank_swap(V0, X_up, int(q), unit_norm=True)
                Vq = out["V"]
                # Simulate broadcast quantization of new directions only when q>0
                if q > 0:
                    # Quantize full V' for a conservative broadcast sim
                    Vq = quantize_matrix(Vq, args.b_w)
                    # Re-orthonormalize after quant
                    Vq, _ = np.linalg.qr(Vq, mode="reduced")
                    Vq = Vq[:, :RANK]

                # Select q on holdout (transform NMSE of projector on val x)
                from adapt.subspace_swap import projector_nmse

                val_nmse = float(np.mean(projector_nmse(Vq, X_val))) if len(X_val) else out["G_hat"]
                te = eval_V(root, H_test, S, s_fit, Vq, k_dct, panel, f"swap_q{q}")
                rec = {
                    "k": k,
                    "subset_seed": ss,
                    "q": int(q),
                    "val_transform_nmse": val_nmse,
                    "G_hat": float(out["G_hat"]),
                    "dropped_idx": out["dropped_idx"],
                    **{f"test_{kk}": vv for kk, vv in te.items()},
                    "cost": None,  # filled below with n_val policy
                }
                per_q.append(rec)
                if val_nmse < best_val - 1e-12:
                    best_val, best_q = val_nmse, int(q)

            # completion_qfull: q = min(k, r), no held-out selection cost
            q_full = min(k, RANK)
            out_full = fixed_rank_swap(V0, X_up, int(q_full), unit_norm=True)
            V_full = out_full["V"]
            if q_full > 0:
                V_full = quantize_matrix(V_full, args.b_w)
                V_full, _ = np.linalg.qr(V_full, mode="reduced")
                V_full = V_full[:, :RANK]
            te_full = eval_V(root, H_test, S, s_fit, V_full, k_dct, panel, "completion_qfull")
            from adapt.subspace_swap import projector_nmse

            rows.append(
                {
                    "k": k,
                    "subset_seed": ss,
                    "q": int(q_full),
                    "method": "completion_qfull",
                    "is_q_val": False,
                    "is_q_full": True,
                    "val_transform_nmse": float(np.mean(projector_nmse(V_full, X_val)))
                    if len(X_val)
                    else float(out_full["G_hat"]),
                    "G_hat": float(out_full["G_hat"]),
                    "dropped_idx": out_full["dropped_idx"],
                    **{f"test_{kk}": vv for kk, vv in te_full.items()},
                    "cost": cell_swap_cost(
                        k, int(q_full), b_c=args.b_c, b_w=args.b_w, n_val=0
                    ),
                    "n_val_charged": 0,
                }
            )

            # q_val grid rows (held-out charged)
            for rec in per_q:
                rec["method"] = "completion_grid"
                rec["is_q_val"] = rec["q"] == best_q
                rec["is_q_full"] = False
                rec["n_val_charged"] = N_VAL_E4
                rec["cost"] = summarize_cost(
                    k, int(rec["q"]), b_c=args.b_c, b_w=args.b_w, n_val=N_VAL_E4
                )
                rows.append(rec)
            chosen = next(r for r in per_q if r["q"] == best_q)
            print(
                f"  k={k} seed={ss}: q_val={best_q} "
                f"ant={chosen['test_antenna_nmse']:.4f} "
                f"qfull={q_full} ant={te_full['antenna_nmse']:.4f} "
                f"(A ant={base['antenna_nmse']:.4f})",
                flush=True,
            )

    # Aggregate q_val and completion_qfull curves
    agg = []
    agg_full = []
    for k in k_grid:
        sel = [r for r in rows if r["k"] == k and r.get("is_q_val")]
        if sel:
            ants = [r["test_antenna_nmse"] for r in sel]
            qs = [r["q"] for r in sel]
            agg.append(
                {
                    "k": k,
                    "method": "completion_qval",
                    "q_val_mean": float(np.mean(qs)),
                    "q_val_mode": int(max(set(qs), key=qs.count)),
                    "antenna_nmse_mean": float(np.mean(ants)),
                    "antenna_nmse_std": float(np.std(ants)),
                    "transform_nmse_mean": float(
                        np.mean([r["test_transform_nmse"] for r in sel])
                    ),
                    "delta_ant_vs_A": float(np.mean(ants) - base["antenna_nmse"]),
                    "n_seeds": len(sel),
                    "n_val_charged": N_VAL_E4,
                }
            )
        sel_f = [r for r in rows if r["k"] == k and r.get("is_q_full")]
        if sel_f:
            ants = [r["test_antenna_nmse"] for r in sel_f]
            agg_full.append(
                {
                    "k": k,
                    "method": "completion_qfull",
                    "q": min(k, RANK),
                    "antenna_nmse_mean": float(np.mean(ants)),
                    "antenna_nmse_std": float(np.std(ants)),
                    "transform_nmse_mean": float(
                        np.mean([r["test_transform_nmse"] for r in sel_f])
                    ),
                    "delta_ant_vs_A": float(np.mean(ants) - base["antenna_nmse"]),
                    "n_seeds": len(sel_f),
                    "n_val_charged": 0,
                    "cost_no_val": cell_swap_cost(
                        k, min(k, RANK), b_c=args.b_c, b_w=args.b_w, n_val=0
                    ),
                }
            )

    report = {
        "eval_type": "cell_swap",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "b_c": args.b_c,
        "b_w": args.b_w,
        "holdout_episodes": sorted(hold),
        "no_adapt": base,
        "k_grid": k_grid,
        "q_grid": q_grid,
        "subset_seeds": seeds,
        "rows": rows,
        "q_val_aggregate": agg,
        "completion_qfull_aggregate": agg_full,
        "n_test": len(H_test),
        "n_val": len(val_users),
        "n_val_policy": {
            "completion_qval": N_VAL_E4,
            "completion_qfull": 0,
            "fine_tuning": N_VAL_E4,
        },
    }
    # Keep unversioned latest + b_c-tagged copy (cell_swap historically used b_c=16).
    dest = root / "new_implementation/results/logs/cell_swap_latest.json"
    dest_bc = root / f"new_implementation/results/logs/cell_swap_bc{args.b_c}_latest.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2) + "\n"
    dest.write_text(text)
    dest_bc.write_text(text)
    print("\n=== q_val aggregate (antenna NMSE; n_val=88 charged) ===", flush=True)
    for a in agg:
        print(
            f"  k={a['k']:>4}: ant={a['antenna_nmse_mean']:.4f}±{a['antenna_nmse_std']:.4f} "
            f"q≈{a['q_val_mode']}  ΔA={a['delta_ant_vs_A']:+.4f}",
            flush=True,
        )
    print("\n=== completion_qfull aggregate (q=min(k,r); n_val=0) ===", flush=True)
    for a in agg_full:
        bits = a["cost_no_val"]["total_bits"]
        print(
            f"  k={a['k']:>4}: ant={a['antenna_nmse_mean']:.4f}±{a['antenna_nmse_std']:.4f} "
            f"q={a['q']}  bits={bits}  ΔA={a['delta_ant_vs_A']:+.4f}",
            flush=True,
        )
    print(f"\nwrote {dest.relative_to(root)}")
    print(f"wrote {dest_bc.relative_to(root)}")


if __name__ == "__main__":
    main()
