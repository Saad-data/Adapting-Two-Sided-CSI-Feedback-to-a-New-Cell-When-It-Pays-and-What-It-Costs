#!/usr/bin/env python
"""Required multi-target completion: E2, E3, E4 — q_val and shift size for Fig. 5."""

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
from adapt.pools import (  # noqa: E402
    draw_collection,
    eligible_collect_pool,
    included_ids,
    load_H_included_test,
    load_cfg,
    load_x_e1,
    pool_summary,
    repo_root,
    shift_size,
)
from adapt.stats import summarize_with_ci  # noqa: E402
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

TARGETS = ("e2_uma", "e3_rma", "e4_raymobtime")


def eval_V(root, H, S, s_fit, V, env, k_dct, panel, test_ep):
    codec = make_projector_codec(V)
    ev = evaluate(
        H, S, s_fit, codec,
        cell="completion", env=env, ns_prep=E1, ns_weights="V",
        seed=-1, k_dct=k_dct, panel=panel,
    )
    return {
        "antenna": summarize_with_ci(ev["eps_ant"], test_ep if env == "e4_raymobtime" else None),
        "transform": summarize_with_ci(ev["eps_tr"], test_ep if env == "e4_raymobtime" else None),
    }


def k_grid_for(env: str, k_max: int, quick: bool) -> list[int]:
    if quick:
        base = [8, 32, 64]
    elif env == "e4_raymobtime":
        base = [8, 16, 32, 64, 128, 256]
    else:
        # E2/E3 collect pools are small (~280)
        base = [8, 16, 32, 64, 128]
    return [k for k in base if k <= k_max]


def run_env(root, V0, S, s_fit, k_dct, panel, env: str, seeds, quick: bool) -> dict:
    print(f"\n=== target {env} ===", flush=True)
    summary = pool_summary(root, env)
    collect, hold, val_users = eligible_collect_pool(root, env)
    print(json.dumps(summary), flush=True)
    X_val = load_x_e1(root, val_users, env=env)
    H_test, _, test_ep = load_H_included_test(root, env)
    shift = shift_size(root, V0, env)

    a = eval_V(root, H_test, S, s_fit, V0, env, k_dct, panel, test_ep)
    print(
        f"  shift outside={shift['mean_outside_energy']:.4f} "
        f"A_tr={shift['A_transform_nmse']:.4f} A_ant={a['antenna']['mean']:.4f}",
        flush=True,
    )

    rows = []
    for k in k_grid_for(env, len(collect), quick):
        seeds_k = seeds if k < len(collect) else seeds[:1]
        for ss in seeds_k:
            users = draw_collection(root, collect, k, ss, hold, env=env)
            X = load_x_e1(root, users, env=env)
            q_max = min(k, RANK)
            q_grid = [0] + [q for q in (2, 4, 8, 16, 32, 64, 128) if 0 < q <= q_max]
            best_q, best_val, best_V = 0, float("inf"), V0
            for q in q_grid:
                out = fixed_rank_swap(V0, X, q)
                v = float(np.mean(projector_nmse(out["V"], X_val))) if len(X_val) else 0.0
                if v < best_val - 1e-12:
                    best_val, best_q, best_V = v, q, out["V"]
            te = eval_V(root, H_test, S, s_fit, best_V, env, k_dct, panel, test_ep)
            rows.append(
                {
                    "k": k,
                    "subset_seed": ss,
                    "q_val": best_q,
                    "val_transform_nmse": best_val,
                    "test_antenna_nmse": te["antenna"]["mean"],
                    "test_transform_nmse": te["transform"]["mean"],
                    "antenna_ci": te["antenna"].get("episode_ci"),
                }
            )
            print(
                f"  k={k} seed={ss}: q_val={best_q} "
                f"ant={te['antenna']['mean']:.4f} tr={te['transform']['mean']:.4f}",
                flush=True,
            )

    # Aggregate q_val vs k
    agg = []
    for k in sorted({r["k"] for r in rows}):
        sel = [r for r in rows if r["k"] == k]
        qs = [r["q_val"] for r in sel]
        agg.append(
            {
                "k": k,
                "q_val_mean": float(np.mean(qs)),
                "q_val_mode": int(max(set(qs), key=qs.count)),
                "antenna_nmse_mean": float(np.mean([r["test_antenna_nmse"] for r in sel])),
                "n": len(sel),
            }
        )

    return {
        "env": env,
        "pool": summary,
        "shift": shift,
        "no_adapt": a,
        "rows": rows,
        "q_val_aggregate": agg,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", nargs="*", default=list(TARGETS))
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

    seeds = [100, 101] if args.quick else list(args.subset_seeds)
    by_env = {}
    for env in args.envs:
        by_env[env] = run_env(root, V0, S, s_fit, k_dct, panel, env, seeds, args.quick)

    # Fig.5 table: at a common k (min of k_max across envs among {32,64,128})
    fig5 = []
    for env, block in by_env.items():
        shift = block["shift"]["mean_outside_energy"]
        # prefer k=128 if available else largest k
        agg = block["q_val_aggregate"]
        pick = None
        for prefer in (128, 64, 32, 16, 8):
            for a in agg:
                if a["k"] == prefer:
                    pick = a
                    break
            if pick:
                break
        if pick is None and agg:
            pick = agg[-1]
        if pick:
            fig5.append(
                {
                    "env": env,
                    "shift_outside_energy": shift,
                    "A_transform_nmse": block["shift"]["A_transform_nmse"],
                    "k": pick["k"],
                    "q_star": pick["q_val_mode"],
                    "q_star_mean": pick["q_val_mean"],
                    "antenna_nmse": pick["antenna_nmse_mean"],
                }
            )

    report = {
        "eval_type": "multi_target_completion",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "by_env": by_env,
        "fig5_qstar_vs_shift": fig5,
    }
    dest = root / "new_implementation/results/logs/multi_target_latest.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print("\n=== Fig.5 points (q* vs shift) ===", flush=True)
    for r in fig5:
        print(
            f"  {r['env']}: shift={r['shift_outside_energy']:.4f} "
            f"q*={r['q_star']} (k={r['k']})",
            flush=True,
        )
    print(f"\nwrote {dest.relative_to(root)}")


if __name__ == "__main__":
    main()
