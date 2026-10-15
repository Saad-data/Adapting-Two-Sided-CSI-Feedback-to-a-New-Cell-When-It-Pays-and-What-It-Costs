#!/usr/bin/env python
"""Site-level spike diagnostic (numpy): q_site_cap vs q_val; Fig. 5 axis = pool spikes.

q_site_cap is NOT a k-user selector — see adapt/crossover_rule.py docstring.
"""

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
from adapt.crossover_rule import (  # noqa: E402
    predict_q_site_cap,
    residual_eigenvalues,
    within_one_grid_step,
)
from adapt.pools import (  # noqa: E402
    draw_collection,
    eligible_collect_pool,
    load_cfg,
    load_x_e1,
    pool_summary,
    repo_root,
)
from adapt.subspace_swap import (  # noqa: E402
    fixed_rank_swap,
    orthonormal_basis_from_svd,
    projector_nmse,
)
from csixenv.baselines.pca import train_rms  # noqa: E402
from csixenv.datasets import CSIDataset  # noqa: E402

TARGETS = ("e2_uma", "e3_rma", "e4_raymobtime")


def k_grid_for(env: str, k_max: int) -> list[int]:
    if env == "e4_raymobtime":
        base = [8, 16, 32, 64, 128, 256, 512, 1024]
    else:
        # Push E2/E3 toward pool max (incl. ≥256 when available).
        base = [8, 16, 32, 64, 128, 200, 256, 280, 320, 350]
    return [k for k in base if k <= k_max]


def q_val_on_collection(V0, X, X_val) -> int:
    q_max = min(len(X), RANK)
    q_grid = [0] + [q for q in Q_GRID if 0 < q <= q_max]
    best_q, best_val = 0, float("inf")
    for q in q_grid:
        out = fixed_rank_swap(V0, X, q)
        v = float(np.mean(projector_nmse(out["V"], X_val))) if len(X_val) else 0.0
        if v < best_val - 1e-12:
            best_val, best_q = v, q
    return int(best_q)


def run_env(root, V0, env: str, seeds: list[int]) -> dict:
    summary = pool_summary(root, env)
    collect, hold, val_users = eligible_collect_pool(root, env)
    X_val = load_x_e1(root, val_users, env=env)
    # Stable residual spectrum on the full collect pool; k enters only via threshold + cap.
    X_pool = load_x_e1(root, collect, env=env)
    lam_ref = residual_eigenvalues(V0, X_pool)
    print(
        f"  pool spectrum n={len(X_pool)} effr={float((lam_ref.sum()**2)/max((lam_ref**2).sum(),1e-30)):.2f}",
        flush=True,
    )
    k_max = len(collect)
    rows = []
    for k in k_grid_for(env, k_max):
        seeds_k = seeds if k < k_max else seeds[:1]
        for ss in seeds_k:
            users = draw_collection(root, collect, k, ss, hold, env=env)
            X = load_x_e1(root, users, env=env)
            rule = predict_q_site_cap(V0, X, k=k, lam_ref=lam_ref)
            qv = q_val_on_collection(V0, X, X_val)
            ok = within_one_grid_step(rule["q_site_cap_grid"], qv)
            rows.append(
                {
                    "k": k,
                    "subset_seed": ss,
                    "q_val": qv,
                    "q_site_cap": rule["q_site_cap"],
                    "q_site_cap_grid": rule["q_site_cap_grid"],
                    "n_spikes_pool": rule["n_spikes_pool"],
                    "n_spikes_capped": rule["n_spikes_capped"],
                    "effective_rank": rule["effective_rank"],
                    "sigma2": rule["sigma2"],
                    "threshold": rule["threshold"],
                    "gamma": rule["gamma"],
                    "spectrum": rule["spectrum"],
                    "n_spectrum": rule["n_spectrum"],
                    "within_one_grid_step": ok,
                }
            )
            print(
                f"  {env} k={k} seed={ss}: spikes_pool={rule['n_spikes_pool']} "
                f"capped={rule['n_spikes_capped']} "
                f"effr={rule['effective_rank']:.2f} q_site_cap={rule['q_site_cap']} "
                f"grid={rule['q_site_cap_grid']} q_val={qv} ok={ok}",
                flush=True,
            )

    agg = []
    for k in sorted({r["k"] for r in rows}):
        sel = [r for r in rows if r["k"] == k]
        agg.append(
            {
                "k": k,
                "n_spikes_pool_mean": float(np.mean([r["n_spikes_pool"] for r in sel])),
                "n_spikes_capped_mean": float(np.mean([r["n_spikes_capped"] for r in sel])),
                "effective_rank_mean": float(np.mean([r["effective_rank"] for r in sel])),
                "q_site_cap_mean": float(np.mean([r["q_site_cap"] for r in sel])),
                "q_site_cap_grid_mode": int(
                    max(
                        set(r["q_site_cap_grid"] for r in sel),
                        key=[r["q_site_cap_grid"] for r in sel].count,
                    )
                ),
                "q_val_mode": int(max(set(r["q_val"] for r in sel), key=[r["q_val"] for r in sel].count)),
                "q_val_mean": float(np.mean([r["q_val"] for r in sel])),
                "frac_within_one_step": float(np.mean([r["within_one_grid_step"] for r in sel])),
                "n": len(sel),
            }
        )
    return {
        "env": env,
        "pool": summary,
        "spectrum": "pool_ref",
        "n_spectrum": int(len(lam_ref)),
        "note": (
            "Site-level diagnostic on the whole collectable pool. "
            "Not a k-user selection rule; uses more data than a cell collects. "
            "σ² = median of economy-SVD residual eigenvalues (the nonzero ones)."
        ),
        "rows": rows,
        "aggregate": agg,
    }


def fig5_points(by_env: dict, prefer_k: int = 128) -> list[dict]:
    pts = []
    for env, block in by_env.items():
        agg = block["aggregate"]
        pick = None
        for prefer in (prefer_k, 64, 32, 256, 16, 8):
            for a in agg:
                if a["k"] == prefer:
                    pick = a
                    break
            if pick:
                break
        if pick is None and agg:
            pick = agg[-1]
        if pick:
            pts.append(
                {
                    "env": env,
                    "k": pick["k"],
                    "n_spikes_pool": pick["n_spikes_capped_mean"],
                    "n_spikes_pool_raw": pick["n_spikes_pool_mean"],
                    "effective_rank": pick["effective_rank_mean"],
                    "q_star": pick["q_val_mode"],
                    "q_site_cap_grid": pick["q_site_cap_grid_mode"],
                    "frac_cap_near_qval": pick["frac_within_one_step"],
                }
            )
    return pts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", nargs="*", default=list(TARGETS))
    ap.add_argument("--subset-seeds", nargs="*", type=int, default=list(SUBSET_SEEDS))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    root = repo_root()
    _ = load_cfg(root)
    rms = train_rms(root, E1)
    x_e1, _, _ = CSIDataset(root, E1, "train", fit_id=E1).numpy()
    V0 = orthonormal_basis_from_svd((x_e1 / rms).astype(np.float64), RANK)

    seeds = [100, 101] if args.quick else list(args.subset_seeds)
    by_env = {}
    for env in args.envs:
        print(f"\n=== spectral {env} ===", flush=True)
        by_env[env] = run_env(root, V0, env, seeds)

    fig5 = fig5_points(by_env)
    # Pass / fail summary
    pass_notes = {}
    for env, block in by_env.items():
        # at largest k and at k=128 if present
        a128 = next((a for a in block["aggregate"] if a["k"] == 128), block["aggregate"][-1])
        spikes = a128["n_spikes_capped_mean"]
        qstar = a128["q_val_mode"]
        frac = float(np.mean([a["frac_within_one_step"] for a in block["aggregate"]]))
        if env == "e2_uma":
            pass_notes[env] = {
                "no_spikes": spikes < 1.0,
                "q_star_zero": qstar == 0,
                "rule_frac_ok": frac,
                "pass": spikes < 1.0 and qstar == 0,
            }
        else:
            pass_notes[env] = {
                "many_spikes": spikes >= 16,
                "q_star_near_r": qstar >= 64,
                "rule_frac_ok": frac,
                "pass": spikes >= 16 and qstar >= 64,
            }

    report = {
        "eval_type": "spectral_rule",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "q_grid": list(Q_GRID),
        "by_env": by_env,
        "fig5_qstar_vs_spikes": fig5,
        "pass_notes": pass_notes,
    }
    dest = root / "new_implementation/results/logs/spectral_rule_latest.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2) + "\n")

    print("\n=== Fig.5 points (q* vs pool spikes; diagnostic) ===", flush=True)
    for p in fig5:
        print(
            f"  {p['env']}: spikes_pool={p['n_spikes_pool']:.2f} effr={p['effective_rank']:.2f} "
            f"q*={p['q_star']} q_site_cap_grid={p['q_site_cap_grid']} (k={p['k']})",
            flush=True,
        )
    print("\n=== pass notes ===", flush=True)
    print(json.dumps(pass_notes, indent=2), flush=True)
    print(f"\nwrote {dest.relative_to(root)}")


if __name__ == "__main__":
    main()
