"""Two-level bootstrap: collection luck × test-episode luck (E4).

Level 1 — resample subset seeds (with replacement among the frozen draws).
Level 2 — within each outer draw, resample test episodes (episode-weighted).

Compares ``completion_qfull`` (and ``completion_qval`` when val exists) to the
unadapted codec A. Reports CI width ratio vs a single-level episode bootstrap
on the seed-averaged per-user Δ.

Usage (repo root):
  PYTHONPATH=src:new_implementation python -m review.run_twolevel_bootstrap
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from review import context as C
from review import methods as M

Q_GRID = [0, 2, 4, 8, 16, 32, 64, 128]
SEEDS = [100, 101, 102, 103, 104]
K_DEFAULT = [8, 16, 32, 64, 128]
B_OUTER = 2000
B_W = 16

LOG_DIR = C.ROOT / "new_implementation/results/logs"
TAB_DIR = C.ROOT / "new_implementation/results/tables"


def _episode_groups(ep: np.ndarray):
    eps = np.unique(ep)
    return eps, [np.flatnonzero(ep == e) for e in eps]


def _episode_mean(d: np.ndarray, groups) -> float:
    return float(np.mean([d[g].mean() for g in groups]))


def _pct(a: np.ndarray, alpha: float = 0.05):
    return [float(np.percentile(a, 100 * alpha / 2)),
            float(np.percentile(a, 100 * (1 - alpha / 2)))]


def single_level_ci(d_avg: np.ndarray, ep: np.ndarray, B: int, seed: int) -> dict:
    """Episode bootstrap on a fixed (seed-averaged) per-user Δ."""
    eps, groups = _episode_groups(ep)
    sums = np.array([d_avg[g].sum() for g in groups])
    cnts = np.array([len(g) for g in groups])
    em = sums / cnts
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(eps), size=(B, len(eps)))
    boots = em[draw].mean(1)
    lo, hi = _pct(boots)
    return dict(
        mean=float(em.mean()), lo=lo, hi=hi, width=hi - lo,
        excludes_zero=bool(hi < 0 or lo > 0),
        weighting="episode_weighted",
        level="single_episode_on_seed_avg",
    )


def two_level_ci(per_seed_d: list[np.ndarray], ep: np.ndarray,
                 B: int, seed: int) -> dict:
    """Outer: resample collection seeds; inner: resample episodes."""
    S = len(per_seed_d)
    eps, groups = _episode_groups(ep)
    # Precompute episode means per collection seed: [S, n_ep]
    emat = np.stack(
        [np.array([d[g].mean() for g in groups]) for d in per_seed_d],
        axis=0,
    )
    rng = np.random.default_rng(seed)
    outer = rng.integers(0, S, size=(B, S))          # which collections
    inner = rng.integers(0, len(eps), size=(B, len(eps)))
    boots = np.empty(B)
    for b in range(B):
        # mean over resampled collections of (episode-resampled mean)
        boots[b] = emat[outer[b]][:, inner[b]].mean()
    lo, hi = _pct(boots)
    point = float(emat.mean())
    return dict(
        mean=point, lo=lo, hi=hi, width=hi - lo,
        excludes_zero=bool(hi < 0 or lo > 0),
        weighting="episode_weighted",
        level="two_level_collection_x_episode",
        n_collections=S,
    )


def collect_deltas(ctx, k: int, seeds: list[int], b_c: int | None, method: str):
    """Per-seed per-user Δ = method_ant - A_ant (negative ⇒ method better)."""
    trA, antA = M.eps_tr_basis(ctx.X_test, ctx.Vs), None
    antA = M.eps_ant(trA, ctx.rho_test)
    nval = len(ctx.X_val)
    out = []
    meta = []
    for seed in seeds:
        pos = C.draw_subset(ctx, k, seed)
        Xc = M.unit_rows(M.quantize_rows(ctx.X_pool[pos], b_c))
        Xv = (M.unit_rows(M.quantize_rows(ctx.X_val, b_c))
              if nval else ctx.X_val)
        if method == "completion_qfull":
            q = min(len(pos), ctx.r)
        elif method == "completion_qval":
            if not nval:
                continue
            q, _ = M.select_q_val(ctx.Vs, Xc, Xv, Q_GRID)
        else:
            raise ValueError(method)
        V, _, _ = M.completion_basis(ctx.Vs, Xc, q)
        ant = M.eps_ant(M.eps_tr_basis(ctx.X_test, V), ctx.rho_test)
        out.append((ant - antA).astype(np.float64))
        meta.append(dict(subset_seed=seed, q=int(q), ant=float(ant.mean())))
        print(f"  {method} k={k} seed={seed} q={q} ant={ant.mean():.4f} "
              f"ΔA={float((ant-antA).mean()):+.4f}", flush=True)
    return out, meta, antA


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="e4")
    ap.add_argument("--k", nargs="+", type=int, default=K_DEFAULT)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--bc", type=int, default=8)
    ap.add_argument("--B", type=int, default=B_OUTER)
    ap.add_argument("--methods", nargs="+",
                    default=["completion_qfull", "completion_qval"])
    args = ap.parse_args()

    ctx = C.load(args.env)
    t0 = time.time()
    rows = []
    for k in [kk for kk in args.k if kk <= len(ctx.X_pool)]:
        seeds_k = args.seeds[:1] if k >= len(ctx.X_pool) else args.seeds
        for method in args.methods:
            print(f"\n=== {method} k={k} ===", flush=True)
            deltas, meta, antA = collect_deltas(
                ctx, k, seeds_k, args.bc, method)
            if not deltas:
                continue
            d_avg = np.mean(np.stack(deltas, 0), axis=0)
            sl = single_level_ci(d_avg, ctx.ep_test, args.B, seed=0)
            tl = two_level_ci(deltas, ctx.ep_test, args.B, seed=1)
            ratio = (tl["width"] / sl["width"]) if sl["width"] > 0 else float("nan")
            rec = dict(
                k=k, method=method, b_c=args.bc,
                A_ant=float(antA.mean()),
                seed_meta=meta,
                single_level=sl, two_level=tl,
                width_ratio_two_over_single=float(ratio),
            )
            rows.append(rec)
            print(
                f"  single Δ={sl['mean']:+.4f} [{sl['lo']:+.4f}, {sl['hi']:+.4f}] "
                f"excl0={sl['excludes_zero']}",
                flush=True,
            )
            print(
                f"  two-level Δ={tl['mean']:+.4f} [{tl['lo']:+.4f}, {tl['hi']:+.4f}] "
                f"excl0={tl['excludes_zero']} width_ratio={ratio:.3f}",
                flush=True,
            )

    report = dict(
        eval_type="twolevel_bootstrap",
        created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        env=ctx.env, b_c=args.bc, B=args.B, seeds=args.seeds,
        rows=rows, secs=round(time.time() - t0, 1),
        note=(
            "Δ = method − A (antenna NMSE); negative means method better. "
            "width_ratio = two_level.width / single_level.width."
        ),
    )
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    dest = LOG_DIR / "twolevel_bootstrap_latest.json"
    dest.write_text(json.dumps(report, indent=2) + "\n")

    md_lines = [
        "# Two-level bootstrap (collection × episode) — E4",
        "",
        report["note"],
        "",
        f"b_c={args.bc}, B={args.B}, seeds={args.seeds}.",
        "",
        "| k | method | Δ mean | single CI | excl0 | two-level CI | excl0 | width ratio |",
        "|--:|--------|-------:|-----------|------:|--------------|------:|------------:|",
    ]
    for r in rows:
        sl, tl = r["single_level"], r["two_level"]
        md_lines.append(
            f"| {r['k']} | {r['method']} | {tl['mean']:+.4f} | "
            f"[{sl['lo']:+.4f}, {sl['hi']:+.4f}] | {sl['excludes_zero']} | "
            f"[{tl['lo']:+.4f}, {tl['hi']:+.4f}] | {tl['excludes_zero']} | "
            f"{r['width_ratio_two_over_single']:.3f} |"
        )
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    md = TAB_DIR / "twolevel_bootstrap.md"
    md.write_text("\n".join(md_lines) + "\n")

    print(f"\nwrote {dest.relative_to(C.ROOT)}")
    print(f"wrote {md.relative_to(C.ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
