"""k-user residual diagnostics (E2/E3/E4): structure vs outside energy.

For each (env, k, subset_seed) draw k collectable users and, on that k-sample
residual spectrum (at most k eigenvalues), report:

  - outside energy (mean transform NMSE of V_s on the k rows)
  - BBP spike count (median bulk, k_eff = k)
  - effective rank and normalized effective rank (= effr / k)
  - q_val on the Stage-1 held-out set when X_val is nonempty

Site-level test outside energy is logged once per env for the Table II column.

Usage (repo root):
  PYTHONPATH=src:new_implementation python -m review.run_kuser_diag
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from adapt.crossover_rule import count_spikes, effective_rank, residual_eigenvalues
from review import context as C
from review import methods as M

Q_GRID = [0, 2, 4, 8, 16, 32, 64, 128]
SEEDS = [100, 101, 102, 103, 104]
# Default grid: E2/E3 pool is 280 → largest listed k is 256.
K_DEFAULT = [8, 16, 32, 64, 128, 256]
ENVS = ("e2", "e3", "e4")

LOG_DIR = C.ROOT / "new_implementation/results/logs"
TAB_DIR = C.ROOT / "new_implementation/results/tables"


def _outside(X: np.ndarray, Vs: np.ndarray) -> float:
    return float(M.eps_tr_basis(X, Vs).mean())


def _diag_on_collection(Vs: np.ndarray, Xc: np.ndarray) -> dict:
    """Spike / eff-rank on the k-user residual (not pool_ref)."""
    k = int(len(Xc))
    lam = residual_eigenvalues(Vs, Xc)
    sp = count_spikes(lam, k_eff=float(k), D=Vs.shape[0], bulk="median")
    effr = float(sp["effective_rank"])
    return dict(
        n_spikes=int(sp["n_spikes_pool"]),
        effective_rank=effr,
        effr_norm=effr / max(k, 1),
        sigma2=float(sp["sigma2"]),
        threshold=float(sp["threshold"]),
        n_eigs=int(len(lam)),
        outside_energy_k=_outside(Xc, Vs),
    )


def run_env(env: str, ks: list[int], seeds: list[int]) -> dict:
    ctx = C.load(env)
    n_pool = len(ctx.X_pool)
    n_val = len(ctx.X_val)
    oe_test = _outside(ctx.X_test, ctx.Vs)
    print(
        f"\n=== {env} ({ctx.env}) pool={n_pool} val={n_val} test={len(ctx.X_test)} "
        f"OE_test={oe_test:.4f} ===",
        flush=True,
    )
    rows = []
    for k in [kk for kk in ks if kk <= n_pool]:
        seeds_k = seeds[:1] if k >= n_pool else seeds
        for seed in seeds_k:
            pos = C.draw_subset(ctx, k, seed)
            Xc = ctx.X_pool[pos]
            d = _diag_on_collection(ctx.Vs, Xc)
            if n_val:
                q_val, _ = M.select_q_val(ctx.Vs, Xc, ctx.X_val, Q_GRID)
            else:
                q_val = None
            rec = dict(k=k, subset_seed=seed, q_val=q_val, **d)
            rows.append(rec)
            print(
                f"  k={k:4d} seed={seed}: OE_k={d['outside_energy_k']:.4f} "
                f"spikes={d['n_spikes']} effr={d['effective_rank']:.2f} "
                f"effr_norm={d['effr_norm']:.3f} q_val={q_val}",
                flush=True,
            )

    agg = []
    for k in sorted({r["k"] for r in rows}):
        sel = [r for r in rows if r["k"] == k]
        def rng(key):
            vals = [r[key] for r in sel]
            return dict(mean=float(np.mean(vals)),
                        lo=float(np.min(vals)), hi=float(np.max(vals)),
                        n=len(vals))
        qs = [r["q_val"] for r in sel if r["q_val"] is not None]
        agg.append(dict(
            k=k,
            outside_energy_k=rng("outside_energy_k"),
            n_spikes=rng("n_spikes"),
            effective_rank=rng("effective_rank"),
            effr_norm=rng("effr_norm"),
            q_val_mode=int(max(set(qs), key=qs.count)) if qs else None,
            q_val_mean=float(np.mean(qs)) if qs else None,
            q_vals=qs,
        ))
    return dict(
        env=ctx.env, key=env,
        counts=ctx.meta.get("counts", {}),
        outside_energy_test=oe_test,
        rows=rows, aggregate=agg,
    )


def _ranges_overlap(a: dict, b: dict) -> bool:
    return not (a["hi"] < b["lo"] or b["hi"] < a["lo"])


def separation_summary(by_env: dict) -> list[dict]:
    """Per-k: does E2 separate from E3/E4 on effr_norm / outside energy?"""
    out = []
    e2 = {a["k"]: a for a in by_env["e2"]["aggregate"]}
    for k in sorted(e2):
        row = {"k": k}
        for metric in ("effr_norm", "outside_energy_k", "n_spikes"):
            r2 = e2[k][metric]
            sep = {}
            for other in ("e3", "e4"):
                a = next((x for x in by_env[other]["aggregate"] if x["k"] == k), None)
                if a is None:
                    sep[other] = None
                    continue
                sep[other] = not _ranges_overlap(r2, a[metric])
            row[metric] = dict(
                e2=f"[{r2['lo']:.4g}, {r2['hi']:.4g}]",
                e3=(f"[{next(x for x in by_env['e3']['aggregate'] if x['k']==k)[metric]['lo']:.4g}, "
                    f"{next(x for x in by_env['e3']['aggregate'] if x['k']==k)[metric]['hi']:.4g}]"
                    if any(x["k"] == k for x in by_env["e3"]["aggregate"]) else "n/a"),
                e4=(f"[{next(x for x in by_env['e4']['aggregate'] if x['k']==k)[metric]['lo']:.4g}, "
                    f"{next(x for x in by_env['e4']['aggregate'] if x['k']==k)[metric]['hi']:.4g}]"
                    if any(x["k"] == k for x in by_env["e4"]["aggregate"]) else "n/a"),
                separates_e3=sep.get("e3"),
                separates_e4=sep.get("e4"),
            )
        out.append(row)
    return out


def write_md(by_env: dict, sep: list[dict], path: Path) -> None:
    lines = [
        "# k-user residual diagnostics",
        "",
        "Spectrum = economy-SVD residual of the **k collected users** "
        "(median bulk, k_eff=k). `effr_norm = effective_rank / k`.",
        "",
        "## Full table (seed range)",
        "",
        "| env | k | OE_k [lo,hi] | spikes [lo,hi] | effr [lo,hi] | "
        "effr_norm [lo,hi] | q_val mode | OE_test |",
        "|-----|--:|-------------:|---------------:|-------------:|"
        "-----------------:|-----------:|--------:|",
    ]
    for key in ENVS:
        block = by_env[key]
        oe_te = block["outside_energy_test"]
        for a in block["aggregate"]:
            def fmt(d, nd=4):
                if d["lo"] == d["hi"]:
                    return f"{d['mean']:.{nd}g}"
                return f"{d['mean']:.{nd}g} [{d['lo']:.{nd}g}, {d['hi']:.{nd}g}]"
            lines.append(
                f"| {key.upper()} | {a['k']} | {fmt(a['outside_energy_k'])} | "
                f"{fmt(a['n_spikes'], 0)} | {fmt(a['effective_rank'], 2)} | "
                f"{fmt(a['effr_norm'])} | {a['q_val_mode']} | {oe_te:.4f} |"
            )
    lines += [
        "",
        "## Table II style @ k=128 (Stage-1 split)",
        "",
        "| env | outside energy (test) | spikes @128 (k-user) | "
        "eff. rank | effr_norm | q* (q_val mode) |",
        "|-----|----------------------:|---------------------:|----------:|"
        "----------:|----------------:|",
    ]
    for key in ENVS:
        block = by_env[key]
        a = next((x for x in block["aggregate"] if x["k"] == 128), None)
        if a is None:
            continue
        lines.append(
            f"| {key.upper()} | {block['outside_energy_test']:.4f} | "
            f"{a['n_spikes']['mean']:.1f} "
            f"[{a['n_spikes']['lo']:.0f}, {a['n_spikes']['hi']:.0f}] | "
            f"{a['effective_rank']['mean']:.1f} | "
            f"{a['effr_norm']['mean']:.3f} | {a['q_val_mode']} |"
        )
    lines += [
        "",
        "## Separation summary (seed ranges; True = no overlap with E2)",
        "",
        "| k | metric | E2 range | E3 range | E4 range | sep E3? | sep E4? |",
        "|--:|--------|----------|----------|----------|---------|---------|",
    ]
    for row in sep:
        for metric, label in (
            ("effr_norm", "effr_norm"),
            ("outside_energy_k", "OE_k"),
            ("n_spikes", "spikes"),
        ):
            m = row[metric]
            lines.append(
                f"| {row['k']} | {label} | {m['e2']} | {m['e3']} | {m['e4']} | "
                f"{m['separates_e3']} | {m['separates_e4']} |"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", nargs="+", default=list(ENVS))
    ap.add_argument("--k", nargs="+", type=int, default=K_DEFAULT)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = ap.parse_args()

    t0 = time.time()
    by_env = {}
    for env in args.envs:
        by_env[env] = run_env(env, args.k, args.seeds)
    sep = separation_summary(by_env)

    report = dict(
        eval_type="kuser_diag",
        created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        k_grid=args.k, seeds=args.seeds,
        by_env=by_env, separation=sep,
        secs=round(time.time() - t0, 1),
    )
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    dest = LOG_DIR / "kuser_diag_latest.json"
    dest.write_text(json.dumps(report, indent=2) + "\n")
    md = TAB_DIR / "kuser_diag.md"
    write_md(by_env, sep, md)

    print("\n=== separation (effr_norm) ===", flush=True)
    for row in sep:
        m = row["effr_norm"]
        print(
            f"  k={row['k']}: E2 {m['e2']} | E3 {m['e3']} sep={m['separates_e3']} | "
            f"E4 {m['e4']} sep={m['separates_e4']}",
            flush=True,
        )
    print(f"\nwrote {dest.relative_to(C.ROOT)}")
    print(f"wrote {md.relative_to(C.ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
