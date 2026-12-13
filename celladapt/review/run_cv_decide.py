"""Task 3: decide whether to adapt from the k collected users alone (no held-out data).

For every site, k, and collection subset:
  1. split the k collected users into folds (whole episodes on E4, 5 random folds on IID sites);
  2. on each fold, fit completion with q = min(k_train, r) on the other folds and compare its
     error on the left-out fold with the unadapted codec's error on the same fold;
  3. adapt (q = min(k, r) with all k users) if completion wins on average, else keep V_s (q = 0).
Nothing is tuned: no threshold, no calibration site, no held-out channels.

Reported per site and k:
  - adapt decisions over the five subsets;
  - test antenna NMSE of A, of completion, and of the chosen action (user mean over subsets);
  - oracle = better of the two fixed actions on test, per subset; regret = chosen - oracle;
  - the same regret for "always adapt", and the decision accuracy against the oracle action;
  - the normalized effective rank (participation ratio / k) of the collected residual, to show
    whether the CV decision agrees with the structure statistic of Section V-B.

Usage (repo root, PYTHONPATH=src:celladapt):
  python -m review.run_cv_decide                    # e4 e2 e3, k = 8 16 32 64 128 256
  python -m review.run_cv_decide --envs synthetic --skip-gate
Outputs: results/logs/review_cv_decide_latest.json, results/tables/cv_decide.md,
         results/figures/fig_cv_decide.pdf
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from review import context as C
from review import methods as M
from review import subspace_baselines as SB

K_GRID = [8, 16, 32, 64, 128, 256]
SEEDS = [100, 101, 102, 103, 104]


def residual_stats(Xc, Vs):
    """Outside energy and participation ratio / k of the collected residual (Section V-B)."""
    k, D = Xc.shape
    R0 = Xc - (Xc @ Vs) @ Vs.T
    lam = np.linalg.svd(R0, compute_uv=False) ** 2 / k
    lam = lam[lam > 1e-12 * max(lam.max(), 1e-300)]
    pr = lam.sum() ** 2 / (lam ** 2).sum()
    return dict(outside=float((R0 ** 2).sum(1).mean()), pr_norm=float(pr / min(k, D - Vs.shape[1])))


def decide(ctx, Xc, groups, cv_seed):
    r = ctx.r
    folds = SB.folds_for(groups, seed=cv_seed)
    cv_A = SB.cv_error(lambda X: ctx.Vs, Xc, folds)
    cv_C = SB.cv_error(lambda X: M.completion_basis(ctx.Vs, X, min(len(X), r))[0], Xc, folds)
    return bool(cv_C < cv_A), cv_A, cv_C, len(folds)


def run_site(env, args):
    ctx = C.load(env)
    ev = lambda V: M.eps_ant(M.eps_tr_basis(ctx.X_test, V), ctx.rho_test)
    antA = ev(ctx.Vs)
    rows = []
    for k in [k for k in args.k if k < len(ctx.X_pool)]:
        for seed in args.seeds:
            pos = C.draw_subset(ctx, k, seed)
            Xc = M.unit_rows(M.quantize_rows(ctx.X_pool[pos], args.bc))
            adapt, cv_A, cv_C, nf = decide(ctx, Xc, ctx.ep_pool[pos], args.cv_seed)
            eC = ev(M.completion_basis(ctx.Vs, Xc, min(k, ctx.r))[0])
            eX = eC if adapt else antA
            a_, c_ = float(antA.mean()), float(eC.mean())
            oracle_adapt = c_ < a_
            st = residual_stats(Xc, ctx.Vs)
            rows.append(dict(k=k, subset_seed=seed, n_folds=nf, cv_A=cv_A, cv_C=cv_C, adapt=adapt,
                             oracle_adapt=bool(oracle_adapt), ant_A=a_, ant_C=c_, ant_chosen=float(eX.mean()),
                             regret=float(eX.mean()) - min(a_, c_), regret_always=c_ - min(a_, c_),
                             pr_norm=st["pr_norm"], outside=st["outside"]))
            print(f"{ctx.env} k={k} seed={seed} folds={nf} cvA={cv_A:.4f} cvC={cv_C:.4f} "
                  f"adapt={adapt} oracle={oracle_adapt} A={a_:.4f} C={c_:.4f} "
                  f"pr/k={st['pr_norm']:.3f}", flush=True)
    return ctx.env, rows


def summarize(rows):
    out = []
    for k in sorted({r["k"] for r in rows}):
        rs = [r for r in rows if r["k"] == k]
        g = lambda key: float(np.mean([r[key] for r in rs]))
        out.append(dict(k=k, n=len(rs), adapt=sum(r["adapt"] for r in rs),
                        oracle_adapt=sum(r["oracle_adapt"] for r in rs),
                        correct=sum(r["adapt"] == r["oracle_adapt"] for r in rs),
                        ant_A=g("ant_A"), ant_C=g("ant_C"), ant_chosen=g("ant_chosen"),
                        regret=g("regret"), regret_max=float(max(r["regret"] for r in rs)),
                        regret_always=g("regret_always"),
                        regret_always_max=float(max(r["regret_always"] for r in rs)),
                        pr_norm=[float(min(r["pr_norm"] for r in rs)), float(max(r["pr_norm"] for r in rs))]))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--envs", nargs="+", default=["e4", "e2", "e3"])
    p.add_argument("--k", nargs="+", type=int, default=K_GRID)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--bc", type=int, default=8)
    p.add_argument("--cv-seed", type=int, default=0)
    p.add_argument("--skip-gate", action="store_true")
    a = p.parse_args()
    if not a.skip_gate:
        g = C.ROOT / "celladapt/results/logs/review_gate_latest.json"
        if not g.exists() or not json.loads(g.read_text()).get("PASS"):
            raise SystemExit("Gate has not passed. Run: python -m review.gate")

    out = dict(eval_type="review_cv_decide", created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
               b_c=a.bc, cv_seed=a.cv_seed, sites={})
    for env in a.envs:
        name, rows = run_site(env, a)
        out["sites"][name] = dict(rows=rows, summary=summarize(rows))

    logs = C.ROOT / "celladapt/results/logs"
    tabs = C.ROOT / "celladapt/results/tables"
    figs = C.ROOT / "celladapt/results/figures"
    for d in (logs, tabs, figs):
        d.mkdir(parents=True, exist_ok=True)
    tag = "" if a.envs != ["synthetic"] else "_synthetic"
    (logs / f"review_cv_decide{tag}_latest.json").write_text(json.dumps(out, indent=1, default=float))

    L = ["# Adapt or not, decided by CV on the k collected users (no held-out data)", "",
         "Oracle = better fixed action on test per subset. Regret = NMSE above the oracle.", "",
         "| site | k | adapt (CV) | adapt (oracle) | correct | NMSE A | NMSE completion | NMSE chosen | "
         "regret mean / max | always-adapt regret mean / max | PR/k range |",
         "|---|--:|--:|--:|--:|--:|--:|--:|---|---|---|"]
    for site, v in out["sites"].items():
        for s in v["summary"]:
            L.append(f"| {site} | {s['k']} | {s['adapt']}/{s['n']} | {s['oracle_adapt']}/{s['n']} | "
                     f"{s['correct']}/{s['n']} | {s['ant_A']:.4f} | {s['ant_C']:.4f} | {s['ant_chosen']:.4f} | "
                     f"{s['regret']:.4f} / {s['regret_max']:.4f} | {s['regret_always']:.4f} / "
                     f"{s['regret_always_max']:.4f} | {s['pr_norm'][0]:.3f}–{s['pr_norm'][1]:.3f} |")
    (tabs / f"cv_decide{tag}.md").write_text("\n".join(L) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 8})
    sites = list(out["sites"])
    fig, axes = plt.subplots(1, len(sites), figsize=(2.4 * len(sites), 2.1), squeeze=False)
    for ax, site in zip(axes[0], sites):
        sm = out["sites"][site]["summary"]
        ks = [s["k"] for s in sm]
        ax.plot(ks, [s["ant_A"] for s in sm], "--", color="#2c3e50", lw=1, label="A (no adaptation)")
        ax.plot(ks, [s["ant_C"] for s in sm], "s-", color="#7f8c8d", ms=3, lw=1, label="always adapt")
        ax.plot(ks, [s["ant_chosen"] for s in sm], "o-", color="#7a1f2b", ms=3, lw=1, label="CV decision")
        for s in sm:
            ax.annotate(f"{s['adapt']}/{s['n']}", (s["k"], s["ant_chosen"]), fontsize=5,
                        textcoords="offset points", xytext=(0, 4), ha="center")
        ax.set_xscale("log", base=2)
        ax.set_title(site, fontsize=7)
        ax.set_xlabel("collected users $k$")
    axes[0][0].set_ylabel("antenna NMSE (test)")
    axes[0][0].legend(fontsize=5.5, frameon=False)
    fig.tight_layout()
    fig.savefig(figs / f"fig_cv_decide{tag}.pdf", bbox_inches="tight")
    print("wrote", logs / f"review_cv_decide{tag}_latest.json", tabs / f"cv_decide{tag}.md")


if __name__ == "__main__":
    main()
