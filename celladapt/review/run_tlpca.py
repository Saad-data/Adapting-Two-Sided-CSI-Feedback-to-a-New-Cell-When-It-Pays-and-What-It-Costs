"""Task 1: TL-PCA-P and TL-PCA-D as named baselines against completion (b_c = 8).

For every (k, subset) on the same collection subsets as Table I it fits:

  A               unadapted source codec V_s                         0 bits
  comp_qfull      completion, q = min(k, r), no held-out             k up + q vectors
  comp_qval       completion, q chosen on the held-out set           (k + n_val) up + q vectors
  target_pca      uncentered PCA of the k users, rank min(k, r)      k up + min(k, r) vectors
  tlpca_p_val     TL-PCA-P, (alpha, m) chosen on the held-out set    (k + n_val) up + full basis
  tlpca_d_val     TL-PCA-D, alpha chosen on the held-out set         (k + n_val) up + full basis
  tlpca_p_cv      TL-PCA-P, (alpha, m) by CV on the k users          k up + full basis
  tlpca_d_cv      TL-PCA-D, alpha by CV on the k users               k up + full basis

Grids follow TL-PCA (arXiv 2410.10805): alpha in {0.01, 0.1, 1, 5, 10, 50, 100, 1000},
m in {ceil(0.2r), ceil(0.5r), ceil(0.8r), r}. CV folds keep episodes whole (E4) and
use 5 random folds on IID sites. Collected and held-out rows are quantized at b_c.

Reported per method and k: antenna NMSE (user mean, averaged over subsets, as in
Table I), total bits, and paired episode-weighted differences against comp_qval
and comp_qfull with 95% episode-bootstrap intervals (as in Table I's Delta columns).

Usage (repo root, PYTHONPATH=src:celladapt):
  python -m review.run_tlpca                          # E4, k = 8 16 32 64 128
  python -m review.run_tlpca --env e2                 # optional, IID site
  python -m review.run_tlpca --env synthetic --skip-gate   # smoke test
Outputs: results/logs/review_tlpca{_env}_latest.json, review_tlpca{_env}_per_user.npz,
         results/tables/tlpca{_env}.md
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from review import context as C
from review import methods as M
from review import subspace_baselines as SB

K_GRID = [8, 16, 32, 64, 128]
SEEDS = [100, 101, 102, 103, 104]
Q_GRID = [0, 2, 4, 8, 16, 32, 64, 128]
METHODS = ["A", "comp_qfull", "comp_qval", "target_pca",
           "tlpca_p_val", "tlpca_d_val", "tlpca_p_cv", "tlpca_d_cv"]


def fit_all(ctx, Xc, Xv, groups, src, args):
    r = ctx.r
    k = len(Xc)
    out, info = {}, {}
    out["A"] = ctx.Vs
    q_full = min(k, r)
    out["comp_qfull"] = M.completion_basis(ctx.Vs, Xc, q_full)[0]
    out["target_pca"] = M.target_pca(Xc, r)
    info["q_full"] = q_full

    alphas = SB.ALPHA_GRID + ([0.0] if args.endpoints else [])
    mgrid = SB.m_grid(r)
    P = SB.TLPCA_P(ctx.Vs, Xc)
    Dm = SB.TLPCA_D(src, Xc, r)
    candP = {(a, m): P.basis(a, m) for a in alphas for m in mgrid}
    candD = {a: Dm.basis(a) for a in alphas}

    if len(Xv):
        q_val, _ = M.select_q_val(ctx.Vs, Xc, Xv, Q_GRID)
        out["comp_qval"] = M.completion_basis(ctx.Vs, Xc, q_val)[0]
        info["q_val"] = int(q_val)
        kp, _ = SB.select_heldout(candP, Xv)
        kd, _ = SB.select_heldout(candD, Xv)
        out["tlpca_p_val"], out["tlpca_d_val"] = candP[kp], candD[kd]
        info["p_val"] = dict(alpha=kp[0], m=kp[1])
        info["d_val"] = dict(alpha=kd)

    folds = SB.folds_for(groups, seed=args.cv_seed)
    cvP = SB.cv_error_grid(lambda X: SB.TLPCA_P(ctx.Vs, X), list(candP), Xc, folds)
    cvD = SB.cv_error_grid(lambda X: SB.TLPCA_D(src, X, r), [(al,) for al in candD], Xc, folds)
    kp = min(cvP, key=cvP.get)
    kd = min(cvD, key=cvD.get)[0]
    out["tlpca_p_cv"], out["tlpca_d_cv"] = candP[kp], candD[kd]
    info["p_cv"] = dict(alpha=kp[0], m=kp[1])
    info["d_cv"] = dict(alpha=kd)
    info["n_folds"] = len(folds)
    return out, info


def method_bits(name, k, info, ctx, b_c, b_w, n_val):
    D, r = ctx.D, ctx.r
    if name == "A":
        return 0
    if name == "comp_qfull":
        return SB.bits("completion", k=k, D=D, r=r, b_c=b_c, b_w=b_w, q=info["q_full"])
    if name == "comp_qval":
        return SB.bits("completion", k=k, D=D, r=r, b_c=b_c, b_w=b_w, q=info["q_val"], n_val=n_val)
    if name == "target_pca":
        return SB.bits("target_pca", k=k, D=D, r=r, b_c=b_c, b_w=b_w, q=min(k, r))
    if name.endswith("_val"):
        return SB.bits("full_basis", k=k, D=D, r=r, b_c=b_c, b_w=b_w, n_val=n_val)
    if name.endswith("_cv"):
        return SB.bits("full_basis", k=k, D=D, r=r, b_c=b_c, b_w=b_w)
    raise ValueError(name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="e4")
    p.add_argument("--k", nargs="+", type=int, default=K_GRID)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--bc", type=int, default=8)
    p.add_argument("--bw", type=int, default=16)
    p.add_argument("--B", type=int, default=2000)
    p.add_argument("--cv-seed", type=int, default=0)
    p.add_argument("--endpoints", action="store_true",
                   help="also allow alpha = 0 (pure target PCA) in the TL-PCA grids")
    p.add_argument("--skip-gate", action="store_true")
    a = p.parse_args()
    if not a.skip_gate:
        g = C.ROOT / "celladapt/results/logs/review_gate_latest.json"
        if not g.exists() or not json.loads(g.read_text()).get("PASS"):
            raise SystemExit("Gate has not passed. Run: python -m review.gate")

    ctx = C.load(a.env)
    ev = lambda V: M.eps_ant(M.eps_tr_basis(ctx.X_test, V), ctx.rho_test)
    antA = ev(ctx.Vs)
    print(f"{ctx.env}: A antenna NMSE {antA.mean():.5f} (E4 logged 0.55872); "
          f"pool {len(ctx.X_pool)}, held-out {len(ctx.X_val)}, test {len(ctx.X_test)}", flush=True)
    src = SB.SourceMoment(ctx.Xs)
    Xv = M.unit_rows(M.quantize_rows(ctx.X_val, a.bc)) if len(ctx.X_val) else ctx.X_val
    n_val = len(ctx.X_val)

    out = dict(eval_type="review_tlpca", created_at=time.strftime("%Y-%m-%dT%H:%M:%S"), env=ctx.env,
               b_c=a.bc, b_w=a.bw, alpha_grid=SB.ALPHA_GRID, m_grid=SB.m_grid(ctx.r),
               endpoints=a.endpoints, A_ant=float(antA.mean()), rows=[], per_subset=[])
    per_user = {}
    for k in [k for k in a.k if k < len(ctx.X_pool)]:
        acc = {m: [] for m in METHODS}
        bits_acc = {m: [] for m in METHODS}
        t0 = time.time()
        for seed in a.seeds:
            pos = C.draw_subset(ctx, k, seed)
            Xc = M.unit_rows(M.quantize_rows(ctx.X_pool[pos], a.bc))
            bases, info = fit_all(ctx, Xc, Xv, ctx.ep_pool[pos], src, a)
            row = dict(k=k, subset_seed=seed, **info)
            for name, V in bases.items():
                e = ev(V)
                acc[name].append(e)
                bits_acc[name].append(method_bits(name, k, info, ctx, a.bc, a.bw, n_val))
                row[f"ant_{name}"] = float(e.mean())
            out["per_subset"].append(row)
            print(f"k={k} seed={seed} " + " ".join(f"{n}={row[f'ant_{n}']:.4f}" for n in METHODS
                                                    if f"ant_{n}" in row)
                  + f" | P_val={info.get('p_val')} D_val={info.get('d_val')} "
                    f"P_cv={info['p_cv']} D_cv={info['d_cv']} folds={info['n_folds']}", flush=True)
        means = {n: np.mean(v, 0) for n, v in acc.items() if v}
        for n, e in means.items():
            per_user[f"{n}_k{k}"] = e
            row = dict(k=k, method=n, ant=float(e.mean()),
                       ant_subset_range=[float(min(x.mean() for x in acc[n])),
                                         float(max(x.mean() for x in acc[n]))],
                       bits=float(np.mean(bits_acc[n])))
            for base in ("comp_qval", "comp_qfull", "A"):
                if base in means and base != n:
                    b = M.paired_cluster_bootstrap(e - means[base], ctx.ep_test, B=a.B, seed=k)
                    row[f"d_vs_{base}"] = b["episode_weighted"]
                    row[f"d_vs_{base}_ci"] = b["episode_weighted_ci"]
            out["rows"].append(row)
        print(f"  k={k} done in {time.time() - t0:.0f}s", flush=True)

    logs = C.ROOT / "celladapt/results/logs"
    tabs = C.ROOT / "celladapt/results/tables"
    for d in (logs, tabs):
        d.mkdir(parents=True, exist_ok=True)
    tag = "" if a.env == "e4" else f"_{a.env}"
    (logs / f"review_tlpca{tag}_latest.json").write_text(json.dumps(out, indent=1, default=float))
    np.savez(logs / f"review_tlpca{tag}_per_user.npz", ep=ctx.ep_test, **per_user)

    f = lambda r, base: (f"{r[f'd_vs_{base}']:+.4f} [{r[f'd_vs_{base}_ci'][0]:+.4f}, "
                         f"{r[f'd_vs_{base}_ci'][1]:+.4f}]") if f"d_vs_{base}" in r else "–"
    L = [f"# TL-PCA vs completion ({ctx.env}, b_c={a.bc}, b_w={a.bw}); NMSE = user mean over subsets", "",
         "| k | method | antenna NMSE [subset range] | total Mbit | Δ vs comp_qval | Δ vs comp_qfull |",
         "|--:|---|---|--:|---|---|"]
    for r in out["rows"]:
        L.append(f"| {r['k']} | {r['method']} | {r['ant']:.4f} [{r['ant_subset_range'][0]:.4f}, "
                 f"{r['ant_subset_range'][1]:.4f}] | {r['bits'] / 1e6:.2f} | {f(r, 'comp_qval')} | "
                 f"{f(r, 'comp_qfull')} |")
    L += ["", "Chosen hyperparameters per subset:", ""]
    for s in out["per_subset"]:
        L.append(f"- k={s['k']} seed={s['subset_seed']}: q_val={s.get('q_val')}, P_val={s.get('p_val')}, "
                 f"D_val={s.get('d_val')}, P_cv={s['p_cv']}, D_cv={s['d_cv']}, folds={s['n_folds']}")
    (tabs / f"tlpca{tag}.md").write_text("\n".join(L) + "\n")
    print("wrote", logs / f"review_tlpca{tag}_latest.json", tabs / f"tlpca{tag}.md")


if __name__ == "__main__":
    main()
