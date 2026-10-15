"""Rank-r shrinkage with the weight set from the collected channels alone.

Closes the remaining gap in the comparison: shrinkage needed the 88 held-out
users to choose alpha. Here alpha is the Ledoit-Wolf / Schafer-Strimmer
intensity for shrinking the sample second moment S toward a fixed target T:

    alpha* = sum_ij Var(s_ij) / ||S - T||_F^2 ,  clipped to [0, 1]

with Var(s_ij) estimated from the k collected rows, and T the rank-r source
second moment V_s diag(lam_s) V_s^T, which the UE can rebuild from the codec it
holds. Everything is computed from the k x k Gram matrix, never a D x D one:

    sum_u ||x_u x_u^T - S||_F^2 = sum_u G_uu^2 - (1/k) sum_uv G_uv^2
    ||S||_F^2  = (1/k^2) sum_uv G_uv^2
    tr(S T)    = (1/k) sum_u sum_j lam_j (v_j^T x_u)^2
    ||T||_F^2  = sum_j lam_j^2

Two target scalings, both declared in advance and both reported:
  'raw'   : T as above (trace = source energy captured by V_s, below 1)
  'trace' : T rescaled to trace(S) = 1, so alpha only trades shape

Compared at the same subsets with: completion q by spike rule (no held-out),
completion q by held-out, rank-r shrinkage alpha by held-out. On E2/E3 there
is no held-out set; alpha near 1 there means "do not adapt", which tests
whether the weight also answers the when-to-adapt question.

Usage (repo root, after review.gate PASS):
  python -m review.run_shrink_lw                    # E4, b_c = 8
  python -m review.run_shrink_lw --env e2 --k 32 128 350
  python -m review.run_shrink_lw --env e3 --k 32 128 350
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from review import context as C
from review import methods as M
from review.run_shrink_lr import LowRankShrinkage, broadcast_bits_lr, ALPHAS

Q_GRID = [0, 2, 4, 8, 16, 32, 64, 128]


def lw_alpha(Xc: np.ndarray, Vs: np.ndarray, lam: np.ndarray, scaling: str) -> dict:
    """Shrinkage weight on the source target, from the collected rows only."""
    k = Xc.shape[0]
    G = Xc @ Xc.T
    G2 = G ** 2
    sum_g2 = G2.sum()
    num = (np.sum(np.diag(G) ** 2) - sum_g2 / k) / (k * (k - 1))
    S_f2 = sum_g2 / k ** 2
    P2 = (Xc @ Vs) ** 2
    if scaling == "raw":
        c = 1.0
    elif scaling == "trace":
        c = float(np.trace(G) / k) / float(lam.sum())
    else:
        raise ValueError(scaling)
    tr_ST = c * float((P2 @ lam).sum() / k)
    T_f2 = c ** 2 * float((lam ** 2).sum())
    den = S_f2 - 2.0 * tr_ST + T_f2
    a = float(np.clip(num / den, 0.0, 1.0)) if den > 0 else 1.0
    return dict(alpha=a, num=float(num), den=float(den), target_scale=c)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="e4")
    p.add_argument("--k", nargs="+", type=int, default=[8, 16, 32, 64, 128, 256])
    p.add_argument("--seeds", nargs="+", type=int, default=[100, 101, 102, 103, 104])
    p.add_argument("--bc", type=int, default=8)
    p.add_argument("--bw", type=int, default=16)
    a = p.parse_args()

    ctx = C.load(a.env)
    D, r, nval = ctx.D, ctx.r, len(ctx.X_val)
    lr = LowRankShrinkage(ctx.Vs, ctx.Xs)
    ev = lambda V: M.eps_ant(M.eps_tr_basis(ctx.X_test, V), ctx.rho_test)
    antA = ev(ctx.Vs)
    n_pool = len(ctx.X_pool)

    rows, summary = [], []
    for k in [k for k in a.k if k <= n_pool]:
        per = {}
        for seed in (a.seeds[:1] if k >= n_pool else a.seeds):
            t0 = time.time()
            pos = C.draw_subset(ctx, k, seed)
            kk = len(pos)
            Xc = M.unit_rows(M.quantize_rows(ctx.X_pool[pos], a.bc))
            Xv = M.unit_rows(M.quantize_rows(ctx.X_val, a.bc)) if nval else ctx.X_val
            prep = lr.prepare(Xc)
            up0 = M.bits_collect(kk, D, a.bc)
            upv = M.bits_collect(kk + nval, D, a.bc)
            res = {}

            def put(name, V, bits, extra=None):
                e = ev(V)
                per.setdefault(name, []).append(e)
                res[name] = dict(ant=float(e.mean()), total_bits=int(bits), **(extra or {}))

            for sc in ("raw", "trace"):
                lw = lw_alpha(Xc, ctx.Vs, lr.lam, sc)
                put(f"shrink_lr_lw_{sc}", lr.basis(prep, lw["alpha"]),
                    up0 + broadcast_bits_lr(prep[3], D, r, a.bw), lw)

            q_rule, diag = M.spike_rule(Xc, ctx.Vs, Q_GRID)
            put("completion_qrule", M.completion_basis(ctx.Vs, Xc, q_rule)[0],
                up0 + M.bits_broadcast(q_rule, D, a.bw, r), dict(q=q_rule))

            if nval:
                q_val, _ = M.select_q_val(ctx.Vs, Xc, Xv, Q_GRID)
                put("completion_qval", M.completion_basis(ctx.Vs, Xc, q_val)[0],
                    upv + M.bits_broadcast(q_val, D, a.bw, r), dict(q=q_val))
                sc_val = {al: float(M.eps_tr_basis(Xv, lr.basis(prep, al)).mean()) for al in ALPHAS}
                al_val = min(ALPHAS, key=lambda x: (sc_val[x], -x))
                put("shrink_lr_val", lr.basis(prep, al_val),
                    upv + broadcast_bits_lr(prep[3], D, r, a.bw), dict(alpha=al_val))

            # oracle alpha on test, to show how far the data-only weight is from the best
            te = {al: ev(lr.basis(prep, al)).mean() for al in ALPHAS}
            al_or = min(ALPHAS, key=lambda x: (te[x], -x))
            put("shrink_lr_oracle", lr.basis(prep, al_or), 0, dict(alpha=al_or))

            rows.append(dict(k=k, subset_seed=seed, methods=res, secs=round(time.time() - t0, 1)))
            print(f"k={k} seed={seed} "
                  f"a_lw_raw={res['shrink_lr_lw_raw']['alpha']:.3f} "
                  f"a_lw_tr={res['shrink_lr_lw_trace']['alpha']:.3f} "
                  + " ".join(f"{n}={v['ant']:.4f}" for n, v in res.items()), flush=True)

        avg = {m: np.mean(v, 0) for m, v in per.items()}
        ref = "completion_qrule"
        ent = dict(k=k, A=float(antA.mean()))
        for m, v in avg.items():
            kr = [r_["methods"][m] for r_ in rows if r_["k"] == k]
            ent[m] = dict(ant=float(v.mean()),
                          mean_total_bits=float(np.mean([x["total_bits"] for x in kr])),
                          alphas=[x.get("alpha") for x in kr if "alpha" in x] or None,
                          qs=[x.get("q") for x in kr if "q" in x] or None,
                          delta_vs_A=M.paired_cluster_bootstrap(v - antA, ctx.ep_test),
                          delta_vs_completion_qrule=(M.paired_cluster_bootstrap(
                              v - avg[ref], ctx.ep_test) if m != ref else None))
        summary.append(ent)

    out = dict(eval_type="review_shrink_lw", created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
               env=ctx.env, b_c=a.bc, b_w=a.bw, n_val=nval, rows=rows, summary=summary)
    tag = "" if a.env == "e4" else f"_{a.env}"
    path = C.ROOT / f"new_implementation/results/logs/review_shrink_lw{tag}_latest.json"
    path.write_text(json.dumps(out, indent=1, default=float))

    cols = [m for m in ("completion_qrule", "completion_qval", "shrink_lr_lw_raw",
                        "shrink_lr_lw_trace", "shrink_lr_val", "shrink_lr_oracle")
            if m in summary[0]]
    print(f"\n{ctx.env}  A = {antA.mean():.4f}")
    print("| k | " + " | ".join(cols) + " | α LW raw | α LW trace | Δ LW-trace − rule [CI] | Δ LW-raw − rule [CI] |")
    print("|--:|" + "--:|" * len(cols) + "--:|--:|---|---|")
    for e in summary:
        f = lambda m: (f"{np.mean(e[m]['alphas']):.2f}" if e[m]["alphas"] else "–")
        d = lambda m: (f"{e[m]['delta_vs_completion_qrule']['user_weighted']:+.4f} "
                       f"[{e[m]['delta_vs_completion_qrule']['user_weighted_ci'][0]:+.4f}, "
                       f"{e[m]['delta_vs_completion_qrule']['user_weighted_ci'][1]:+.4f}]")
        print(f"| {e['k']} | " + " | ".join(f"{e[m]['ant']:.4f}" for m in cols)
              + f" | {f('shrink_lr_lw_raw')} | {f('shrink_lr_lw_trace')} | "
              f"{d('shrink_lr_lw_trace')} | {d('shrink_lr_lw_raw')} |")
    print("bits (mean):", {m: round(summary[0][m]["mean_total_bits"]) for m in cols})
    print("wrote", path)


if __name__ == "__main__":
    main()
