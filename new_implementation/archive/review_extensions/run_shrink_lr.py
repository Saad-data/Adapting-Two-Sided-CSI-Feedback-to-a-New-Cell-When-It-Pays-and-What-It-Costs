"""Rank-r covariance shrinkage: the cheap version of the shrinkage baseline.

Sigma_s is replaced by its rank-r form V_s diag(lam_s) V_s^T, which the UE can
build from the codec it already holds (lam_s = source energy of each V_s
direction on E1 unit rows). The adapted basis then lies in
span(V_s) + span(X_c), so the gNB broadcasts only

  Q_perp : orthonormal basis of the collected rows outside span(V_s), k columns
  M      : (r + k) x r mixing matrix,  V_new = [V_s, Q_perp] M

Broadcast bits = k*(D*b_w) + (r+k)*r*b_w. Completion with q = k broadcasts
k*(D*b_w + log2 r), so the two protocols cost nearly the same.

This answers: does the shrinkage NMSE edge survive at completion's cost?
Writes review_shrink_lr_latest.json and prints a table with user-weighted
paired deltas against completion (q by held-out) at the same subsets.

Usage (repo root, after review.gate PASS):
  python -m review.run_shrink_lr            # k in {8,16,32,64,128,256}, b_c=8
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
from scipy.linalg import eigh

from review import context as C
from review import methods as M

Q_GRID = [0, 2, 4, 8, 16, 32, 64, 128]
ALPHAS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]


class LowRankShrinkage:
    """Top-r eigenvectors of a*Vs diag(lam) Vs^T + (1-a) Xc^T Xc / k, exactly."""

    def __init__(self, Vs: np.ndarray, Xs: np.ndarray):
        self.Vs = Vs
        self.lam = ((Xs @ Vs) ** 2).mean(0)  # source energy per direction

    def prepare(self, Xc: np.ndarray):
        r = self.Vs.shape[1]
        P = Xc - (Xc @ self.Vs) @ self.Vs.T
        Qp, Rp = np.linalg.qr(P.T)
        Qp = Qp[:, np.abs(np.diag(Rp)) > 1e-10]
        Z = np.hstack([self.Vs, Qp])  # [D, r + k']
        Cz = Xc @ Z
        St = Cz.T @ Cz / Xc.shape[0]
        Ss = np.zeros_like(St)
        Ss[np.arange(r), np.arange(r)] = self.lam
        return Z, Ss, St, Qp.shape[1]

    def basis(self, prep, a: float):
        Z, Ss, St, _ = prep
        n, r = Z.shape[1], self.Vs.shape[1]
        _, U = eigh(a * Ss + (1 - a) * St, subset_by_index=[n - r, n - 1])
        return Z @ U[:, ::-1]


def broadcast_bits_lr(k_perp: int, D: int, r: int, b_w: int) -> int:
    return k_perp * D * b_w + (r + k_perp) * r * b_w


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--k", nargs="+", type=int, default=[8, 16, 32, 64, 128, 256])
    p.add_argument("--seeds", nargs="+", type=int, default=[100, 101, 102, 103, 104])
    p.add_argument("--bc", type=int, default=8)
    p.add_argument("--bw", type=int, default=16)
    p.add_argument("--env", default="e4")
    p.add_argument("--skip-gate", action="store_true")
    a = p.parse_args()

    if not a.skip_gate and a.env == "e4":
        g = C.ROOT / "new_implementation/results/logs/review_gate_latest.json"
        if not g.exists() or not json.loads(g.read_text()).get("PASS"):
            raise SystemExit("Gate has not passed. Run: python -m review.gate")

    ctx = C.load(a.env)
    D, r, nval = ctx.D, ctx.r, len(ctx.X_val)
    lr = LowRankShrinkage(ctx.Vs, ctx.Xs)
    full = M.ShrinkageFamily(ctx.Xs, r)

    def ev(V):
        return M.eps_ant(M.eps_tr_basis(ctx.X_test, V), ctx.rho_test)

    antA = ev(ctx.Vs)

    rows, summary = [], []
    for k in a.k:
        per = {
            "completion_qval": [],
            "shrink_lr_val": [],
            "shrink_lr_oracle": [],
            "shrink_full_val": [],
        }
        for seed in a.seeds:
            t0 = time.time()
            pos = C.draw_subset(ctx, k, seed)
            Xc = M.unit_rows(M.quantize_rows(ctx.X_pool[pos], a.bc))
            Xv = M.unit_rows(M.quantize_rows(ctx.X_val, a.bc))
            kk = len(pos)

            q_val, _ = M.select_q_val(ctx.Vs, Xc, Xv, Q_GRID)
            Vc, _, _ = M.completion_basis(ctx.Vs, Xc, q_val)
            per["completion_qval"].append(ev(Vc))

            prep = lr.prepare(Xc)
            sc = {
                al: (
                    float(M.eps_tr_basis(Xv, lr.basis(prep, al)).mean()),
                    ev(lr.basis(prep, al)),
                )
                for al in ALPHAS
            }
            al_val = min(ALPHAS, key=lambda x: (sc[x][0], -x))
            al_or = min(ALPHAS, key=lambda x: (sc[x][1].mean(), -x))
            per["shrink_lr_val"].append(sc[al_val][1])
            per["shrink_lr_oracle"].append(sc[al_or][1])

            scf = {al: float(M.eps_tr_basis(Xv, full.basis(Xc, al)).mean()) for al in ALPHAS}
            alf = min(ALPHAS, key=lambda x: (scf[x], -x))
            per["shrink_full_val"].append(ev(full.basis(Xc, alf)))

            up = M.bits_collect(kk + nval, D, a.bc)
            rows.append(
                dict(
                    k=k,
                    subset_seed=seed,
                    q_val=q_val,
                    alpha_lr_val=al_val,
                    alpha_lr_oracle=al_or,
                    alpha_full_val=alf,
                    k_perp=prep[3],
                    ant=dict(
                        completion_qval=float(per["completion_qval"][-1].mean()),
                        shrink_lr_val=float(sc[al_val][1].mean()),
                        shrink_lr_oracle=float(sc[al_or][1].mean()),
                        shrink_full_val=float(per["shrink_full_val"][-1].mean()),
                    ),
                    total_bits_with_val=dict(
                        completion_qval=up + M.bits_broadcast(q_val, D, a.bw, r),
                        shrink_lr_val=up + broadcast_bits_lr(prep[3], D, r, a.bw),
                        shrink_full_val=up
                        + M.bits_broadcast(r, D, a.bw, r, with_index=False),
                        W=up + M.P_ENC * a.bw,
                    ),
                    lr_val_curve={str(x): v[0] for x, v in sc.items()},
                    secs=round(time.time() - t0, 1),
                )
            )
            print(
                f"k={k} seed={seed} q_val={q_val} a_lr={al_val} a_lr_or={al_or} a_full={alf} "
                + " ".join(f"{n}={v:.4f}" for n, v in rows[-1]["ant"].items()),
                flush=True,
            )

        avg = {m: np.mean(v, 0) for m, v in per.items()}
        ent = dict(k=k, A=float(antA.mean()))
        for m, v in avg.items():
            ent[m] = dict(
                ant=float(v.mean()),
                delta_vs_completion=(
                    M.paired_cluster_bootstrap(v - avg["completion_qval"], ctx.ep_test)
                    if m != "completion_qval"
                    else None
                ),
                delta_vs_A=M.paired_cluster_bootstrap(v - antA, ctx.ep_test),
            )
        kr = [r_ for r_ in rows if r_["k"] == k]
        ent["mean_bits_with_val"] = {
            m: float(np.mean([r_["total_bits_with_val"][m] for r_ in kr]))
            for m in kr[0]["total_bits_with_val"]
        }
        summary.append(ent)

    out = dict(
        eval_type="review_shrink_lr",
        created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        env=ctx.env,
        b_c=a.bc,
        b_w=a.bw,
        n_val=nval,
        rows=rows,
        summary=summary,
    )
    path = C.ROOT / "new_implementation/results/logs/review_shrink_lr_latest.json"
    path.write_text(json.dumps(out, indent=1, default=float))

    print(
        "\n| k | completion | shrink-r (val) | shrink-r (oracle) | shrink-full (val) | "
        "Δ shrink-r − completion [95% CI] | bits shrink-r / completion |"
    )
    print("|--:|--:|--:|--:|--:|---|--:|")
    for e in summary:
        d = e["shrink_lr_val"]["delta_vs_completion"]
        b = e["mean_bits_with_val"]
        print(
            f"| {e['k']} | {e['completion_qval']['ant']:.4f} | {e['shrink_lr_val']['ant']:.4f} | "
            f"{e['shrink_lr_oracle']['ant']:.4f} | {e['shrink_full_val']['ant']:.4f} | "
            f"{d['user_weighted']:+.4f} [{d['user_weighted_ci'][0]:+.4f}, {d['user_weighted_ci'][1]:+.4f}] | "
            f"{b['shrink_lr_val'] / b['completion_qval']:.2f} |"
        )
    print("wrote", path)


if __name__ == "__main__":
    main()
