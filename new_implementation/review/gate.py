"""Reproduction gate: run this first, on E4.

Checks that the review context reproduces the frozen numbers in
new_implementation/results/logs/cell_swap_latest.json before any new
experiment is trusted:

  1. no-adaptation transform / antenna NMSE (tol 1e-5)
  2. the antenna identity shortcut against deployment.evaluate (tol 1e-6)
  3. every logged completion row (k, seed, q): val transform NMSE and test
     antenna NMSE (tol 1e-3), and the logged q_val per (k, seed)

A failure in 1 means V_s is fitted differently (try REVIEW_SOURCE_FIT=raw).
A failure only in 3 means the subset draw differs from adapt/: set
context.DRAW_FN to your own draw function and rerun.

Usage:  PYTHONPATH=src:new_implementation:. python -m review.gate
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from review import context as C
from review.methods import completion_basis, eps_tr_basis, eps_ant, q_grid_for

LOG = C.ROOT / "new_implementation/results/logs/cell_swap_latest.json"
OUT = C.ROOT / "new_implementation/results/logs/review_gate_latest.json"
GATE_K = (8, 16, 32, 128)


def main() -> int:
    log = json.loads(LOG.read_text())
    ctx = C.load("e4")
    report, ok = {"meta": {k: v for k, v in ctx.meta.items() if k == "counts"}}, True

    # 1. no-adaptation
    tr = eps_tr_basis(ctx.X_test, ctx.Vs)
    ant = eps_ant(tr, ctx.rho_test)
    want = log["no_adapt"]
    d1 = dict(tr=float(tr.mean()), tr_logged=want["transform_nmse"],
              ant=float(ant.mean()), ant_logged=want["antenna_nmse"],
              rho=float(ctx.rho_test.mean()), rho_logged=want["rho_mean"])
    d1["pass"] = bool(abs(d1["tr"] - d1["tr_logged"]) < 1e-5
                      and abs(d1["ant"] - d1["ant_logged"]) < 1e-5)
    report["no_adapt"] = d1
    ok &= d1["pass"]
    print("[1] no-adapt", json.dumps(d1))

    # 2. identity shortcut vs the parent evaluator
    from csixenv.eval.deployment import evaluate
    from csixenv.baselines.pca import train_rms
    Hte = np.load(C.ROOT / "data/raw/e4_raymobtime/H.npy", mmap_mode="r")[ctx.meta["test_ids"]]
    V = ctx.Vs

    def codec(x):
        f = x.reshape(len(x), -1)
        return ((f @ V) @ V.T).reshape(x.shape)

    ev = evaluate(np.asarray(Hte), ctx.meta["S"], train_rms(C.ROOT, "e1_umi"), codec,
                  cell="review_gate", env="e4_raymobtime", ns_prep="e1_umi",
                  ns_weights="Vs|P_e1_umi", seed=0)
    gap = float(np.max(np.abs(np.asarray(ev["eps_ant"]) - ant)))
    report["identity_vs_evaluate"] = dict(max_abs_gap=gap, pass_=gap < 1e-6)
    ok &= gap < 1e-6
    print("[2] identity vs deployment.evaluate: max gap", gap)

    # 3. completion rows
    rows = [r for r in log["rows"] if r["k"] in GATE_K]
    worst_val, worst_ant, qmiss, checked = 0.0, 0.0, [], 0
    for k in GATE_K:
        for seed in log["subset_seeds"]:
            pos = C.draw_subset(ctx, k, seed)
            Xc = ctx.X_pool[pos]
            mine = {}
            for q in q_grid_for(k, ctx.r, log["q_grid"]):
                Vq, _, _ = completion_basis(ctx.Vs, Xc, q)
                mine[q] = (float(eps_tr_basis(ctx.X_val, Vq).mean()),
                           float(eps_ant(eps_tr_basis(ctx.X_test, Vq), ctx.rho_test).mean()))
            q_mine = min(mine, key=lambda q: (mine[q][0], q))
            for r in rows:
                if r["k"] == k and r["subset_seed"] == seed and r["q"] in mine:
                    worst_val = max(worst_val, abs(mine[r["q"]][0] - r["val_transform_nmse"]))
                    worst_ant = max(worst_ant, abs(mine[r["q"]][1] - r["test_antenna_nmse"]))
                    checked += 1
                    if r["is_q_val"] and r["q"] != q_mine:
                        qmiss.append((k, seed, r["q"], q_mine))
    d3 = dict(rows_checked=checked, worst_val_gap=worst_val, worst_ant_gap=worst_ant,
              q_val_mismatches=qmiss)
    d3["pass"] = bool(checked > 0 and worst_val < 1e-3 and worst_ant < 1e-3 and not qmiss)
    report["completion_rows"] = d3
    ok &= d3["pass"]
    print("[3] completion rows", json.dumps(d3))

    report["PASS"] = bool(ok)
    OUT.write_text(json.dumps(report, indent=2))
    print("GATE", "PASS" if ok else "FAIL", "->", OUT)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
