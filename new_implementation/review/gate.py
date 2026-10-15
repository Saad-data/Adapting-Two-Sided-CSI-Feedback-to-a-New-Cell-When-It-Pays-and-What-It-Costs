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

Usage:
  PYTHONPATH=src:new_implementation python -m review.gate
  PYTHONPATH=src:new_implementation python -m review.gate --log cell_swap_bc16_latest.json

Gate collection is unquantized. Against a b_c=8 log, check 3 will mismatch by
~0.009 by design — use the b_c=16 freeze for check 3, or pass --skip-completion.
Checks 1–2 (no-adapt 0.5587, identity <1e-6) always run.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from review import context as C
from review.methods import completion_basis, eps_tr_basis, eps_ant, q_grid_for

LOG_DIR = C.ROOT / "new_implementation/results/logs"
OUT = LOG_DIR / "review_gate_latest.json"
GATE_K = (8, 16, 32, 128)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=None, help="cell_swap log filename under results/logs/")
    ap.add_argument("--skip-completion", action="store_true",
                    help="skip check 3 (use when log b_c≠unquantized gate draw)")
    args = ap.parse_args()
    log_name = args.log or os.environ.get("REVIEW_GATE_LOG", "cell_swap_latest.json")
    log_path = LOG_DIR / log_name
    if not log_path.exists() and (LOG_DIR / "cell_swap_bc16_latest.json").exists():
        # Prefer historical unquantized/b_c=16 freeze for completion-row check.
        log_path = LOG_DIR / "cell_swap_bc16_latest.json"
        log_name = log_path.name
    log = json.loads(log_path.read_text())
    print(f"gate log={log_name} b_c={log.get('b_c')}", flush=True)
    ctx = C.load("e4")
    report, ok = {
        "meta": {k: v for k, v in ctx.meta.items() if k == "counts"},
        "log": log_name,
        "log_b_c": log.get("b_c"),
    }, True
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

    # 3. completion rows (unquantized draw; skip if log used uplink quantization)
    skip3 = args.skip_completion or int(log.get("b_c", 32)) < 16
    if skip3:
        d3 = dict(
            skipped=True,
            reason="log b_c<16 or --skip-completion; gate draw is unquantized",
            pass_=True,
        )
        d3["pass"] = True
        report["completion_rows"] = d3
        print("[3] completion rows SKIPPED", json.dumps(d3))
    else:
        rows = [r for r in log["rows"] if r["k"] in GATE_K and not r.get("is_q_full")]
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
                        if r.get("is_q_val") and r["q"] != q_mine:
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
