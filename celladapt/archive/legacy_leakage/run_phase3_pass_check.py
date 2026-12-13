#!/usr/bin/env python
"""Phase 3 pass check: S0@k=1372 ≈ Cell F; W@k=1372 ≈ Cell D′.

S0 = statistics-only (refit s_fit on E4 train, keep E1 beams + E1 weights).
W  = full weight fine-tune with frozen prep (= few-shot frozen k=1372 = D′).

Usage:
  PYTHONPATH=src python scripts/run_phase3_pass_check.py
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from csixenv.baselines.pca import train_rms  # noqa: E402
from csixenv.datasets import CSIDataset  # noqa: E402
from csixenv.eval.deployment import evaluate, make_torch_codec, weights_label  # noqa: E402
from csixenv.eval.factorial import (  # noqa: E402
    CELLS,
    discover_e1_checkpoints,
    verify_v2,
)
from csixenv.eval.runner import load_checkpoint  # noqa: E402
from csixenv.fitted import DEFAULT_FIT_ID, resolve_fitted_dir  # noqa: E402

E1 = DEFAULT_FIT_ID
E4 = "e4_raymobtime"
TOL = 0.02  # within seed noise


def s_fit_from_train(root: Path, beam_fit: str) -> float:
    """RMS of beam–DCT tensors on E4 train under given beams (S0 statistic)."""
    x, _, _ = CSIDataset(root, E4, "train", fit_id=beam_fit).numpy()
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tol", type=float, default=TOL)
    args = ap.parse_args()
    root = Path(args.root).resolve()
    sys.path.insert(0, str(root / "archive" / "diagnostics"))
    from run_phase1_diagnostics_1345 import discover_dprime, load_dprime  # type: ignore

    cfg = yaml.safe_load((root / "configs/default.yaml").read_text())
    k_dct = int(cfg["transform"]["k_dct"])
    panel = tuple(cfg["system"]["panel"])
    test_idx = verify_v2(root)
    H_test = np.asarray(
        np.load(root / "data/raw" / E4 / "H.npy", mmap_mode="r")[test_idx],
        dtype=np.complex128,
    )
    S_e1 = np.load(resolve_fitted_dir(root, E1) / "beam_indices.npy")
    s_e1 = float(train_rms(root, E1))
    s_e4 = float(train_rms(root, E4))
    # S0: refit s_fit on full E4 train under E1 beams (should ≈ s_e4 / match Cell F)
    s_s0 = s_fit_from_train(root, E1)
    print(f"s_e1={s_e1:.6f}  s_e4={s_e4:.6f}  s_S0(train,E1 beams)={s_s0:.6f}", flush=True)

    # Cell F reference (E1 weights, E4 scale)
    f_means = []
    s0_means = []
    for ckpt in discover_e1_checkpoints(root, 128):
        model, meta = load_checkpoint(ckpt, args.device)
        codec = make_torch_codec(model, args.device)
        seed = int(meta.get("seed", -1))
        ev_f = evaluate(
            H_test, S_e1, s_e4, codec,
            cell="F", env=E4, ns_prep=f"{E1}+scale:{E4}",
            ns_weights=weights_label(E1, E1), seed=seed,
            k_dct=k_dct, panel=panel,
        )
        ev_s0 = evaluate(
            H_test, S_e1, s_s0, codec,
            cell="S0", env=E4, ns_prep=f"{E1}+scale:S0_k1372",
            ns_weights=weights_label(E1, E1), seed=seed,
            k_dct=k_dct, panel=panel,
        )
        f_means.append(float(np.mean(ev_f["eps_tr"])))
        s0_means.append(float(np.mean(ev_s0["eps_tr"])))
        print(
            f"  seed {seed}: F={f_means[-1]:.6f}  S0={s0_means[-1]:.6f}  "
            f"|Δ|={abs(f_means[-1]-s0_means[-1]):.2e}",
            flush=True,
        )

    # W ≈ D′
    dp_log = root / "results/logs/dprime_fewshot_frozen_k1372_latest.json"
    dp_ref = float(json.loads(dp_log.read_text())["results"]["Dp"]["nmse"]["mean"])
    w_means = []
    for ckpt in discover_dprime(root):
        model, meta = load_dprime(ckpt, args.device)
        codec = make_torch_codec(model, args.device)
        ev_w = evaluate(
            H_test, S_e1, s_e1, codec,
            cell="W", env=E4, ns_prep=E1,
            ns_weights=weights_label(E4, E1), seed=meta["seed"],
            k_dct=k_dct, panel=panel,
        )
        w_means.append(float(np.mean(ev_w["eps_tr"])))
        print(f"  Dp/W seed {meta['seed']}: {w_means[-1]:.6f}", flush=True)

    f_m, s0_m = float(np.mean(f_means)), float(np.mean(s0_means))
    w_m = float(np.mean(w_means))
    ok_s0 = abs(s0_m - f_m) <= args.tol
    ok_w = abs(w_m - dp_ref) <= args.tol
    report = {
        "eval_type": "phase3_pass_check",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "tol": args.tol,
        "s_fit": {"e1": s_e1, "e4": s_e4, "S0_from_e4_train": s_s0},
        "S0_vs_F": {
            "S0_mean": s0_m,
            "F_mean": f_m,
            "abs_delta": abs(s0_m - f_m),
            "pass": ok_s0,
        },
        "W_vs_Dp": {
            "W_mean": w_m,
            "Dp_ref_mean": dp_ref,
            "abs_delta": abs(w_m - dp_ref),
            "pass": ok_w,
        },
        "passed": ok_s0 and ok_w,
    }
    out = root / "results/logs/phase3_pass_check_latest.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"\n[S0≈F] |Δ|={report['S0_vs_F']['abs_delta']:.4f} "
        f"{'PASS' if ok_s0 else 'FAIL'}",
        flush=True,
    )
    print(
        f"[W≈D′] |Δ|={report['W_vs_Dp']['abs_delta']:.4f} "
        f"{'PASS' if ok_w else 'FAIL'}",
        flush=True,
    )
    print(f"wrote {out.relative_to(root)}", flush=True)
    if not report["passed"]:
        raise SystemExit("Phase 3 pass check FAILED")


if __name__ == "__main__":
    main()
