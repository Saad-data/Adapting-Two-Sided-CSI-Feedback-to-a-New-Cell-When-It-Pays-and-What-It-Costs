#!/usr/bin/env python
"""Phase 2: optimizer × g_φ controls + Cell F re-eval + mechanism paragraph.

Conditions (r=128, E1 train):
  2.1a Adam + g_φ     — reuse nmse_aligned_r128 (or nmse_r128)
  2.1b SGD  + g_φ     — tune lr on E1 val, then 5 seeds
  2.1c Adam + no g_φ  — --linear-only
  2.1d SGD  + no g_φ  — --linear-only --optimizer sgd

Usage:
  PYTHONPATH=src python scripts/run_phase2_mechanism.py --tune-sgd
  PYTHONPATH=src python scripts/run_phase2_mechanism.py --train --seeds 42
  PYTHONPATH=src python scripts/run_phase2_mechanism.py --eval-only
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from csixenv.baselines.pca import train_rms  # noqa: E402
from csixenv.checkpoint_registry import write_sidecar  # noqa: E402
from csixenv.eval.deployment import (  # noqa: E402
    e1_span_projector,
    evaluate,
    linear_weights_from_model,
    make_torch_codec,
    off_span_fraction,
    weights_label,
)
from csixenv.eval.factorial import discover_e1_checkpoints, verify_v2  # noqa: E402
from csixenv.eval.runner import load_checkpoint  # noqa: E402
from csixenv.fitted import DEFAULT_FIT_ID, resolve_fitted_dir  # noqa: E402
from csixenv.baselines.pca import load_normalized  # noqa: E402

E1 = DEFAULT_FIT_ID
E4 = "e4_raymobtime"
SGD_LRS = (1e-1, 3e-2, 1e-2, 3e-3)


def run_train(
    root: Path,
    *,
    optimizer: str,
    linear_only: bool,
    lr: float,
    seeds: list[int],
    device: str,
    tag: str,
) -> None:
    cmd = [
        sys.executable,
        str(root / "scripts/train.py"),
        "--loss",
        "nmse",
        "--latent-dim",
        "128",
        "--optimizer",
        optimizer,
        "--lr",
        str(lr),
        "--ckpt-tag",
        tag,
        "--no-gate",
        "--device",
        device,
        "--root",
        str(root),
        "--seeds",
        *[str(s) for s in seeds],
    ]
    if linear_only:
        cmd.append("--linear-only")
    print("RUN:", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=root)


def discover_condition(root: Path, cond: str) -> list[Path]:
    ck = root / "results/checkpoints"
    if cond == "2.1a":
        # Prefer aligned; fall back to plain nmse_r128
        paths = sorted(ck.glob("nmse_aligned_r128_seed*.pt"))
        if not paths:
            paths = sorted(ck.glob("nmse_r128_seed*.pt"))
        return [p for p in paths if "linear" not in p.stem and "sgd" not in p.stem]
    if cond == "2.1b":
        return sorted(ck.glob("nmse_sgd_phase2b_r128_seed*.pt"))
    if cond == "2.1c":
        return sorted(ck.glob("nmse_linear_phase2c_r128_seed*.pt"))
    if cond == "2.1d":
        return sorted(ck.glob("nmse_linear_sgd_phase2d_r128_seed*.pt"))
    raise KeyError(cond)


def eval_condition(
    root: Path,
    cond: str,
    paths: list[Path],
    device: str,
    H_test,
    S_e1,
    s_e1,
    s_e4,
    k_dct,
    panel,
    P,
) -> dict:
    rows = []
    for p in paths:
        model, meta = load_checkpoint(p, device)
        seed = int(meta.get("seed", -1))
        codec = make_torch_codec(model, device)
        ev_a = evaluate(
            H_test, S_e1, s_e1, codec,
            cell="A", env=E4, ns_prep=E1, ns_weights=weights_label(E1, E1),
            seed=seed, k_dct=k_dct, panel=panel,
        )
        ev_f = evaluate(
            H_test, S_e1, s_e4, codec,
            cell="F", env=E4, ns_prep=f"{E1}+scale:{E4}", ns_weights=weights_label(E1, E1),
            seed=seed, k_dct=k_dct, panel=panel,
        )
        # E1 test NMSE
        from csixenv.datasets import CSIDataset

        x_e1 = CSIDataset(root, E1, "test", fit_id=E1).numpy()[0] / s_e1
        xhat = codec(x_e1.astype(np.float32))
        e1_te = float(
            np.mean(
                np.sum((x_e1 - xhat) ** 2, axis=(1, 2, 3))
                / (np.sum(x_e1**2, axis=(1, 2, 3)) + 1e-12)
            )
        )
        We, _, Wd, _ = linear_weights_from_model(model)
        rows.append(
            {
                "seed": seed,
                "checkpoint": str(p.relative_to(root)),
                "e1_test_eps_tr": e1_te,
                "e4_A_eps_tr": float(np.mean(ev_a["eps_tr"])),
                "e4_A_eps_ant": float(np.mean(ev_a["eps_ant"])),
                "e4_F_eps_tr": float(np.mean(ev_f["eps_tr"])),
                "e4_F_eps_ant": float(np.mean(ev_f["eps_ant"])),
                "off_We_T": off_span_fraction(We.T, P),
                "off_Wd": off_span_fraction(Wd, P),
                "best_val": meta.get("best_val_metric"),
            }
        )
    def agg(key):
        vals = [r[key] for r in rows]
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)}

    return {
        "condition": cond,
        "per_seed": rows,
        "e1_test_eps_tr": agg("e1_test_eps_tr"),
        "e4_A_eps_tr": agg("e4_A_eps_tr"),
        "e4_F_eps_tr": agg("e4_F_eps_tr"),
        "off_We_T": agg("off_We_T"),
        "off_Wd": agg("off_Wd"),
    }


def mechanism_paragraph(results: dict[str, dict]) -> str:
    def m(cond, key):
        return results.get(cond, {}).get(key, {}).get("mean")

    a_a, a_c = m("2.1a", "e4_A_eps_tr"), m("2.1c", "e4_A_eps_tr")
    a_b, a_d = m("2.1b", "e4_A_eps_tr"), m("2.1d", "e4_A_eps_tr")
    f_a, f_c = m("2.1a", "e4_F_eps_tr"), m("2.1c", "e4_F_eps_tr")

    lines = []
    if a_d is not None and a_d <= 1.0 and a_c is not None and a_c > 1.0:
        lines.append(
            "With the residual path removed, SGD keeps zero-shot E4 transform NMSE "
            f"at {a_d:.3f} (≤1) while Adam reaches {a_c:.3f} (>1), isolating the "
            "failure to Adam-driven drift of the linear maps outside the E1 data span."
        )
    elif a_b is not None and a_b <= 1.0 and a_a is not None and a_a > 1.0:
        lines.append(
            f"SGD with the residual path kept yields zero-shot NMSE {a_b:.3f} (≤1) "
            f"versus Adam at {a_a:.3f} (>1), showing that optimizer choice—not g_φ—"
            "creates the out-of-distribution amplification."
        )
    elif a_c is not None and a_c > 1.0 and a_a is not None and a_a > 1.0 and (
        a_d is None or a_d > 1.0
    ):
        if a_c is not None and a_a is not None and abs(a_a - a_c) < 0.02:
            lines.append(
                f"Zero-shot NMSE stays above one with g_φ removed (Adam {a_c:.3f}; "
                f"full model {a_a:.3f}), so the residual path is not required for the "
                "failure; the linear encoder/decoder alone amplify E4 energy."
            )
        else:
            lines.append(
                "All trained controls that retain Adam exceed NMSE 1 on E4, while "
                "closed-form PCA on the same tensors stays below 1, locating the "
                "mechanism in post-PCA optimization of W_e and W_d."
            )
    else:
        lines.append(
            "Phase 2 controls separate optimizer drift from residual-path effects; "
            "see results/logs/phase2_mechanism_latest.json for per-condition means."
        )

    if f_a is not None and f_c is not None and a_a is not None:
        gain_full = a_a - f_a
        gain_lin = (a_c - f_c) if a_c is not None else None
        if gain_lin is not None and gain_full > 0.05 and gain_lin < 0.02:
            lines.append(
                f"Cell F's gain over A ({gain_full:.3f}) appears only when g_φ is "
                "present, so the scale effect is mediated by the residual path on "
                "rescaled inputs."
            )
        elif gain_full > 0.05:
            lines.append(
                f"Replacing s_fit with the E4 value (Cell F) reduces zero-shot NMSE "
                f"by {gain_full:.3f} under the Adam baseline, a scale mismatch that "
                "is secondary to—but distinct from—the linear-weight failure mode."
            )

    # Keep to one paragraph
    return " ".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--tune-sgd", action="store_true", help="pick SGD lr on E1 val (seed 42)")
    ap.add_argument("--train", action="store_true", help="train missing Phase 2 conditions")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--sgd-lr", type=float, default=None)
    args = ap.parse_args()
    root = Path(args.root).resolve()
    cfg = yaml.safe_load((root / "configs/default.yaml").read_text())
    k_dct = int(cfg["transform"]["k_dct"])
    panel = tuple(cfg["system"]["panel"])

    sgd_lr = args.sgd_lr
    if args.tune_sgd:
        print("=== Tune SGD lr on E1 validation (seed 42, linear-only first) ===", flush=True)
        best_lr, best_val = None, float("inf")
        for lr in SGD_LRS:
            tag = f"sgdtune{lr:.0e}".replace("+", "").replace("-", "m")
            run_train(
                root,
                optimizer="sgd",
                linear_only=True,
                lr=lr,
                seeds=[42],
                device=args.device,
                tag=tag,
            )
            # read best_val from ckpt
            ckpts = sorted((root / "results/checkpoints").glob(f"nmse_linear_sgd_{tag}_r128_seed42.pt"))
            if not ckpts:
                continue
            import torch

            meta = torch.load(ckpts[-1], map_location="cpu", weights_only=False)
            v = float(meta["best_val_metric"])
            print(f"  lr={lr:g} best_val={v:.6f}", flush=True)
            if v < best_val:
                best_val, best_lr = v, lr
        sgd_lr = best_lr
        print(f"Selected SGD lr={sgd_lr} (val={best_val:.6f})", flush=True)
        (root / "results/logs/phase2_sgd_lr.json").write_text(
            json.dumps({"sgd_lr": sgd_lr, "best_val": best_val}, indent=2)
        )

    if sgd_lr is None:
        p = root / "results/logs/phase2_sgd_lr.json"
        if p.exists():
            sgd_lr = float(json.loads(p.read_text())["sgd_lr"])
        else:
            sgd_lr = 1e-2  # default mid-range

    if args.train:
        # 2.1c Adam linear
        if not discover_condition(root, "2.1c"):
            run_train(
                root, optimizer="adam", linear_only=True, lr=1e-3,
                seeds=args.seeds, device=args.device, tag="phase2c",
            )
        # 2.1d SGD linear
        if not discover_condition(root, "2.1d"):
            run_train(
                root, optimizer="sgd", linear_only=True, lr=sgd_lr,
                seeds=args.seeds, device=args.device, tag="phase2d",
            )
        # 2.1b SGD + g_φ
        if not discover_condition(root, "2.1b"):
            run_train(
                root, optimizer="sgd", linear_only=False, lr=sgd_lr,
                seeds=args.seeds, device=args.device, tag="phase2b",
            )

    # Evaluate whatever exists
    test_idx = verify_v2(root)
    H_test = np.asarray(
        np.load(root / "data/raw" / E4 / "H.npy", mmap_mode="r")[test_idx],
        dtype=np.complex128,
    )
    S_e1 = np.load(resolve_fitted_dir(root, E1) / "beam_indices.npy")
    s_e1 = float(train_rms(root, E1))
    s_e4 = float(train_rms(root, E4))
    X_e1 = load_normalized(root, E1, "train", fit_id=E1)
    P, keep, _ = e1_span_projector(X_e1)

    results = {}
    for cond in ("2.1a", "2.1b", "2.1c", "2.1d"):
        paths = discover_condition(root, cond)
        print(f"=== Eval {cond}: {len(paths)} checkpoints ===", flush=True)
        if not paths:
            results[cond] = {"condition": cond, "missing": True}
            continue
        results[cond] = eval_condition(
            root, cond, paths, args.device, H_test, S_e1, s_e1, s_e4, k_dct, panel, P
        )
        r = results[cond]
        print(
            f"  E1={r['e1_test_eps_tr']['mean']:.4f}  "
            f"A={r['e4_A_eps_tr']['mean']:.4f}  F={r['e4_F_eps_tr']['mean']:.4f}  "
            f"offWe={r['off_We_T']['mean']:.4f}",
            flush=True,
        )

    para = mechanism_paragraph(results)
    report = {
        "eval_type": "phase2_mechanism",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sgd_lr": sgd_lr,
        "e1_span_keep": keep,
        "results": results,
        "mechanism_paragraph": para,
    }
    out = root / "results/logs/phase2_mechanism_latest.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    (root / "docs/phase2_mechanism_paragraph.md").write_text(
        "# Phase 2 mechanism paragraph\n\n" + para + "\n"
    )
    print(f"\nwrote {out.relative_to(root)}", flush=True)
    print("\nMECHANISM:\n" + para, flush=True)


if __name__ == "__main__":
    main()
