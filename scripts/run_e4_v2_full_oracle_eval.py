"""Full E4 oracle eval: E4-trained checkpoints on E4 v2 test (E4 transform).

Usage:
  python scripts/run_e4_v2_full_oracle_eval.py
  python scripts/run_e4_v2_full_oracle_eval.py --checkpoints results/checkpoints/nmse_e4_raymobtime_r128_seed42.pt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from csixenv.git_guard import DirtyTreeError, assert_clean_git  # noqa: E402

from csixenv import manifest  # noqa: E402
from csixenv.baselines.pca import train_rms  # noqa: E402
from csixenv.datasets import CSIDataset  # noqa: E402
from csixenv.eval.compressibility import (  # noqa: E402
    METRIC_DEFINITIONS,
    linear_nmse_baseline_by_r,
    mse_pca_reference_nmse,
    rho_summary,
    user_power_cv,
)
from csixenv.eval.runner import load_checkpoint  # noqa: E402
from csixenv.fitted import BY_FIT_DIRNAME, processed_env_dir  # noqa: E402
from csixenv.models.losses import nmse_loss  # noqa: E402

EVAL_ENV = "e4_raymobtime"
FIT_ID = EVAL_ENV
SUBSET = "test"
RS = (32, 64, 128, 256)


class _NormalizedSet(torch.utils.data.Dataset):
    def __init__(self, base: CSIDataset, rms: float):
        self.base = base
        self.rms = rms

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, user = self.base[idx]
        return x / self.rms, user


def manifest_sha256(root: Path, env_id: str) -> str:
    path = root / "data/manifests" / f"{env_id}_manifest.json"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_preconditions(root: Path) -> dict:
    manifest.verify(root, EVAL_ENV)
    eval_m = manifest.load(root, EVAL_ENV)
    if eval_m.get("protocol_version") != "v2":
        raise SystemExit(f"{EVAL_ENV} manifest must be v2")
    test_idx = manifest.subset_indices(eval_m, SUBSET)
    if not test_idx:
        raise SystemExit(f"{EVAL_ENV} {SUBSET} split is empty")
    proc_dir = processed_env_dir(root, EVAL_ENV, FIT_ID)
    if not (proc_dir / "x.npy").exists():
        raise SystemExit(f"missing oracle transform: {proc_dir}")
    CSIDataset(root, EVAL_ENV, SUBSET, fit_id=FIT_ID)
    ns = f"data/processed/{BY_FIT_DIRNAME}/{FIT_ID}/{EVAL_ENV}"
    return {
        "eval_env": EVAL_ENV,
        "fit_id": FIT_ID,
        "subset": SUBSET,
        "num_users": len(test_idx),
        "transform_namespace": ns,
        "eval_manifest_sha256": manifest_sha256(root, EVAL_ENV),
        "eval_protocol_version": eval_m.get("protocol_version"),
    }


def eval_transform_nmse(model, loader, device: str) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for batch in loader:
            x = batch[0].to(device)
            x_hat, _ = model(x)
            losses.append(float(nmse_loss(x_hat, x)))
    return float(np.mean(losses))


def parse_ckpt(path: Path) -> tuple[int, int]:
    m = re.match(r"nmse_e4_raymobtime_r(\d+)_seed(\d+)", path.stem)
    if not m:
        raise ValueError(f"unexpected checkpoint: {path.name}")
    return int(m.group(1)), int(m.group(2))


def discover_oracle_checkpoints(root: Path) -> list[Path]:
    paths = sorted((root / "results/checkpoints").glob("nmse_e4_raymobtime_r*_seed*.pt"))
    paths = [p for p in paths if "_linear_" not in p.stem]
    if not paths:
        raise FileNotFoundError("no nmse_e4_raymobtime_r*_seed*.pt checkpoints")
    return paths


def aggregate(vals: list[float]) -> dict:
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)}


def load_transfer_baselines(root: Path) -> dict:
    out = {}
    for pat, key in (
        ("e4_v2_zeroshot_*.json", "zeroshot"),
        ("e4_v2_cell_C_target_preproc_*.json", "cell_C"),
        ("e4_v2_beam_only_oracle_*.json", "cell_C"),
    ):
        logs = sorted((root / "results/logs").glob(pat))
        if logs:
            out[key] = json.loads(logs[-1].read_text())
    return out


def main() -> None:
    try:
        assert_clean_git(Path(__file__).resolve().parents[1])
    except DirtyTreeError as exc:
        raise SystemExit(str(exc)) from exc
    ap = argparse.ArgumentParser(description="E4 v2 full oracle eval (E4 weights, E4 transform)")
    ap.add_argument("--root", default=".")
    ap.add_argument("--checkpoints", nargs="*", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(args.root).resolve()
    meta = verify_preconditions(root)
    rms = train_rms(root, FIT_ID)
    ckpts = [Path(p).resolve() for p in args.checkpoints] if args.checkpoints else discover_oracle_checkpoints(root)
    baselines = load_transfer_baselines(root)

    mse_pca_by_r = {
        r: mse_pca_reference_nmse(root, EVAL_ENV, SUBSET, r, fit_id=FIT_ID, rms=rms)
        for r in RS
    }
    linear_by_r = linear_nmse_baseline_by_r(
        root, EVAL_ENV, SUBSET, FIT_ID, RS, device=args.device
    )
    power_cv = user_power_cv(root, EVAL_ENV, SUBSET, fit_id=FIT_ID)

    rows: list[dict] = []
    for i, ckpt_path in enumerate(ckpts, 1):
        r, seed = parse_ckpt(ckpt_path)
        model, ckpt_meta = load_checkpoint(ckpt_path, args.device)
        if ckpt_meta.get("fit_id") not in (FIT_ID,):
            raise SystemExit(f"{ckpt_path.name}: expected fit_id={FIT_ID}")

        ds = _NormalizedSet(CSIDataset(root, EVAL_ENV, SUBSET, fit_id=FIT_ID), rms)
        loader = DataLoader(ds, batch_size=64, shuffle=False)
        t_nmse = eval_transform_nmse(model, loader, args.device)

        mse_ref = mse_pca_by_r[r]
        lin_mean = linear_by_r[r]["mean"]
        rhos = rho_summary(t_nmse, lin_mean, mse_ref)
        row = {
            "checkpoint": str(ckpt_path.relative_to(root)),
            "eval_env": EVAL_ENV,
            "fit_id": FIT_ID,
            "subset": SUBSET,
            "r": r,
            "seed": seed,
            "transform_nmse": t_nmse,
            "mse_pca_reference_nmse": mse_ref,
            "linear_nmse_ae": lin_mean,
            "rho_nmse": rhos["rho_nmse"],
            "rho_mse_ref": rhos["rho_mse_ref"],
            "best_epoch": int(ckpt_meta.get("best_epoch", 0)),
            "mse_pca_val_nmse": float(ckpt_meta.get("pca_val_nmse", 0)),
            "eval_manifest_sha256": meta["eval_manifest_sha256"],
        }
        rows.append(row)
        rho_nm = f"{rhos['rho_nmse']:.4f}" if rhos["rho_nmse"] is not None else "n/a"
        print(
            f"[{i}/{len(ckpts)}] {ckpt_path.name}  test={t_nmse:.4f}  "
            f"MSE-PCA ref={mse_ref:.4f}  linear={lin_mean:.4f}  rho_NMSE={rho_nm}",
            flush=True,
        )

    by_r: dict[str, dict] = {}
    for r in RS:
        r_rows = [x for x in rows if x["r"] == r]
        ae = aggregate([x["transform_nmse"] for x in r_rows])
        lin = linear_by_r[r]
        mse_ref = mse_pca_by_r[r]
        rhos = rho_summary(ae["mean"], lin["mean"], mse_ref)
        by_r[str(r)] = {
            "mse_pca_reference_nmse": mse_ref,
            "mse_pca_note": METRIC_DEFINITIONS["mse_pca_reference_nmse"],
            "linear_nmse_ae": lin,
            "conv_ae_test_nmse": ae,
            "rho_nmse": rhos["rho_nmse"],
            "rho_mse_ref": rhos["rho_mse_ref"],
            "conv_tracks_linear": (
                abs(rhos["rho_nmse"] - 1.0) < 0.02 if rhos["rho_nmse"] is not None else None
            ),
        }

    report = {
        "eval_type": "e4_v2_full_oracle",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "metric_definitions": METRIC_DEFINITIONS,
        "protocol": meta,
        "user_power_cv": power_cv,
        "ae_vs_baselines": by_r,
        "transfer_ladder_r128": _ladder_r128(rows, baselines, mse_pca_by_r),
        "rows": rows,
    }

    log_dir = root / "results/logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    out = (
        Path(args.out)
        if args.out
        else log_dir / f"e4_v2_full_oracle_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    )
    out.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out.relative_to(root)}")
    print(f"\nuser-power CV (E4 oracle transform): {power_cv['cv']:.3f}")
    print("\nE4 oracle — ρ_NMSE = conv AE / linear-NMSE-AE  (does deep help?)")
    print("MSE-PCA column is Frobenius-optimal PCA scored with NMSE (reference only)\n")
    for r in RS:
        b = by_r[str(r)]
        lin_m = b["linear_nmse_ae"]["mean"]
        lin_s = f"{lin_m:.4f}" if lin_m is not None else "n/a"
        rho_nm = b["rho_nmse"]
        rho_nm_s = f"{rho_nm:.4f}" if rho_nm is not None else "n/a"
        rho_mr = b["rho_mse_ref"]
        rho_mr_s = f"{rho_mr:.4f}" if rho_mr is not None else "n/a"
        print(
            f"  r={r}: conv={b['conv_ae_test_nmse']['mean']:.4f}  "
            f"linear={lin_s}  rho_NMSE={rho_nm_s}  "
            f"MSE-PCA ref={b['mse_pca_reference_nmse']:.4f}  rho_MSE_ref={rho_mr_s}"
        )


def _ladder_r128(rows, baselines, mse_pca_by_r):
    r = 128
    ae_mean = float(np.mean([x["transform_nmse"] for x in rows if x["r"] == r]))
    out = {
        "mse_pca_reference_nmse": mse_pca_by_r.get(r),
        "full_oracle_conv_ae": ae_mean,
    }
    if "zeroshot" in baselines:
        out["zeroshot_ae"] = baselines["zeroshot"]["by_r"][str(r)]["nmse"]["mean"]
    if "cell_C" in baselines:
        out["cell_C_target_preproc_ae"] = baselines["cell_C"]["by_r"][str(r)]["nmse"]["mean"]
    return out


if __name__ == "__main__":
    main()
