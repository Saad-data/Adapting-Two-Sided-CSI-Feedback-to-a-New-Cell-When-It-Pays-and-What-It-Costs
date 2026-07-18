#!/usr/bin/env python
"""Antenna-domain NMSE for factorial cells (co-primary metric).

For each cell: forward with cell beams → / scale_fit train_rms → AE → * rms →
inverse with the same beams and per-user scale → NMSE vs raw H on the test pool.

Usage:
  python scripts/run_factorial_antenna_nmse.py --ranks 32 64 128 256
  python scripts/run_factorial_antenna_nmse.py --cells A B F C D E --ranks 128
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from csixenv.git_guard import DirtyTreeError, assert_clean_git  # noqa: E402
from csixenv.baselines.pca import train_rms  # noqa: E402
from csixenv.eval.bootstrap import bootstrap_block_mean_ci, test_episode_ids  # noqa: E402
from csixenv.eval.factorial import (  # noqa: E402
    CELL_ORDER,
    CELLS,
    EVAL_ENV,
    SUBSET,
    discover_e1_checkpoints,
    discover_e4_checkpoints,
    parse_seed,
    verify_v2,
)
from csixenv.eval.runner import load_checkpoint as _load_ckpt  # noqa: E402
from csixenv.fitted import resolve_fitted_dir  # noqa: E402
from csixenv.transforms import antenna_nmse, forward, inverse  # noqa: E402


def _eval_antenna_cell(
    root: Path,
    cell_key: str,
    r: int,
    test_idx: list[int],
    H_test: np.ndarray,
    device: str,
    *,
    bootstrap: bool,
) -> dict:
    cell = CELLS[cell_key]
    cfg = yaml.safe_load((root / "configs/default.yaml").read_text())
    k_dct = int(cfg["transform"]["k_dct"])
    panel = tuple(cfg["system"]["panel"])
    nsc = int(cfg["system"]["nsc"])

    beam_idx = np.load(resolve_fitted_dir(root, cell.beam_fit) / "beam_indices.npy")
    rms = train_rms(root, cell.scale_fit)
    x, user_scale = forward(H_test, beam_idx, k_dct=k_dct, panel=panel)
    x_norm = (x.astype(np.float32) / rms).astype(np.float32)

    ckpts = (
        discover_e4_checkpoints(root, r)
        if cell.checkpoint == "e4"
        else discover_e1_checkpoints(root, r)
    )
    per_seed: list[dict] = []
    per_user_by_seed: list[np.ndarray] = []
    for ckpt in ckpts:
        model, meta = _load_ckpt(ckpt, device)
        model.eval()
        # transform recon then inverse
        with torch.no_grad():
            chunks = []
            bs = 64
            for i in range(0, len(x_norm), bs):
                xb = torch.from_numpy(x_norm[i : i + bs]).to(device)
                xh, _ = model(xb)
                chunks.append(xh.detach().cpu().numpy())
            x_hat = np.concatenate(chunks, axis=0) * rms
        H_hat = inverse(
            x_hat.astype(np.float64),
            beam_idx,
            nsc=nsc,
            panel=panel,
            scale=user_scale.astype(np.float64),
        )
        pu = antenna_nmse(H_test, H_hat)
        per_user_by_seed.append(pu.astype(np.float64))
        per_seed.append(
            {
                "seed": parse_seed(ckpt),
                "checkpoint": str(ckpt.relative_to(root)),
                "antenna_nmse": float(pu.mean()),
            }
        )
    vals = [row["antenna_nmse"] for row in per_seed]
    out = {
        "cell": cell.key,
        "label": cell.label,
        "beam_fit": cell.beam_fit,
        "scale_fit": cell.scale_fit,
        "weight_fit": cell.weight_fit,
        "antenna_nmse": {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "n": len(vals),
        },
        "per_seed": per_seed,
    }
    per_user_mean = np.mean(np.stack(per_user_by_seed, axis=0), axis=0)
    out["per_user_antenna_nmse"] = per_user_mean.tolist()
    if bootstrap:
        ep = test_episode_ids(root, EVAL_ENV, test_idx)
        out["antenna_nmse"]["bootstrap_95ci"] = bootstrap_block_mean_ci(
            per_user_mean, ep, seed=0
        )
    return out


def main() -> None:
    try:
        assert_clean_git(Path(__file__).resolve().parents[1])
    except DirtyTreeError as exc:
        raise SystemExit(str(exc)) from exc

    ap = argparse.ArgumentParser(description="Factorial antenna-domain NMSE")
    ap.add_argument("--root", default=".")
    ap.add_argument("--ranks", nargs="*", type=int, default=[32, 64, 128, 256])
    ap.add_argument("--cells", nargs="*", default=list(CELL_ORDER))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bootstrap", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    test_idx = verify_v2(root)
    H = np.load(root / "data/raw" / EVAL_ENV / "H.npy", mmap_mode="r")
    H_test = np.array(H[test_idx], dtype=np.complex128, copy=True)

    for r in args.ranks:
        print(f"\n=== antenna NMSE r={r} users={len(test_idx)} ===")
        results = {}
        for key in args.cells:
            key = key.upper()
            row = _eval_antenna_cell(
                root, key, r, test_idx, H_test, args.device, bootstrap=args.bootstrap
            )
            results[key] = row
            ci = row["antenna_nmse"].get("bootstrap_95ci")
            cis = f" [{ci['lo']:.4f},{ci['hi']:.4f}]" if ci else ""
            print(
                f"  {key}: {row['antenna_nmse']['mean']:.4f} ± "
                f"{row['antenna_nmse']['std']:.4f}{cis}"
            )
        report = {
            "eval_type": "e4_v2_factorial_antenna_nmse",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "protocol": {
                "env": EVAL_ENV,
                "subset": SUBSET,
                "num_test_users": len(test_idx),
                "r": r,
                "metric": "antenna_nmse",
            },
            "results": results,
        }
        log_dir = root / "results/logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out = log_dir / f"e4_v2_factorial_antenna_r{r}_{stamp}.json"
        latest = log_dir / f"e4_v2_factorial_antenna_r{r}_latest.json"
        text = json.dumps(report, indent=2)
        out.write_text(text)
        latest.write_text(text)
        print(f"wrote {latest.relative_to(root)}")


if __name__ == "__main__":
    main()
