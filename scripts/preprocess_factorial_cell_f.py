#!/usr/bin/env python
"""Persist factorial Cell F tensor: E1 beams + E4 scale namespace (scale-only).

Writes data/processed/by_fit/e1_beams_e4_scale/e4_raymobtime/ with x.npy from
E1 beam forward pass. Eval divides by E4 train_rms (see factorial Cell F).

Usage:
  python scripts/preprocess_factorial_cell_f.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from csixenv.eval.factorial import CELL_F_TENSOR_FIT, CELLS, E4, verify_v2  # noqa: E402
from csixenv.fitted import processed_env_dir, resolve_fitted_dir  # noqa: E402
from csixenv.transforms import forward  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Preprocess factorial Cell F (scale-only)")
    ap.add_argument("--root", default=".")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    cell = CELLS["F"]
    all_idx = list(range(np.load(root / "data/raw" / E4 / "H.npy", mmap_mode="r").shape[0]))
    test_idx = verify_v2(root)

    cfg = yaml.safe_load((root / "configs/default.yaml").read_text())
    k_dct = int(cfg["transform"]["k_dct"])
    panel = tuple(cfg["system"]["panel"])

    H = np.load(root / "data/raw" / E4 / "H.npy", mmap_mode="r")
    beam_idx = np.load(resolve_fitted_dir(root, cell.beam_fit) / "beam_indices.npy")
    H_all = np.array(H[all_idx], dtype=np.complex128, copy=True)
    x, user_scale = forward(H_all, beam_idx, k_dct=k_dct, panel=panel)

    out_dir = processed_env_dir(root, E4, CELL_F_TENSOR_FIT)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "x.npy", x.astype(np.float32))
    np.save(out_dir / "user_scale.npy", np.asarray(user_scale, dtype=np.float64))
    np.save(out_dir / "beam_indices.npy", beam_idx)

    e4_scale = json.loads((resolve_fitted_dir(root, "e4_raymobtime") / "scale.json").read_text())
    meta = {
        "fit_id": CELL_F_TENSOR_FIT,
        "env_id": E4,
        "beam_fit": cell.beam_fit,
        "scale_fit_at_eval": cell.scale_fit,
        "note": "x from E1 beams; normalize with E4 train_rms at eval",
        "train_rms_reference": e4_scale.get("train_rms"),
    }
    (out_dir / "scale.json").write_text(json.dumps(meta, indent=2))
    (out_dir / "manifest.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out_dir.relative_to(root)}  users={len(all_idx)}  test_users={len(test_idx)}")


if __name__ == "__main__":
    main()
