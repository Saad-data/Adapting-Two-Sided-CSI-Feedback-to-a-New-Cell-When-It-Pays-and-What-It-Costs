"""Persist factorial Cell B tensor: E4 beams + E1 scale namespace.

Writes data/processed/by_fit/e4_beams_e1_scale/e4_raymobtime/ with x.npy from
E4 beam forward pass. Eval divides by E1 train_rms (see factorial Cell B).

Usage:
  python scripts/preprocess_factorial_cell_b.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from csixenv.eval.factorial import CELL_B_TENSOR_FIT, E4, build_tensor_on_the_fly, verify_v2  # noqa: E402
from csixenv.eval.factorial import CELLS  # noqa: E402
from csixenv.fitted import processed_env_dir, resolve_fitted_dir  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Preprocess factorial Cell B hybrid namespace")
    ap.add_argument("--root", default=".")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    cell = CELLS["B"]
    all_idx = list(range(np.load(root / "data/raw" / E4 / "H.npy", mmap_mode="r").shape[0]))
    test_idx = verify_v2(root)

    cfg = yaml.safe_load((root / "configs/default.yaml").read_text())
    k_dct = int(cfg["transform"]["k_dct"])
    panel = tuple(cfg["system"]["panel"])

    from csixenv.transforms import forward  # noqa: E402

    H = np.load(root / "data/raw" / E4 / "H.npy", mmap_mode="r")
    beam_idx = np.load(resolve_fitted_dir(root, cell.beam_fit) / "beam_indices.npy")
    H_all = np.array(H[all_idx], dtype=np.complex128, copy=True)
    x, user_scale = forward(H_all, beam_idx, k_dct=k_dct, panel=panel)

    out_dir = processed_env_dir(root, E4, CELL_B_TENSOR_FIT)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "x.npy", x.astype(np.float32))
    np.save(out_dir / "user_scale.npy", user_scale)
    np.save(out_dir / "beam_indices.npy", beam_idx)

    e1_scale = json.loads((resolve_fitted_dir(root, "e1_umi") / "scale.json").read_text())
    meta = {
        "fit_id": CELL_B_TENSOR_FIT,
        "env_id": E4,
        "beam_fit": cell.beam_fit,
        "scale_fit_at_eval": cell.scale_fit,
        "note": "x from E4 beams; normalize with E1 train_rms at eval",
        "train_rms_reference": e1_scale.get("train_rms"),
    }
    (out_dir / "scale.json").write_text(json.dumps(meta, indent=2))
    (out_dir / "manifest.json").write_text(json.dumps(meta, indent=2))

    print(f"wrote {out_dir.relative_to(root)}  users={len(all_idx)}  test_users={len(test_idx)}")


if __name__ == "__main__":
    main()
