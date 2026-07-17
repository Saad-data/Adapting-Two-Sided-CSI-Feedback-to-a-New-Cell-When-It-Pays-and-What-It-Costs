#!/usr/bin/env python
"""Fit PCA twice on the same train matrix; require identical artifact hashes."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from csixenv.baselines.pca import fit_pca, save_pca, train_rms  # noqa: E402
from csixenv.fitted import (  # noqa: E402
    DEFAULT_FIT_ID,
    processed_env_dir,
    resolve_fitted_dir,
    sha256_file,
)
from csixenv.runtime import pin_blas_threads  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--fit-id", default=DEFAULT_FIT_ID)
    ap.add_argument("--ranks", nargs="*", type=int, default=[32, 64, 128, 256])
    args = ap.parse_args()
    pin_blas_threads(1)

    root = Path(args.root).resolve()
    rms = train_rms(root, args.fit_id)
    # Load train rows without CSIDataset (manifest may be stale mid-freeze).
    fitted = resolve_fitted_dir(root, args.fit_id)
    split = json.loads((fitted / "split.json").read_text())
    x = np.load(processed_env_dir(root, args.fit_id, args.fit_id) / "x.npy")
    train_x = (x[split["train"]] / rms).reshape(len(split["train"]), -1).astype(np.float64)
    ok = True
    for r in args.ranks:
        m1 = fit_pca(train_x, r)
        m2 = fit_pca(train_x, r)
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "a.npz"
            p2 = Path(td) / "b.npz"
            h1 = save_pca(m1, p1)
            h2 = save_pca(m2, p2)
        same = h1 == h2 and np.allclose(m1["components"], m2["components"])
        disk = fitted / f"pca_r{r}.npz"
        disk_h = sha256_file(disk) if disk.exists() else None
        # rewrite disk from m1 and confirm
        if disk.exists():
            h_disk_rewrite = save_pca(m1, disk)
        else:
            h_disk_rewrite = None
        print(
            json.dumps(
                {
                    "fit_id": args.fit_id,
                    "r": r,
                    "dual_fit_identical": same,
                    "hash": h1,
                    "prior_disk_hash": disk_h,
                    "rewritten_disk_hash": h_disk_rewrite,
                }
            )
        )
        if not same:
            ok = False
    if not ok:
        raise SystemExit("PCA dual-fit reproducibility FAILED")
    print("PCA dual-fit OK for all ranks")


if __name__ == "__main__":
    main()
