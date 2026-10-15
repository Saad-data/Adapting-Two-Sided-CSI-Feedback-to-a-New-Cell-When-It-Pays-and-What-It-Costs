#!/usr/bin/env python
"""Step 1 — geometry pack: angles, span floor, U/G, oracle swap curve."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "new_implementation"))

from adapt.constants import E1, Q_GRID, RANK  # noqa: E402
from adapt.geometry import characterize  # noqa: E402
from adapt.pools import (  # noqa: E402
    eligible_collect_pool,
    included_ids,
    load_x_e1,
    repo_root,
)
from adapt.subspace_swap import orthonormal_basis_from_svd  # noqa: E402
from csixenv.baselines.pca import train_rms  # noqa: E402
from csixenv.datasets import CSIDataset  # noqa: E402


def main() -> None:
    root = repo_root()
    print("loading E1 train / E4 fit / E4 eval tensors …", flush=True)
    rms = train_rms(root, E1)
    x_e1, _, _ = CSIDataset(root, E1, "train", fit_id=E1).numpy()
    X_e1 = (x_e1 / rms).astype(np.float64)

    collect, hold, val_users = eligible_collect_pool(root)
    # Fit geometry on full included train (oracle); eval on included test tensors
    train_incl = included_ids(root, "train")
    test_incl = included_ids(root, "test")
    X_e4_fit = load_x_e1(root, train_incl).astype(np.float64)
    X_e4_eval = load_x_e1(root, test_incl).astype(np.float64)

    V = orthonormal_basis_from_svd(X_e1, RANK)
    print(
        f"V shape {V.shape}; E1 train {len(X_e1)}; E4 fit {len(X_e4_fit)}; "
        f"E4 eval {len(X_e4_eval)}; holdout ep {sorted(hold)}",
        flush=True,
    )

    report = characterize(V, X_e1, X_e4_fit, X_e4_eval, Q_GRID)
    report["created_at"] = datetime.now(timezone.utc).isoformat()
    report["holdout_episodes"] = sorted(hold)
    report["collect_pool_n"] = len(collect)
    report["val_users_n"] = len(val_users)
    report["rank"] = RANK

    print("\n=== Geometry headline ===", flush=True)
    print(f"  A / U bound tr NMSE: {report['A_transform_nmse']:.4f}", flush=True)
    print(f"  G bound tr NMSE:     {report['G_bound_transform_nmse']:.4f}", flush=True)
    print(f"  E4 PCA tr NMSE:      {report['E4_PCA_transform_nmse']:.4f}", flush=True)
    ang = report["principal_angles_deg"]
    print(
        f"  principal angles deg: min={ang['min']:.2f} med={ang['median']:.2f} "
        f"max={ang['max']:.2f}",
        flush=True,
    )
    print("  oracle swap curve:", flush=True)
    for row in report["oracle_swap_curve"]:
        print(f"    q={row['q']:>3}: tr={row['mean_transform_nmse']:.4f}", flush=True)

    dest = root / "new_implementation/results/logs/geometry_latest.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Drop huge angle list from pretty print? keep all for paper figs
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nwrote {dest.relative_to(root)}")


if __name__ == "__main__":
    main()
