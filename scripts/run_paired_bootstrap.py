#!/usr/bin/env python
"""Paired bootstrap CI for mean(per_user_a - per_user_b).

Resampling unit follows docs/bootstrap_spec.md:
  E4 Raymobtime → episode blocks; E1/E2/E3 → users.

Usage:
  python scripts/run_paired_bootstrap.py \\
    --env e4_raymobtime \\
    --log-a results/logs/e4_v2_factorial_transfer_r128_latest.json --cell-a A \\
    --log-b results/logs/e4_v2_factorial_transfer_r128_latest.json --cell-b E
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from csixenv.git_guard import DirtyTreeError, assert_clean_git  # noqa: E402

from csixenv import manifest  # noqa: E402
from csixenv.eval.bootstrap import (  # noqa: E402
    paired_bootstrap_block_mean_ci,
    paired_bootstrap_mean_ci,
    test_episode_ids,
)

E4 = "e4_raymobtime"


def _load_per_user(log_path: Path, cell: str) -> np.ndarray:
    report = json.loads(log_path.read_text())
    row = report.get("results", {}).get(cell.upper())
    if row is None:
        raise SystemExit(f"cell {cell!r} missing in {log_path}")
    pu = row.get("per_user_nmse")
    if not pu:
        raise SystemExit(
            f"cell {cell} has no per_user_nmse; re-run eval with --per-user or --bootstrap"
        )
    return np.asarray(pu, dtype=np.float64)


def main() -> None:
    try:
        assert_clean_git(Path(__file__).resolve().parents[1])
    except DirtyTreeError as exc:
        raise SystemExit(str(exc)) from exc
    ap = argparse.ArgumentParser(description="Paired bootstrap CI for NMSE differences")
    ap.add_argument("--root", default=".")
    ap.add_argument("--env", required=True, help="environment id (drives resampling unit)")
    ap.add_argument("--log-a", required=True, type=Path)
    ap.add_argument("--cell-a", required=True)
    ap.add_argument("--log-b", required=True, type=Path)
    ap.add_argument("--cell-b", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(args.root).resolve()
    a = _load_per_user(root / args.log_a, args.cell_a)
    b = _load_per_user(root / args.log_b, args.cell_b)
    if len(a) != len(b):
        raise SystemExit(f"per-user lengths differ: {len(a)} vs {len(b)}")

    m = manifest.load(root, args.env)
    test_idx = manifest.subset_indices(m, "test")
    if len(test_idx) != len(a):
        raise SystemExit(
            f"per-user length {len(a)} != manifest test size {len(test_idx)} for {args.env}"
        )

    point = float((a - b).mean())
    if args.env == E4:
        ep = test_episode_ids(root, args.env, test_idx)
        ci = paired_bootstrap_block_mean_ci(
            a, b, ep, n_boot=args.n_boot, seed=args.seed
        )
    else:
        ci = paired_bootstrap_mean_ci(a, b, n_boot=args.n_boot, seed=args.seed)

    report = {
        "eval_type": "paired_bootstrap",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "env": args.env,
        "cell_a": args.cell_a.upper(),
        "cell_b": args.cell_b.upper(),
        "log_a": str(args.log_a),
        "log_b": str(args.log_b),
        "num_test_users": len(a),
        "point_estimate_mean_a_minus_b": point,
        "bootstrap_95ci": ci,
    }

    log_dir = root / "results/logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(args.out) if args.out else log_dir / f"paired_bootstrap_{stamp}.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
