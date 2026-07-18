#!/usr/bin/env python
"""Paired bootstrap for few-shot refit−frozen (and hybrid) differences.

Averages per-user NMSE across seeds for each condition, then episode-blocked
paired bootstrap of mean(cond_a − cond_b) on the E4 test pool.

Requires few-shot logs that store per_user_nmse (written by current
run_e4_fewshot_adaptation.py). Older logs without vectors exit with a clear error.

Usage:
  python scripts/run_fewshot_paired_bootstrap.py \\
    --log results/logs/fewshot_adaptation_e4_latest.json \\
    --cond-a refit --cond-b frozen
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
from csixenv.eval.bootstrap import paired_bootstrap_block_mean_ci, test_episode_ids  # noqa: E402

E4 = "e4_raymobtime"


def _per_user_mean(rows: list[dict], k: int, condition: str) -> np.ndarray:
    matched = [r for r in rows if int(r["k"]) == k and r["condition"] == condition]
    if not matched:
        raise SystemExit(f"no rows for k={k} condition={condition}")
    vectors = []
    for r in matched:
        pu = r.get("per_user_nmse")
        if not pu:
            raise SystemExit(
                f"k={k} {condition} seed={r.get('seed')} missing per_user_nmse; "
                "re-run few-shot with the updated script that stores per-user vectors"
            )
        vectors.append(np.asarray(pu, dtype=np.float64))
    return np.mean(np.stack(vectors, axis=0), axis=0)


def main() -> None:
    try:
        assert_clean_git(Path(__file__).resolve().parents[1])
    except DirtyTreeError as exc:
        raise SystemExit(str(exc)) from exc

    ap = argparse.ArgumentParser(description="Few-shot paired bootstrap (episode-blocked)")
    ap.add_argument("--root", default=".")
    ap.add_argument("--log", required=True, type=Path)
    ap.add_argument("--cond-a", default="refit")
    ap.add_argument("--cond-b", default="frozen")
    ap.add_argument("--budgets", nargs="*", type=int, default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.root).resolve()
    report = json.loads((root / args.log).read_text())
    rows = report["results"]
    budgets = args.budgets or sorted({int(r["k"]) for r in rows})

    m = manifest.load(root, E4)
    test_idx = manifest.subset_indices(m, "test")
    ep = test_episode_ids(root, E4, test_idx)

    out_rows = []
    for k in budgets:
        a = _per_user_mean(rows, k, args.cond_a)
        b = _per_user_mean(rows, k, args.cond_b)
        if len(a) != len(test_idx):
            raise SystemExit(f"k={k}: per-user len {len(a)} != test {len(test_idx)}")
        point = float((a - b).mean())
        ci = paired_bootstrap_block_mean_ci(a, b, ep, n_boot=args.n_boot, seed=args.seed)
        out_rows.append(
            {
                "k": int(k),
                "cond_a": args.cond_a,
                "cond_b": args.cond_b,
                "point_estimate_mean_a_minus_b": point,
                "bootstrap_95ci": ci,
            }
        )
        print(
            f"k={k} {args.cond_a}−{args.cond_b}: {point:+.4f} "
            f"[{ci['lo']:.4f}, {ci['hi']:.4f}]"
        )

    payload = {
        "eval_type": "fewshot_paired_bootstrap",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "env": E4,
        "log": str(args.log),
        "cond_a": args.cond_a,
        "cond_b": args.cond_b,
        "results": out_rows,
    }
    log_dir = root / "results/logs"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = log_dir / f"fewshot_paired_{args.cond_a}_minus_{args.cond_b}_{stamp}.json"
    latest = log_dir / f"fewshot_paired_{args.cond_a}_minus_{args.cond_b}_latest.json"
    text = json.dumps(payload, indent=2)
    out.write_text(text)
    latest.write_text(text)
    print(f"wrote {latest.relative_to(root)}")


if __name__ == "__main__":
    main()
