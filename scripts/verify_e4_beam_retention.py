"""Verify E4 beam selection on training users (retention sanity check).

On E4 train users used to fit beams, E4 top-32 must retain >= E1 beams and random 32.

Usage:
  python scripts/verify_e4_beam_retention.py
  python scripts/verify_e4_beam_retention.py --json results/logs/e4_beam_retention_verify.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from csixenv.eval.factorial import (  # noqa: E402
    E4,
    beam_energy_retention,
    load_cfg,
    random_beam_retention,
)
from csixenv.fitted import resolve_fitted_dir, split_path  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify E4 beam retention on train users")
    ap.add_argument("--root", default=".")
    ap.add_argument("--json", default=None, help="optional output JSON path")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    cfg = load_cfg(root)
    panel = tuple(cfg["system"]["panel"])
    nb = int(cfg["transform"]["nb"])

    fitted_root = resolve_fitted_dir(root, E4)
    split = json.loads(split_path(fitted_root).read_text())
    train_idx = split["train"]

    e4_ret = beam_energy_retention(root, train_idx, E4, panel)
    e1_ret = beam_energy_retention(root, train_idx, "e1_umi", panel)
    rnd_ret = random_beam_retention(root, train_idx, panel, nb, seed=42)

    checks = {
        "e4_ge_e1": e4_ret["mean"] >= e1_ret["mean"],
        "e4_ge_random": e4_ret["mean"] >= rnd_ret["mean"],
    }
    passed = all(checks.values())

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "env": E4,
        "subset": "train",
        "n_train_users": len(train_idx),
        "retention": [e4_ret, e1_ret, rnd_ret],
        "checks": checks,
        "passed": passed,
        "paper_safe": passed,
    }

    print(f"E4 beam retention on {len(train_idx)} train users")
    for row in report["retention"]:
        print(
            f"  {row['beam_fit']:<20} mean={row['mean']:.4f}  "
            f"median={row['median']:.4f}"
        )
    print(f"\nE4 >= E1 on train:     {checks['e4_ge_e1']}  "
          f"({e4_ret['mean']:.4f} vs {e1_ret['mean']:.4f})")
    print(f"E4 >= random on train: {checks['e4_ge_random']}  "
          f"({e4_ret['mean']:.4f} vs {rnd_ret['mean']:.4f})")
    if passed:
        print("\nPASS — retention table may be included in paper.")
    else:
        print("\nFAIL — do not include retention table; investigate beam/path bugs.")

    if args.json:
        out = Path(args.json)
    else:
        out = root / "results/logs" / "e4_beam_retention_verify.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"wrote {out.relative_to(root)}")

    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
