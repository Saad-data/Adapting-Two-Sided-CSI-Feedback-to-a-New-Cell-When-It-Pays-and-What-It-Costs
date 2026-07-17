#!/usr/bin/env python
"""Dry-run / apply episode-blocked E4 split and print paper-facing summary.

Does NOT rewrite the committed manifest by default. Ordered regeneration:
  1. Review this dry-run summary
  2. python scripts/preprocess.py --fit-env e4_raymobtime --envs e4_raymobtime --refit-fitted
  3. python scripts/build_manifest.py --envs e4_raymobtime
  4. Commit data/manifests/e4_raymobtime_manifest.json BEFORE any retraining
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from csixenv.splits import make_env_split, split_summary  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--env", default="e4_raymobtime")
    ap.add_argument(
        "--write-split",
        action="store_true",
        help="write data/processed/_fitted/<env>/split.json (does not rebuild manifest)",
    )
    args = ap.parse_args()
    root = Path(args.root).resolve()
    env_cfg = yaml.safe_load((root / f"configs/environments/{args.env}.yaml").read_text())
    pos = np.load(root / "data/raw" / args.env / "positions.npy")
    episode_ids = pos[:, 0]
    n = len(episode_ids)
    uniq, counts = np.unique(episode_ids.astype(int), return_counts=True)
    print(f"pool: {n} users, {len(uniq)} episodes")
    print(
        f"users/episode: min={counts.min()} max={counts.max()} "
        f"mean={counts.mean():.1f} median={np.median(counts):.1f}"
    )

    # Legacy IID (current committed behavior)
    iid_cfg = dict(env_cfg, episode_blocked_split=False)
    iid = make_env_split(iid_cfg, n, episode_ids=episode_ids, blocked=False)
    iid_sum = split_summary(iid, episode_ids)
    print("\n=== current-style IID split (seed_split) ===")
    for k, v in iid_sum["splits"].items():
        print(f"  {k}: {v['n_users']} users, {v['n_episodes']} episodes")
    print(
        "  episode overlaps:",
        {k: len(v) for k, v in iid_sum["overlap_episodes"].items()},
    )

    blocked = make_env_split(env_cfg, n, episode_ids=episode_ids, blocked=True)
    blk_sum = split_summary(blocked, episode_ids)
    print("\n=== episode-blocked split (seed_split, greedy bin-fill) ===")
    for k, v in blk_sum["splits"].items():
        print(f"  {k}: {v['n_users']} users, {v['n_episodes']} episodes")
    print(
        "  episode overlaps:",
        {k: len(v) for k, v in blk_sum["overlap_episodes"].items()},
    )
    print("\nPaper sentences (fill-in):")
    s = blk_sum["splits"]
    print(
        f"  Among the 2000 subsampled users spanning {len(uniq)} episodes, "
        f"episode-blocked assignment places "
        f"{s['train']['n_episodes']} episodes ({s['train']['n_users']} users) in train, "
        f"{s['val']['n_episodes']} ({s['val']['n_users']}) in val, and "
        f"{s['test']['n_episodes']} ({s['test']['n_users']}) in test."
    )
    print(
        "  No episode appears in more than one split "
        f"(overlaps={ {k: len(v) for k, v in blk_sum['overlap_episodes'].items()} })."
    )

    if args.write_split:
        out = root / "data/processed/_fitted" / args.env / "split.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(blocked, indent=2))
        print(f"\nwrote {out.relative_to(root)}")
        print(
            "NEXT (ordered): preprocess --refit-fitted → build_manifest → "
            "COMMIT manifest → only then retrain/eval."
        )
    else:
        print("\nDry-run only. Re-run with --write-split to persist split.json.")


if __name__ == "__main__":
    main()
