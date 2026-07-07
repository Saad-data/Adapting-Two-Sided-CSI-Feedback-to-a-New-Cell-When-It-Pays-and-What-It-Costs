"""Freeze splits and hash all processed files -> data/manifests/.

Must be run (and manifests committed to git) BEFORE any training.

Usage:
    python scripts/build_manifest.py --all
    python scripts/build_manifest.py --envs e1_umi e2_uma
    python scripts/build_manifest.py --all --force
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from csixenv import manifest  # noqa: E402


def load_env_ids(root: Path) -> list[str]:
    env_dir = root / "configs/environments"
    ids = []
    for f in sorted(env_dir.glob("*.yaml")):
        ids.append(yaml.safe_load(f.read_text())["env_id"])
    return ids


def main() -> None:
    ap = argparse.ArgumentParser(description="Build leakage-control manifests")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--envs", nargs="*", default=[])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--root", default=".")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    targets = load_env_ids(root) if args.all else args.envs
    if not targets:
        raise SystemExit("pass --all or --envs <env_id> ...")

    for env_id in targets:
        out = manifest.build(root, env_id, force=args.force)
        m = manifest.load(root, env_id)
        splits = m["splits"]
        sizes = ", ".join(f"{k}={len(v)}" for k, v in splits.items())
        print(f"[{env_id}] manifest -> {out.relative_to(root)}  ({sizes})")

    print()
    print("Next: commit manifests before any training run")
    print("  git add data/manifests && git commit -m \"freeze manifests\"")
    print("  git rev-parse HEAD   # cite this hash in the paper")


if __name__ == "__main__":
    main()
