#!/usr/bin/env python
"""Record frozen parent-pipeline status for the new paper folder."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "new_implementation"))

from adapt.pools import pool_summary, repo_root  # noqa: E402


def git_hash(root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip()
    except Exception:
        return "unknown"


def main() -> None:
    root = repo_root()
    assert root == ROOT
    summary = pool_summary(root)
    out = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_head": git_hash(root),
        "repo_root": str(root),
        "pools": summary,
        "raw_h": str(root / "data/raw/e4_raymobtime/H.npy"),
        "manifest": str(root / "data/manifests/e4_raymobtime_manifest.json"),
        "note": "Parent pipeline frozen for cell-level subspace adaptation paper.",
    }
    dest = root / "new_implementation/results/logs/freeze_status_latest.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    print(f"\nwrote {dest.relative_to(root)}")


if __name__ == "__main__":
    main()
