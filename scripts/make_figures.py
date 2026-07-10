"""Generate figures and LaTeX tables from evaluation logs.

Usage:
  python scripts/make_figures.py --factorial results/logs/e4_v2_factorial_transfer_r128_latest.json
  python scripts/make_figures.py --few-shot results/logs/fewshot_adaptation_e4_latest.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from csixenv.figures import build_paper_artifacts  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Build figures and LaTeX tables for the paper")
    ap.add_argument("--root", default=".")
    ap.add_argument("--latest", action="store_true", help="use newest eval logs")
    ap.add_argument("--zero-shot", type=Path, default=None)
    ap.add_argument("--few-shot", type=Path, default=None)
    ap.add_argument("--full-grid", type=Path, default=None, help="augmented full_grid_eval JSON")
    ap.add_argument("--factorial", type=Path, default=None, help="factorial transfer JSON (r=128)")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    outputs = build_paper_artifacts(
        root,
        zero_shot_report=args.zero_shot,
        few_shot_report=args.few_shot,
        full_grid_report=args.full_grid,
        factorial_report=args.factorial,
    )
    if not outputs:
        raise SystemExit("no evaluation logs found — run evaluation scripts first")

    print("Generated:")
    for name, path in sorted(outputs.items()):
        print(f"  {name}: {path.relative_to(root)}")


if __name__ == "__main__":
    main()
