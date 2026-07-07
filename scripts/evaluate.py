"""Cross-environment evaluation.

Transform-domain NMSE is the primary paper metric when using dedicated eval scripts
(run_full_grid_eval.py, run_e4_factorial_transfer_eval.py). This CLI scores
antenna-domain NMSE and grouped SE-loss (diagnostic / legacy headline).

Usage:
  python scripts/evaluate.py --envs e1 e2 e3 e4 --mode zero-shot
  python scripts/evaluate.py --envs e2 e3 e4 --mode few-shot --shots 10 50

For every checkpoint: verify manifests, assert train/eval disjointness (except
E1 in-distribution), compute antenna-domain NMSE and mismatched ZF/MRT SE,
aggregate over seeds, write results/logs/<run>.json and a LaTeX table snippet.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from csixenv.eval.runner import discover_checkpoints, run_evaluation  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Cross-environment CSI evaluation (antenna NMSE + SE; "
            "transform NMSE is primary in paper via run_full_grid_eval / factorial)"
        )
    )
    ap.add_argument("--envs", nargs="+", required=True, help="e1 e2 e3 e4 or full env_id")
    ap.add_argument("--mode", choices=["zero-shot", "few-shot"], default="zero-shot")
    ap.add_argument("--shots", nargs="*", type=int, default=[])
    ap.add_argument("--checkpoints", nargs="*", default=[], help="specific .pt files")
    ap.add_argument("--losses", nargs="*", choices=["nmse", "precoding"], default=[])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--root", default=".")
    ap.add_argument("--tag", default="", help="optional suffix for output filename")
    args = ap.parse_args()

    if args.mode == "few-shot" and not args.shots:
        raise SystemExit("few-shot mode requires --shots (e.g. --shots 10 50)")

    root = Path(args.root).resolve()
    ckpt_paths = None
    if args.checkpoints:
        ckpt_paths = [root / "results/checkpoints" / p for p in args.checkpoints]
    elif args.losses:
        ckpt_paths = discover_checkpoints(root, tuple(args.losses))

    print(f"mode={args.mode}  envs={args.envs}  device={args.device}")
    if args.mode == "few-shot":
        print(f"shots={args.shots}")

    report = run_evaluation(
        root,
        args.envs,
        args.mode,
        shots=args.shots or None,
        checkpoint_paths=ckpt_paths,
        device=args.device,
    )

    out_dir = root / "results/logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tag = f"_{args.tag}" if args.tag else ""
    out_json = out_dir / f"eval_{args.mode}{tag}_{stamp}.json"
    out_tex = out_dir / f"eval_{args.mode}{tag}_{stamp}.tex"
    out_json.write_text(json.dumps(report, indent=2))
    out_tex.write_text(report["latex_table"])
    print(f"wrote {out_json}")
    print(f"wrote {out_tex}")
    print()
    print(report["latex_table"])


if __name__ == "__main__":
    main()
