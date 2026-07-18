"""E4 v2 factorial transfer decomposition (transform NMSE).

Cells A–E are defined in csixenv.eval.factorial (single source of truth).

Usage:
  python scripts/run_e4_factorial_transfer_eval.py
  python scripts/run_e4_factorial_transfer_eval.py --ranks 32 64 128 256
  python scripts/run_e4_factorial_transfer_eval.py --cells D
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from csixenv.git_guard import DirtyTreeError, assert_clean_git  # noqa: E402

from csixenv.eval.factorial import (  # noqa: E402
    CELL_ORDER,
    CELLS,
    EVAL_ENV,
    SUBSET,
    beam_energy_retention,
    eval_cell,
    gap_table,
    load_cfg,
    manifest_sha256,
    random_beam_retention,
    scale_diagnostic_table,
    verify_v2,
    write_multi_rank_summary,
)

E1 = "e1_umi"
E4 = EVAL_ENV


def main() -> None:
    try:
        assert_clean_git(Path(__file__).resolve().parents[1])
    except DirtyTreeError as exc:
        raise SystemExit(str(exc)) from exc
    ap = argparse.ArgumentParser(description="E4 v2 factorial transfer eval")
    ap.add_argument("--root", default=".")
    ap.add_argument("--ranks", nargs="*", type=int, default=[128])
    ap.add_argument("--cells", nargs="*", default=list(CELL_ORDER))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip-retention", action="store_true")
    ap.add_argument("--per-user", action="store_true", help="store per-user NMSE vectors")
    ap.add_argument(
        "--bootstrap",
        action="store_true",
        help="95%% episode-blocked bootstrap CI on E4 test (see docs/bootstrap_spec.md)",
    )
    ap.add_argument(
        "--merge-latest",
        action="store_true",
        help="merge new cell results into existing *_latest.json (do not drop other cells)",
    )
    args = ap.parse_args()

    root = Path(args.root).resolve()
    test_idx = verify_v2(root)
    cfg = load_cfg(root)
    panel = tuple(cfg["system"]["panel"])
    nb = int(cfg["transform"]["nb"])

    for r in args.ranks:
        print(f"\n{'=' * 60}")
        print(f"E4 v2 factorial  r={r}  subset={SUBSET}  users={len(test_idx)}")
        print(f"manifest SHA {manifest_sha256(root)[:16]}...")

        results: dict[str, dict] = {}
        for key in args.cells:
            key = key.upper()
            if key not in CELLS:
                raise SystemExit(f"unknown cell {key!r}; choose from {list(CELLS)}")
            cell = CELLS[key]
            print(
                f"\n=== Cell {cell.key}: {cell.label}  "
                f"beams={cell.beam_fit}  scale={cell.scale_fit}  weights={cell.weight_fit} ==="
            )
            row = eval_cell(
                root,
                cell,
                r,
                args.device,
                per_user=args.per_user or args.bootstrap,
                bootstrap=args.bootstrap,
            )
            results[key] = row
            print(
                f"  NMSE mean={row['nmse']['mean']:.4f}  "
                f"std={row['nmse']['std']:.4f}  n={row['nmse']['n']}"
            )

        log_dir = root / "results/logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        latest = log_dir / f"e4_v2_factorial_transfer_r{r}_latest.json"

        if args.merge_latest and latest.exists():
            old = json.loads(latest.read_text())
            merged = dict(old.get("results", {}))
            merged.update(results)
            results = merged
            print(f"  merged into existing latest ({sorted(results)})")

        gaps = gap_table(results) if "A" in results and "E" in results else None

        retention = None
        if not args.skip_retention:
            retention = {
                "note": (
                    "Retained energy = ||B[:,beam_idx,:]||^2 / ||B||^2 in beamspace "
                    "(coverage, not NMSE)"
                ),
                "on_subset": SUBSET,
                "rows": [
                    beam_energy_retention(root, test_idx, E1, panel),
                    beam_energy_retention(root, test_idx, E4, panel),
                    random_beam_retention(root, test_idx, panel, nb, seed=42),
                ],
            }

        report = {
            "eval_type": "e4_v2_factorial_transfer",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "protocol": {
                "env": EVAL_ENV,
                "protocol_version": "v2",
                "subset": SUBSET,
                "num_test_users": len(test_idx),
                "r": r,
                "metric": "transform_nmse",
                "manifest_sha256": manifest_sha256(root),
            },
            "cell_definitions": {
                k: {
                    "label": c.label,
                    "slug": c.slug,
                    "beam_fit": c.beam_fit,
                    "scale_fit": c.scale_fit,
                    "weight_fit": c.weight_fit,
                }
                for k, c in CELLS.items()
            },
            "results": results,
            "gap_analysis": gaps,
            "beam_energy_retention": retention,
            "scale_diagnostic": scale_diagnostic_table(root, ("A", "B", "F", "C")),
        }

        out = (
            Path(args.out)
            if args.out and len(args.ranks) == 1
            else log_dir / f"e4_v2_factorial_transfer_r{r}_{stamp}.json"
        )
        out.write_text(json.dumps(report, indent=2))
        latest.write_text(json.dumps(report, indent=2))
        print(f"\nwrote {out.relative_to(root)}")
        print(f"updated {latest.relative_to(root)}")

        if gaps:
            print(f"\n--- Factorial summary (r={r}, transform NMSE) ---")
            print(f"{'Cell':<4} {'Label':<32} {'NMSE':>8} {'Δ vs A':>8} {'% of gap':>8}")
            for key in CELL_ORDER:
                if key not in gaps["cells"]:
                    continue
                c = gaps["cells"][key]
                frac = c["fraction_of_total_gap"]
                frac_s = f"{100.0 * frac:6.1f}%" if frac is not None else "     —"
                print(
                    f"{key:<4} {CELLS[key].label:<32} {c['nmse']:8.4f} "
                    f"{c['delta_vs_A']:+8.4f} {frac_s:>8}"
                )
            print(f"\nTotal gap A→E: {gaps['total_gap_A_minus_E']:.4f}")

        if retention:
            print("\n--- Beam energy retention on E4 test (coverage only) ---")
            for row in retention["rows"]:
                print(
                    f"  {row['beam_fit']:<20} mean={row['mean']:.3f}  "
                    f"median={row['median']:.3f}  p05={row['p05']:.3f}  p95={row['p95']:.3f}"
                )

    multi_path = write_multi_rank_summary(root)
    if multi_path:
        print(f"updated {multi_path.relative_to(root)}")


if __name__ == "__main__":
    main()
