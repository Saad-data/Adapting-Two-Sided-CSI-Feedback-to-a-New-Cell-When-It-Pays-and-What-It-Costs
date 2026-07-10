#!/usr/bin/env python
"""Plot few-shot E4 adaptation curves from JSON log."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from csixenv.figures import (  # noqa: E402
    FIG_DPI,
    latest_factorial_log,
    load_eval_report,
    plot_fewshot_adaptation_e4,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot few-shot adaptation curve")
    parser.add_argument("--input", required=True, help="fewshot_adaptation_e4 JSON")
    parser.add_argument(
        "--out",
        default="results/figures/fig_fewshot_adaptation_e4.pdf",
    )
    parser.add_argument("--png", default=None)
    parser.add_argument("--root", default=".")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    payload = load_eval_report(root / args.input)
    fac_path = latest_factorial_log(root / "results/logs", r=128)
    fac = load_eval_report(fac_path) if fac_path and fac_path.exists() else None

    out = root / args.out
    plot_fewshot_adaptation_e4(payload, out, factorial_report=fac)
    if args.png:
        import matplotlib.pyplot as plt

        plot_fewshot_adaptation_e4(payload, root / args.png, factorial_report=fac, dpi=FIG_DPI)
        plt.close("all")
    print(f"Wrote {out.relative_to(root)}")


if __name__ == "__main__":
    main()
