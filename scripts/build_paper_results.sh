#!/usr/bin/env bash
# Canonical paper-results pipeline: factorial → augment → relative metrics → figures.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== E4 factorial transfer (all ranks, bootstrap at r=128) ==="
python scripts/run_e4_factorial_transfer_eval.py --ranks 32 64 128 256 --skip-retention
python scripts/run_e4_factorial_transfer_eval.py --ranks 128 --skip-retention --bootstrap --per-user

LATEST_GRID="$(ls -t results/logs/full_grid_eval_*.json 2>/dev/null | grep -v augmented | head -1 || true)"
if [[ -z "${LATEST_GRID}" ]]; then
  echo "warning: no full_grid_eval JSON found; skipping augment"
else
  echo "=== Augment full grid: ${LATEST_GRID} ==="
  python scripts/augment_full_grid_report.py "${LATEST_GRID}"
fi

if [[ -f scripts/compute_relative_metrics.py ]]; then
  echo "=== Relative metrics ==="
  python scripts/compute_relative_metrics.py
fi

echo "=== Paper figures and tables ==="
FACTORIAL="results/logs/e4_v2_factorial_transfer_r128_latest.json"
AUGMENTED="$(ls -t results/logs/full_grid_eval_*_augmented.json 2>/dev/null | head -1 || true)"
ARGS=(python scripts/make_figures.py --factorial "${FACTORIAL}")
if [[ -n "${AUGMENTED}" ]]; then
  ARGS+=(--full-grid "${AUGMENTED}")
fi
"${ARGS[@]}"

echo "=== Sync paper figures (self-contained submission paths) ==="
mkdir -p paper/figures
while IFS= read -r rel; do
  [[ -z "$rel" ]] && continue
  src="results/figures/$(basename "$rel")"
  if [[ ! -f "$src" ]]; then
    echo "FAIL: missing source figure $src for paper/$rel"
    exit 1
  fi
  cp "$src" "paper/$rel"
  echo "  paper/$rel"
done < <(grep -oE 'figures/[a-zA-Z0-9_]+\.pdf' paper/main.tex | sort -u)

echo "=== Done ==="
