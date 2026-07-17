#!/usr/bin/env bash
# Reproduce factorial eval, relative metrics, and figures under results/.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Deterministic BLAS / OpenMP (match freeze / docs/bootstrap_spec.md)
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"
export BLIS_NUM_THREADS="${BLIS_NUM_THREADS:-1}"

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

echo "=== Figures and tables ==="
FACTORIAL="results/logs/e4_v2_factorial_transfer_r128_latest.json"
AUGMENTED="$(ls -t results/logs/full_grid_eval_*_augmented.json 2>/dev/null | head -1 || true)"
FEWSHOT="results/logs/fewshot_adaptation_e4_latest.json"
ARGS=(python scripts/make_figures.py --factorial "${FACTORIAL}")
if [[ -n "${AUGMENTED}" ]]; then
  ARGS+=(--full-grid "${AUGMENTED}")
fi
if [[ -f "${FEWSHOT}" ]]; then
  ARGS+=(--few-shot "${FEWSHOT}")
fi
"${ARGS[@]}"

echo "=== Done (outputs under results/figures/ and paper/generated/ if present locally) ==="
