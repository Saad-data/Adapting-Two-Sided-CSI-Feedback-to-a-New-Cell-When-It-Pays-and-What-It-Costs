#!/usr/bin/env bash
# r=32 precoding retrain: blended loss, early-stop on val NMSE (matched vs nmse_aligned).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
SEEDS=(42 43 44 45 46)
DEVICE="${DEVICE:-cpu}"

echo "=== r=32 precoding aligned, early-stop on val NMSE, blended loss ==="
python scripts/train.py --loss precoding --sweep-r 32 --seeds "${SEEDS[@]}" \
  --aligned --early-stop-metric nmse --device "$DEVICE" --root "$ROOT"

echo "=== matched r=32 + r=128 table ==="
python scripts/run_matched_ablation_table.py
