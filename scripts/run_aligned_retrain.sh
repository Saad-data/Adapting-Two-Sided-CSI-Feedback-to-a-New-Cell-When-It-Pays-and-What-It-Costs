#!/usr/bin/env bash
# Aligned ablation: 20 runs (2 losses × 2 r × 5 seeds). Do NOT overwrite legacy sweep ckpts.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
SEEDS=(42 43 44 45 46)
RS=(32 128)
DEVICE="${DEVICE:-cpu}"

echo "=== aligned retrain: E1, sigma2=eval.se_sigma2, full 256 SC, alpha=0.3, ZF, G=8 ==="
for loss in nmse precoding; do
  for r in "${RS[@]}"; do
    python scripts/train.py --loss "$loss" --sweep-r "$r" --seeds "${SEEDS[@]}" \
      --aligned --device "$DEVICE" --root "$ROOT"
  done
done

echo "=== scoring aligned checkpoints ==="
python scripts/run_aligned_ablation_table.py
