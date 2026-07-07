#!/usr/bin/env bash
# E4 full oracle: NMSE training, 4 ranks x 5 seeds.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
LOG=results/logs/e4_oracle_train.log
mkdir -p results/logs
echo "=== E4 oracle train start $(date -u +%Y-%m-%dT%H:%M:%SZ) ===" | tee "$LOG"
python scripts/train.py \
  --loss nmse \
  --fit-env e4_raymobtime \
  --sweep-r 32 64 128 256 \
  --seeds 42 43 44 45 46 \
  2>&1 | tee -a "$LOG"
echo "=== E4 oracle train done $(date -u +%Y-%m-%dT%H:%M:%SZ) ===" | tee -a "$LOG"
