#!/usr/bin/env bash
set -euo pipefail
python scripts/compute_pca_baseline.py
python scripts/train.py --loss nmse      --sweep-r 32 64 128 256 --seeds 42 43 44 45 46
python scripts/train.py --loss precoding --sweep-r 32 64 128 256 --seeds 42 43 44 45 46
python scripts/evaluate.py --envs e1 e2 e3 e4 --mode zero-shot
python scripts/evaluate.py --envs e2 e3 e4 --mode few-shot --shots 10 50
python scripts/make_figures.py --latest
