# Few-shot E4 adaptation

Base checkpoint: E1 NMSE autoencoder, r=128, seeds {42, 43, 44, 45, 46}.

Budgets k (E4 train users): {8, 32, 128, 512, 1372}. Subsample with RNG seed `(k, seed)` on
manifest-frozen train indices. Full-train budget is **1372** (episode-blocked), not 1400.

## Conditions

- **frozen** — E4 tensors from the E1 fit namespace; only codec weights update.
- **refit** — target fit namespace plus fine-tuned weights. Default (`--refit-mode kshot`)
  fits beams and `train_rms` on the k selected users into
  `by_fit/e4_raymobtime_k{k}_seed{seed}/`. `--refit-mode full` reuses the full E4 train fit.
- **beams_only** — k-shot E4 beams + frozen E1 `train_rms` (refit decomposition).
- **scale_only** — frozen E1 beams + k-shot `train_rms` (refit decomposition).

Hybrid runs write `fewshot_hybrids_e4_*.json` and do not overwrite the frozen/refit latest log.

## Training

Adam 1e-3, batch `min(64, k)`. Early stopping (patience 30) on a 20% hold-out when k≥32;
100 epochs when k=8; up to 300 epochs when k≥32.

## Evaluation

Transform-domain NMSE on the E4 test pool (manifest-frozen size; never used in fine-tuning).
Each result row stores `per_user_nmse` for episode-blocked paired bootstraps
(`scripts/run_fewshot_paired_bootstrap.py`). See `docs/bootstrap_spec.md`.

## Output

`results/logs/fewshot_adaptation_e4_<timestamp>.json` (and `_latest` copy).
