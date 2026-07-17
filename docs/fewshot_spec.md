# Few-shot E4 adaptation

Base checkpoint: E1 NMSE autoencoder, r=128, seeds {42, 43, 44, 45, 46}.

Budgets k (E4 train users): {8, 32, 128, 512, 1400}. Subsample with RNG seed `(k, seed)` on
manifest-frozen train indices.

## Conditions

- **frozen** — E4 tensors from the E1 fit namespace; only codec weights update.
- **refit** — target fit namespace plus fine-tuned weights. Default (`--refit-mode kshot`)
  fits beams and `train_rms` on the k selected users into
  `by_fit/e4_raymobtime_k{k}_seed{seed}/`. `--refit-mode full` reuses the full E4 train fit.

## Training

Adam 1e-3, batch `min(64, k)`. Early stopping (patience 30) on a 20% hold-out when k≥32;
100 epochs when k=8; up to 300 epochs when k≥32.

## Evaluation

Transform-domain NMSE on the E4 test pool (manifest-frozen size; never used in fine-tuning).
See `docs/bootstrap_spec.md` for episode-blocked CIs on E4.

## Output

`results/logs/fewshot_adaptation_e4_<timestamp>.json`:

```json
{
  "experiment": "e4_fewshot_adaptation",
  "manifest_hash": "...",
  "git_commit": "...",
  "refit_mode": "kshot",
  "results": [
    {"k": 8, "seed": 42, "condition": "frozen", "nmse": 0.0, "epochs_run": 0}
  ]
}
```

A `fewshot_adaptation_e4_latest.json` copy is written alongside the timestamped log.
