Experiment: e4_fewshot_adaptation
Base checkpoint: E1 NMSE AE, r=128, per seed in {42,43,44,45,46}.
Budgets k: {8, 32, 128, 512, 1400} E4 TRAIN-split users, sampled via
  manifest-frozen indices; subsample RNG seeded with (k, seed).
Conditions:
  frozen : E4 tensors resolved from the E1 fit namespace; only
           weights update.  (continuous Cell D)
  refit  : E4 tensors resolved from the E4 fit namespace; weights
           fine-tuned on top. (approaches Cell E)
Optimizer: Adam 1e-3, batch min(64,k). Early stopping on a 20% slice
  of the k samples when k>=32; fixed 100-epoch cap when k=8.
Eval: transform-domain NMSE on the manifest-frozen 300-user E4 test
  pool. Test pool NEVER used in fine-tuning (assert).
Output JSON schema (results/logs/fewshot_adaptation_e4_<ts>.json):
  { "experiment": "e4_fewshot_adaptation",
    "manifest_hash": "...", "git_commit": "...",
    "results": [ {"k":8,"seed":42,"condition":"frozen",
                  "nmse":0.0,"epochs_run":0}, ... ] }
  plus a *_latest.json symlink/copy, matching factorial log style.
