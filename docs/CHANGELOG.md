# Changelog

Reproducibility and evaluation-path notes for the frozen artifact tree.

## 2026-07-18 — Episode-blocked E4 freeze + Stage 4 regeneration

- **Freeze commit** `2759f687cacf52ad24d95e905cb30df9c1f8d6e7`: remanifested tensors after
  re-preprocess; E4 train/val/test are **episode-blocked** (34/8/8 episodes,
  1372/307/321 users). E1 remains IID 1400/300/300.
- Env pin: `requirements.lock`, `data/environment.json`, BLAS/OMP=1 in
  `scripts/freeze_data.sh` / `scripts/build_results.sh`.
- Eval entry points refuse a dirty tree unless `CSIXENV_ALLOW_DIRTY=1`.
- Factorial design: **six cells** A, B, F (scale-only), C, D, E.
- Co-primary antenna-domain NMSE for all factorial cells; identity-codec
  truncation floors logged separately.
- Few-shot budgets use full-train **k=1372** (not 1400). Episode-blocked
  paired CIs for refit−frozen use per-user vectors from the same fine-tuning run.

## Incident 2 — Transform forward-path drift (July 2026)

After the initial July 5 real-data preprocess, the beamspace–DCT **forward**
path drifted (float / implementation changes). Recomputing `x.npy` under current
code did **not** reproduce on-disk hashes for **E1–E4** processed tensors
(tree-wide, not E1-only). Beam indices and `train_rms` scales were comparatively
stable.

**Resolution:** re-preprocess all environments with the pinned code path, then
freeze manifests in a single commit. The paper’s “one script regenerates
everything” claim refers to that freeze commit forward, not to pre-incident
bytes.

## Incident 1 / measurement note — NMSE aggregation

Evaluation reports the **exact mean of per-user NMSE ratios**. An earlier path
used mean-of-batch-means (`batch_size=64`), which differs slightly when the last
batch is short. Training still minimizes batch-mean `nmse_loss`
(`reduction='mean'`); only eval aggregation changed. Checkpoint discovery keeps
one E1 checkpoint per seed (aligned preferred).

A historical discrepancy between an early E4 zero-shot figure (~1.111) and later
exact aggregation (~1.104) on the same frozen tensors is marked
**unresolved-historical**: not explained by post–July-7 eval commits. All
published numbers regenerate through the corrected path
(`scripts/verify_nmse_aggregation.py`).

## E2 matched-reference caveat

On the v2 350/75/75 E2 split, same-pool matched oracle (E2 fit + E2 weights) can
exceed E1 zero-shot on the test pool. Train/val/test diagnostics show the E2
oracle PCA floor itself is highly optimistic on train and inflated on val/test;
matched AE tracks that floor. Report with caveat; do not retrain on the same
500-user pool expecting the sign to flip.
