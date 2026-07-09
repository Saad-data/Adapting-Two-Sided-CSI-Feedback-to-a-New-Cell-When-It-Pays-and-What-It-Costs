# csixenv — Project Implementation Report

**Title:** Cross-Environment Generalization of Transform-Domain CSI Compression with Leakage-Controlled Evaluation  
**Target venue:** EIEAI 2026  
**Repository:** `EIEAI-conference-paper/` (package name: `csixenv`)  
**Report date:** 2026-07-07  
**Status:** Protocol v2 + factorial pipeline complete. Paper numbers are from real Raymobtime v2 runs and aligned 5-seed training unless noted as legacy diagnostic.

---

## 1. Executive summary

This project implements a reproducible benchmark for **PCA-initialized autoencoders with per-user normalization** that compress CSI in the **beamspace–DCT domain**, trained on one 3GPP environment (E1 UMi) and evaluated under **zero-shot** transfer to three held-out environments—including one **out-of-simulator** ray-tracing set (E4, Protocol v2).

Design constraints enforced in code:

- **No graph neural networks** and no cross-user coupling in the model.
- **Manifest-locked evaluation:** SHA-256 hashes + frozen user indices committed before training.
- **Namespaced preprocessing:** `data/processed/by_fit/<fit_id>/<env_id>/` prevents silent mixing of beam indices, scaling, and codec weights.
- **Primary metric:** transform-domain NMSE. Antenna-domain NMSE is diagnostic only.
- Two training objectives: **NMSE** (baseline) vs **precoding-aware** (null/negative result for transfer).

**Headline finding (E4 factorial, r=128, bootstrap):** cross-simulator transfer failure is a **coupled representation–codec mismatch**, not a beam-only failure. Beam-energy retention is **not** used as paper evidence (verification failed on E4 train users).

### Current paper state (on disk, 2026-07-07)

| Item | Actual state |
|------|----------------|
| Source code | ~9,000 lines Python across `src/`, `scripts/`, `tests/` |
| Unit/integration tests | **57/57 passing** (`pytest`) |
| Raw channels | E1: 2000 users; E4 Raymobtime: 2000 users (resampled to shared geometry) |
| Training checkpoints | 5-seed E1 NMSE/precoding AEs; E4 oracle conv + linear controls |
| Factorial eval | Cells A–E at ranks 32/64/128/256; bootstrap CI at r=128 |
| Paper pipeline | `./scripts/build_paper_results.sh` |
| Manifest hash (paper) | `e524da6b8398705d52d516844f0b543e0597346c7665923a3856b46002ced628` |
| Git commit (paper macros) | `f2cd286f1158` |

### Canonical r=128 factorial numbers (generated tables)

| Cell | Beam | Scale | Weights | Transform NMSE |
|------|------|-------|---------|----------------|
| A zero-shot | E1 | E1 | E1 | 1.1068 |
| B | E4 | E1 | E1 | 1.1490 |
| C target-preproc + src weights | E4 | E4 | E1 | 1.0314 |
| D weight-only | E1 | E1 | E4 | 0.8673 |
| E full oracle | E4 | E4 | E4 | 0.1355 |

Gap closed at r=128: B −4.3%, C +7.8%, D +24.7%, E 100%.

---

## 2. Research question and contributions (as implemented)

### Research question

How does transform-domain CSI compression degrade under zero-shot transfer to unseen propagation environments, and which deployment components (beam indices, scaling, codec weights) must move together?

### Implemented contributions

1. **Leakage-controlled protocol** — manifest-locked hashes, frozen splits, `by_fit/` preprocessing namespaces.
2. **Cross-environment benchmark** — E1 train; E2/E3/E4 zero-shot with explicit `fit_id=e1_umi` for source preprocessing.
3. **Factorial E4 decomposition (cells A–E)** — separates beam fit, scale fit, and weight fit; single source of truth in `src/csixenv/eval/factorial.py`.
4. **Metric controls** — transform NMSE (primary), antenna NMSE (diagnostic), MSE-PCA reference (not floor), precoding-aware loss (null), E4 linear control (deep ≈ linear, ρ_NMSE ≈ 0.99).

---

## 3. Environment matrix

| ID | Config `env_id` | Role | Simulator | Scenario | Carrier |
|----|-----------------|------|-----------|----------|---------|
| E1 | `e1_umi` | Train + in-dist. test | Sionna | 3GPP 38.901 UMi NLOS | 3.5 GHz |
| E2 | `e2_uma` | Zero-shot test | Sionna | 3GPP 38.901 UMa NLOS | 3.5 GHz |
| E3 | `e3_rma` | Zero-shot test | Sionna | 3GPP 38.901 RMa NLOS | 3.5 GHz |
| E4 | `e4_raymobtime` | Out-of-simulator test | **Raymobtime** | s007 Rosslyn V2I | **Native V2I (≠ 3.5 GHz)** |

Shared tensor geometry: Nt = 64 (8×8 UPA), Nsc = 256, Nb = 32 beams, K = 64 DCT → `[2, 32, 64]`.

### Frozen user splits (manifest-locked)

| Env | Role | Train | Val | Adaptation | Test | Total |
|-----|------|------:|----:|-----------:|-----:|------:|
| E1 (`e1_umi`) | Train + in-dist. test | 1400 | 300 | — | 300 | 2000 |
| E2 (`e2_uma`) | Zero-shot test | — | — | 100 | 400 | 500 |
| E3 (`e3_rma`) | Zero-shot test | — | — | 100 | 400 | 500 |
| E4 (`e4_raymobtime`) | Out-of-simulator test | 1400 | 300 | — | 300 | 2000 |

Factorial and bootstrap evaluation on E4 use the **300-user test pool** only.

**Explicitly excluded from paper:** O1_3p5, graph-based models, user graphs, beam-energy retention (verification failed).

---

## 4. System and signal processing (fixed numbers)

From `configs/default.yaml`:

| Parameter | Symbol / key | Value |
|-----------|--------------|-------|
| BS antennas | `system.nt` | 64 (8×8 UPA) |
| OFDM subcarriers | `system.nsc` | 256 |
| Beams retained | `transform.nb` | 32 |
| DCT coefficients per beam | `transform.k_dct` | 64 |
| Autoencoder input shape | — | `[2, 32, 64]` |
| Flat input dimension | — | 4096 |
| Beam-fit namespace | `transform.fit_env` → `fit_id` | `e1_umi` (train users only) |

### Two-stage normalization

1. **Per-user RMS** `s_u`: computed from each user's own selected beams at preprocessing; stored in `user_scale.npy` (always target-side).
2. **Dataset-level scale** `s_fit` (`train_rms` in `scale.json`): scalar RMS over fit-environment train users on stored `x.npy` (after per-user norm); applied as `x / s_fit` at train/eval.

The factorial **scale** axis swaps only `s_fit` (E1 vs E4 namespaces); per-user `s_u` is always computed on the target channel.

### Forward transform chain (`src/csixenv/transforms.py`)

Per user, complex channel **H ∈ ℂ⁶⁴ˣ²⁵⁶**:

1. Orthonormal **2D-DFT** over 8×8 UPA → beamspace  
2. Select **32 beams** (indices fit on E1 train only)  
3. Per-user RMS normalization → `user_scale.npy` per environment  
4. Orthonormal **DCT-II** along subcarriers, keep **64** coeffs (real/imag separately)  
5. Stack → **x ∈ ℝ²ˣ³²ˣ⁶⁴** (`float32`); training/eval additionally divide by **`train_rms`** (`s_fit`) from the fit namespace

---

## 5. Model architecture

**Class:** `CSIAutoencoder` (`src/csixenv/models/autoencoder.py`)

| Component | Structure |
|-----------|-----------|
| Input | `[2, 32, 64]` flattened to 4096 |
| Residual conv | Conv2d 2→16→2, 3×3; **final conv zero-init** (starts disabled) |
| Encoder | `x + conv(x)` → Linear(4096 → **r**) |
| Decoder | Linear(**r** → 4096) → reshape |
| PCA warm start | Encoder/decoder linear layers planted from E1 train PCA |
| Latent ranks **r** | 32, 64, 128, 256 |

At training step zero with PCA init, the model equals rank-r PCA exactly; the conv path is the only nonlinearity and starts inactive.

Same architecture for NMSE and precoding-aware training.

---

## 6. Training objectives

### NMSE loss (`src/csixenv/models/losses.py`)

Per-user NMSE in beam-DCT domain, batch-averaged. Training normalizes **x** by `train_rms`.

### Precoding-aware loss

Blends beam-DCT NMSE with a differentiable ZF spectral-efficiency surrogate. Reported as a **null/negative** result relative to NMSE training: at r=128 on E1 test, π_SE = −0.46 pp (precoding-trained minus NMSE-trained, grouped ZF SE loss) and transform NMSE degrades from 0.5017 (NMSE-trained) to 0.5241 (precoding-trained).

---

## 7. Manifest-locked evaluation

**Module:** `src/csixenv/manifest.py`  
**CLI:** `scripts/build_manifest.py`

Loaders re-verify SHA-256 digests at runtime. Cross-environment evaluation asserts disjoint file hashes between training and test environments. Transform tensors resolve through `by_fit/<fit_id>/<env_id>/`.

**Paper manifest hash:** see `paper/generated/macros.tex` (`\ManifestHash`).

---

## 8. Training configuration and checkpoints

| Setting | Value |
|---------|-------|
| Optimizer | Adam, lr=1×10⁻³ |
| Max epochs | 300, early stopping patience=30 |
| Training seeds | 42, 43, 44, 45, 46 |
| Batch size (NMSE) | 64 |

### Checkpoint families (paper)

| Family | Train env | Fit namespace | Purpose |
|--------|-----------|---------------|---------|
| E1 NMSE AE | E1 | `e1_umi` | Main zero-shot checkpoints |
| E1 precoding AE | E1 | `e1_umi` | Precoding-loss ablation (null) |
| E4 oracle conv AE | E4 | `e4_raymobtime` | Target upper bound (Cell E) |
| E4 linear AE | E4 | `e4_raymobtime` | Deep-vs-linear control |

See `paper/generated/table_checkpoint_provenance.tex`.

---

## 9. Evaluation and E4 factorial results

**Primary metric:** transform-domain NMSE.

**CLI (paper):** `scripts/run_e4_factorial_transfer_eval.py`, `scripts/build_paper_results.sh`  
**Core:** `src/csixenv/eval/factorial.py` (cells A–E definitions)

Cell C eval script: `run_e4_v2_cell_C_target_preproc_eval.py`.

**Not used in paper:** beam-energy retention — `verify_e4_beam_retention.py` fails on E4 train users.

### Negative controls (r=128)

| Control | Evidence | Conclusion |
|---------|----------|------------|
| Conv vs linear (E4 oracle) | ρ_NMSE ≈ 0.991 | Deep residual inert |
| Precoding-aware loss (E1) | π_SE = −0.46 pp; NMSE 0.5017 vs 0.5241 | Null/negative |
| Antenna vs transform (E4) | γ ≈ 0.39 | Diagnostic only |

Source: `results/logs/relative_metrics_*_latest.json` via `scripts/compute_relative_metrics.py`.

---

## 10. Figures and paper

**CLI:** `scripts/build_paper_results.sh` or `scripts/make_figures.py --factorial …`  
**Module:** `src/csixenv/figures.py`  
**LaTeX:** `paper/main.tex`

### Main paper artifacts

| File | Content |
|------|---------|
| `results/figures/fig_transform_transfer_r128.pdf` | Zero-shot E1–E4 transfer |
| `results/figures/fig_factorial_transfer_r128.pdf` | **Primary E4 result** — factorial A–E |
| `results/figures/fig_factorial_gap_closed_by_rank.pdf` | Gap closed across ranks |
| `results/figures/fig_factorial_transfer_by_rank.pdf` | Factorial NMSE across ranks |
| `results/figures/fig_factorial_per_user_cdf_r128.pdf` | Per-user NMSE CDF |
| `paper/generated/table_factorial_transfer_r128.tex` | Factorial NMSE table |
| `paper/generated/table_factorial_by_rank.tex` | NMSE by rank |
| `paper/generated/table_factorial_gap_closed.tex` | Gap closed by rank |
| `paper/generated/table_factorial_scale_diagnostic.tex` | Post-scale RMS diagnostic |
| `paper/generated/table_negative_controls.tex` | Conv/linear, precoding, antenna controls |
| `paper/generated/table_compressibility.tex` | E1 test NMSE vs rank |

### Legacy / diagnostic (not in `main.tex`)

Written to `paper/generated/legacy/` and `results/figures/`:

- `fig_nmse_transfer.pdf` — antenna-domain NMSE
- `fig_zf_se_loss.pdf`, `fig_mrt_se_loss.pdf` — ZF/MRT SE loss
- `fig_few_shot_nmse.pdf` — few-shot smoke curves
- `legacy/table_zero_shot_antenna_legacy.tex`
- `legacy/table_few_shot_smoke_legacy.tex`

---

## 11. Repository structure

```
configs/environments/     e1_umi, e2_uma, e3_rma, e4_raymobtime
src/csixenv/eval/factorial.py   cells A–E (single source of truth)
scripts/build_paper_results.sh  canonical paper pipeline
scripts/verify_submission_gate.sh  full pre-submission gate
scripts/check_paper_wording.sh  stale-phrase + consistency grep
paper/generated/          LaTeX tables + macros
results/figures/          paper PDFs
results/logs/             eval JSON logs
tests/                    12 test files, 57 tests
docs/                     this report
```

### Test suite (57 tests)

| File | Focus |
|------|-------|
| `test_transforms.py` | Round-trip, orthonormality, shapes |
| `test_manifest.py` | Tamper detection, disjointness |
| `test_datasets.py` | Manifest-verified loading |
| `test_precoding.py` | Closed-form ZF, torch parity |
| `test_precoding_loss.py` | Differentiable inverse + loss |
| `test_evaluate.py` | Eval runner smoke |
| `test_figures.py` | Table/figure generation |
| `test_factorial_scaling_sanity.py` | Cell A scaling + NMSE regression |
| `test_e4_factorial_transfer_eval.py` | Factorial CLI |
| `test_e4_v2_cell_C_target_preproc_eval.py` | Cell C eval |
| `test_e4_v2_zeroshot_eval.py` | E4 zero-shot eval |
| `test_fitted_refactor_v1.py` | by_fit namespace refactor |

---

## 12. End-to-end paper pipeline

```bash
./scripts/verify_submission_gate.sh
```

Or stepwise:

```bash
./scripts/build_paper_results.sh
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
./scripts/check_paper_wording.sh
```

`build_paper_results.sh` runs:

1. Factorial eval at ranks 32/64/128/256
2. Bootstrap + per-user NMSE at r=128
3. Full-grid augmentation + relative metrics
4. `make_figures.py` → figures + LaTeX tables

---

## 13. Paper readiness (2026-07-07)

| Requirement | Status |
|-------------|--------|
| E4 Protocol v2 + factorial A–E | **Done** |
| Multi-rank factorial + bootstrap CI | **Done** |
| Negative-control table | **Done** |
| Beam retention verification | **Failed** — dropped from paper |
| Docs aligned with generated tables | **Done** |
| Author block in `main.tex` | **Done** |

---

## 14. Legacy / unused components

These remain in the repo but are **not part of the paper story**:

| Item | Notes |
|------|-------|
| `e4_deepmimo` config | Superseded by `e4_raymobtime` |
| `scripts/generate_deepmimo.py` | DeepMIMO Boston5G generator (unused in paper) |
| `boston5g_3p5/` asset | Optional DeepMIMO scenario data |
| Early smoke eval logs | `eval_zero-shot_20260705*.json`, few-shot k=3 |
| Antenna-domain zero-shot table | Moved to `paper/generated/legacy/` |

---

## 15. Dependencies

**Core (`pyproject.toml` / `requirements.txt`):** `pip install -e .[dev,raymobtime]` — Python ≥3.10, numpy, scipy, PyYAML, torch, tqdm, pytest, matplotlib  
**Generation (optional):** `sionna`, Raymobtime tooling  
**Paper:** `pdflatex` or `tectonic`, IEEEtran class

---

*This document reflects repository state verified 2026-07-07: `pytest` 57 passed, factorial E4 bootstrap numbers in generated LaTeX tables, `build_paper_results.sh` canonical pipeline.*
