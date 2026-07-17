# Project report — csixenv

Cross-environment transform-domain CSI compression with manifest-locked evaluation.

**Package:** `csixenv`  
**Last updated:** 2026-07-10

---

## Summary

PCA-initialized conv autoencoders compress CSI in the beamspace–DCT domain. Models train on
E1 (3GPP UMi) and are evaluated zero-shot on E2/E3 and on E4 (Raymobtime, out of simulator).

Design constraints:

- Per-user normalization plus dataset-level `train_rms` in fit namespaces
- Manifest SHA-256 verification before every eval
- Preprocessing artifacts under `data/processed/by_fit/<fit_id>/<env_id>/`
- Transform NMSE as the primary metric

**E4 factorial (r=128):** transfer failure is a coupled beam/scale/weights mismatch, not
beam selection alone.

| Cell | Beam | Scale | Weights | NMSE |
|------|------|-------|---------|------|
| A | E1 | E1 | E1 | 1.1068 |
| B | E4 | E1 | E1 | 1.1490 |
| C | E4 | E4 | E1 | 1.0314 |
| D | E1 | E1 | E4 | 0.8673 |
| E | E4 | E4 | E4 | 0.1355 |

---

## Protocol

### Splits (manifest-frozen)

| Env | Train | Val | Test | Total |
|-----|------:|----:|-----:|------:|
| E1 | 1400 | 300 | 300 | 2000 |
| E2 | — | — | 400 (+100 adapt) | 500 |
| E3 | — | — | 400 (+100 adapt) | 500 |
| E4 | 1372 (34 ep) | 307 (8 ep) | 321 (8 ep) | 2000 |

E4 uses episode-blocked splits (`episode_blocked_split: true`). E1 stays IID.
Bootstrap CIs on E4 resample **episodes**, not users (`docs/bootstrap_spec.md`).
Freeze entry point: `scripts/freeze_data.sh` (pinned BLAS threads, remanifest).

### Signal chain

1. 2D-DFT beamspace (8×8 UPA → 64 antennas)
2. Top-Nb=32 beams (indices fit on E1 train users)
3. Per-user RMS normalization
4. DCT along subcarriers, K=64 coefficients
5. Real tensor `x ∈ ℝ^{2×32×64}`; training divides by `train_rms` from the fit namespace

### Model

`CSIAutoencoder`: zero-init 2→16→2 conv residual + linear encoder/decoder, PCA warm-start,
ranks {32, 64, 128, 256}. NMSE and precoding-aware training objectives.

---

## Experiments

| Experiment | Script | Output |
|------------|--------|--------|
| Factorial A–E | `run_e4_factorial_transfer_eval.py` | `results/logs/e4_v2_factorial_transfer_r*_*.json` |
| Zero-shot grid | `run_full_grid_eval.py` | `results/logs/full_grid_eval_*.json` |
| Few-shot adaptation | `run_e4_fewshot_adaptation.py` | `results/logs/fewshot_adaptation_e4_*.json` |
| Env shift distance | `compute_env_shift_distance.py` | `results/logs/env_shift_distance_latest.json` |
| Relative metrics | `compute_relative_metrics.py` | `results/logs/relative_metrics_*_latest.json` |
| Figures | `make_figures.py` | `results/figures/*.pdf` |

Cell definitions live in `src/csixenv/eval/factorial.py`.

Few-shot protocol: [fewshot_spec.md](fewshot_spec.md). Default refit mode fits beams and
`train_rms` on the selected k users only (`e4_raymobtime_k{k}_seed{seed}` namespace).

---

## Repository layout

```
src/csixenv/
  eval/factorial.py       cells A–E
  fewshot_preprocess.py   k-shot fit namespaces
  figures.py              plot and LaTeX table helpers
scripts/
  build_results.sh        factorial + metrics + figures
  train.py                E1 / E4 training
  preprocess.py           beam fit and forward transform
tests/                    pytest suite (63 tests)
```

---

## Reproduce

```bash
pip install -e ".[dev,raymobtime]"
./scripts/build_results.sh
pytest -q
```

---

## Legacy (not used in current experiments)

- `e4_deepmimo` config and `generate_deepmimo.py` — superseded by `e4_raymobtime`
- Antenna-domain zero-shot tables and early few-shot smoke logs

---

## Dependencies

`pip install -e ".[dev,raymobtime]"` — numpy, scipy, PyYAML, torch, pytest, matplotlib, h5py.  
Data generation additionally needs Sionna (E1–E3) and Raymobtime assets (E4).
