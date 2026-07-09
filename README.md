# Cross-Environment CSI Compression (csixenv)

Benchmark for zero-shot transfer of beamspace-DCT CSI autoencoders across propagation
environments, with manifest-locked evaluation and namespaced preprocessing
(`by_fit/<fit_id>/<env_id>/`).

**Target venue:** EIEAI 2026

**Full implementation report:** [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md)

## Scientific story (E4 v2, r=128)

Cross-simulator transfer failure on E4 is a **coupled representation–codec mismatch**,
not a beam-only failure. The factorial decomposition (cells A–E) is the primary E4
evidence; beam-energy retention is **not** used in the paper (verification failed on
E4 train users).

| Cell | Beam | Scale | Weights | Transform NMSE |
|------|------|-------|---------|----------------|
| A zero-shot | E1 | E1 | E1 | 1.1068 |
| B | E4 | E1 | E1 | 1.1490 |
| C target-preproc + src weights | E4 | E4 | E1 | 1.0314 |
| D weight-only | E1 | E1 | E4 | 0.8673 |
| E full oracle | E4 | E4 | E4 | 0.1355 |

Gap closed at $r=128$: B $-4.3\%$, C $+7.8\%$, D $+24.7\%$, E $100\%$.

**Metrics:** transform-domain NMSE is primary. Antenna-domain NMSE is diagnostic.
MSE-PCA is a linear reference, not an NMSE floor. Precoding-aware loss is a null
result relative to NMSE training.

## Status

| Component | Status |
|-----------|--------|
| Protocol v2 + `by_fit/` namespaces | done |
| Factorial A–E eval + figure/table | done |
| E4 oracle + linear control checkpoints | done |
| `build_paper_results.sh` | done |
| Tests | 57/57 pass |
| `verify_submission_gate.sh` | pre-submission gate |
| `paper/main.tex` | factorial-centric draft |

## Environment matrix

| ID | Role | Simulator | Scenario |
|----|------|-----------|----------|
| E1 | Train + in-distribution test | Sionna | 3GPP 38.901 UMi NLOS |
| E2 | Zero-shot test | Sionna | 3GPP 38.901 UMa NLOS |
| E3 | Zero-shot test | Sionna | 3GPP 38.901 RMa NLOS |
| E4 | Out-of-simulator test | Raymobtime | s007 Rosslyn V2I (Protocol v2) |

Shared geometry: Nt = 64 (8×8 UPA), Nsc = 256, Nb = 32 beams, K = 64 DCT → `[2, 32, 64]`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,raymobtime]"
```

## Paper pipeline (canonical)

```bash
./scripts/verify_submission_gate.sh
```

This runs `build_paper_results.sh`, `pytest`, LaTeX build, artifact/wording checks,
and a standalone `paper/` compile (figures synced to `paper/figures/`).

Manual build:

```bash
./scripts/build_paper_results.sh
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

Or stepwise:

```bash
python scripts/run_e4_factorial_transfer_eval.py --ranks 32 64 128 256
python scripts/augment_full_grid_report.py results/logs/full_grid_eval_*.json
python scripts/compute_relative_metrics.py
python scripts/make_figures.py \
  --factorial results/logs/e4_v2_factorial_transfer_r128_latest.json \
  --full-grid results/logs/full_grid_eval_*_augmented.json
```

Cell C eval (target preprocessing + E1 weights):

```bash
python scripts/run_e4_v2_cell_C_target_preproc_eval.py
```

Internal sanity check (do **not** cite in paper if it fails):

```bash
python scripts/verify_e4_beam_retention.py
```

## Tests

```bash
pytest -q
```

## Layout

```
configs/environments/     e1_umi, e2_uma, e3_rma, e4_raymobtime
src/csixenv/eval/factorial.py   single source of truth for cells A–E
scripts/build_paper_results.sh  canonical paper artifact pipeline
scripts/verify_submission_gate.sh  full pre-submission gate
paper/figures/            synced figure PDFs (self-contained upload)
  fig_transform_transfer_r128.pdf
  fig_factorial_transfer_r128.pdf
paper/generated/          LaTeX tables + macros (legacy under generated/legacy/)
results/figures/          source figures (copied into paper/figures/ at build)
```
