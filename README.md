# csixenv

Cross-environment CSI compression benchmark: beamspace–DCT autoencoders trained on
E1 (3GPP UMi), evaluated under manifest-locked splits and namespaced preprocessing
(`by_fit/<fit_id>/<env_id>/`).

## Main results (E4 factorial, r=128)

| Cell | Beam | Scale | Weights | Transform NMSE |
|------|------|-------|---------|----------------|
| A zero-shot | E1 | E1 | E1 | 1.1068 |
| B | E4 | E1 | E1 | 1.1490 |
| C | E4 | E4 | E1 | 1.0314 |
| D weight-only | E1 | E1 | E4 | 0.8673 |
| E full oracle | E4 | E4 | E4 | 0.1355 |

Primary metric: transform-domain NMSE. Antenna-domain NMSE is diagnostic only.

### Measurement note (NMSE aggregation)

Eval reports the **exact mean of per-user NMSE ratios**. Earlier reports used a
mean-of-batch-means with `batch_size=64`, which is not identical when the last
batch is short. Training still minimizes the batch-mean `nmse_loss` (default
`reduction='mean'`); only evaluation aggregation changed. Checkpoint discovery
now keeps one E1 checkpoint per seed (aligned preferred over duplicate sweep
copies). Verify with `python scripts/verify_nmse_aggregation.py`.

## Environments

| ID | Role | Source |
|----|------|--------|
| E1 `e1_umi` | Train + in-distribution test | Sionna 3GPP UMi |
| E2 `e2_uma` | Zero-shot test | Sionna 3GPP UMa |
| E3 `e3_rma` | Zero-shot test | Sionna 3GPP RMa |
| E4 `e4_raymobtime` | Out-of-simulator test | Raymobtime s007 V2I |

Shared geometry: Nt=64, Nsc=256, Nb=32, K=64 DCT → tensor shape `[2, 32, 64]`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,raymobtime]"
```

Requires Python ≥3.10.

## Reproduce results

Full pipeline (factorial, metrics, figures):

```bash
./scripts/build_results.sh
pytest -q
```

Stepwise:

```bash
python scripts/run_e4_factorial_transfer_eval.py --ranks 32 64 128 256
python scripts/augment_full_grid_report.py results/logs/full_grid_eval_*.json
python scripts/compute_relative_metrics.py
python scripts/make_figures.py \
  --factorial results/logs/e4_v2_factorial_transfer_r128_latest.json \
  --full-grid results/logs/full_grid_eval_*_augmented.json \
  --few-shot results/logs/fewshot_adaptation_e4_latest.json
```

### Few-shot E4 adaptation

```bash
python scripts/run_e4_fewshot_adaptation.py \
  --rank 128 --refit-mode kshot \
  --out results/logs/fewshot_adaptation_e4_latest.json
python scripts/plot_fewshot_adaptation.py \
  --input results/logs/fewshot_adaptation_e4_latest.json \
  --out results/figures/fig_fewshot_adaptation_e4.pdf
```

Spec: [docs/fewshot_spec.md](docs/fewshot_spec.md)

### Environment shift distance

```bash
python scripts/compute_env_shift_distance.py
```

## Tests

```bash
pytest -q
```

## Layout

```
configs/                  default.yaml + per-environment configs
data/manifests/           frozen user indices and file hashes
src/csixenv/              library (transforms, models, eval, figures)
scripts/                  data generation, training, evaluation CLIs
tests/                    unit and integration tests
docs/                     project report and experiment specs
results/                  logs, checkpoints, figures (gitignored)
```

LaTeX for the conference paper is maintained locally under `paper/` (gitignored).

## Documentation

- [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md) — implementation notes and protocol
- [docs/fewshot_spec.md](docs/fewshot_spec.md) — few-shot adaptation protocol
