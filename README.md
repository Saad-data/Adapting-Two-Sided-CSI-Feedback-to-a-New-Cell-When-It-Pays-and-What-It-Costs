# Cell adaptation for two-sided CSI feedback

ICCII 2026: *Adapting Two-Sided CSI Feedback to a New Cell: When It Pays and What It Costs*.

The source codec is trained on E1 (Sionna UMi, rank 128). On a new cell we collect *k* users, replace the *q* = min(*k*, *r*) weakest source directions, and broadcast that update once. E4 (Raymobtime s007) is the main site. E2 (UMa) and E3 (RMa) are only there for the adapt / don't-adapt check.

Tables and which script writes them: [docs/PAPER.md](docs/PAPER.md).
Log names and the rounding against the PDF: [celladapt/docs/STATUS.md](celladapt/docs/STATUS.md).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,raymobtime]"
```

Python 3.10 or newer. Sionna is only needed if you regenerate E1–E3.

## Commands

From the repo root:

```bash
export PYTHONPATH=src:celladapt
export MPLCONFIGDIR=.mplconfig

python -m review.gate
python -m review.run_review --exp main --bc 8
python -m review.run_review --exp noise --bc 8
python -m review.run_review --exp quant --bc 8
python -m review.run_cv_decide
python -m review.run_kuser_diag
python -m review.run_tlpca
python -m review.run_rate
python -m review.plot_cost_accuracy
python celladapt/review/plot_figures.py \
  celladapt/results/figures \
  celladapt/results/tables/cost_accuracy.md
```

Rebuild the raw channels and the E1 codec with `scripts/freeze_data.sh` and `scripts/train.py`. The swap, fine-tuning, LoRA, and the review runs are under `celladapt/`.

## Folders

```
src/csixenv/               beam-DCT, PCA, autoencoder, deployment.evaluate
scripts/                   generate, preprocess, manifests, train
celladapt/adapt/  swap, cost, LoRA, pools
celladapt/review/ gate, CV, TL-PCA, rate, figures
celladapt/scripts/ 00, 01, 02, 03, 04, 05, 06, 07, 10, 12, export_w_recon
configs/                   geometry and env yaml
data/manifests/            frozen splits
tests/                     checks for the code above
archive/                   older factorial draft and one-off scripts
```
