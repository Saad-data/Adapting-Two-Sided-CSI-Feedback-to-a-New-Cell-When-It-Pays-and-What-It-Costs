# Reviewer experiments (`review/`)

Paper-path suite only. Off-paper extensions → `../archive/review_extensions/`.

```bash
export PYTHONPATH=src:new_implementation MPLCONFIGDIR=.mplconfig
python -m review.gate
python -m review.run_review --exp main --bc 8
python -m review.run_review --exp noise --bc 8
python -m review.run_review --exp quant --bc 8
python -m review.plot_review
```

Completion is `adapt.subspace_swap.fixed_rank_swap` (wrapped by `methods.completion_basis`).

| Experiment | Methods |
|---|---|
| `main` | `completion_qval`, `completion_qfull`, target PCA, random-drop ablation |
| `noise` | qval / qfull / target PCA under noisy collection |
| `quant` | broadcast quantization + re-orthonormalization |
| `rule` | archived — writes under `archive/logs/` |

Bootstrap outputs include both **user_weighted** and **episode_weighted**;
paper Table I uses episode-weighted (`adapt.stats` / `paired_delta.md`).
