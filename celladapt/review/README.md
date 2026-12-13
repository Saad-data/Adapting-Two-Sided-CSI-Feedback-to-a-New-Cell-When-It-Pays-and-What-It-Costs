# review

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
python -m review.run_ae_vs_pca
python -m review.plot_cost_accuracy
python celladapt/review/plot_figures.py \
  celladapt/results/figures \
  celladapt/results/tables/cost_accuracy.md
```

`methods.completion_basis` calls `adapt.subspace_swap.fixed_rank_swap`.

`main` is q = min(k, r), held-out q, target PCA, and the random-drop check.
`noise` is the 0 dB collection run (k=256, 0.244 to 0.295).
`quant` re-orthonormalises after the broadcast quantiser.
`run_cv_decide` is Table IV (one episode per fold).
`run_kuser_diag` is Fig. 2.
`run_tlpca` and `plot_cost_accuracy` are Fig. 3.
`run_ae_vs_pca` is the Section III comparison.
`run_rate` is the 10 dB single-user SE column.
`plot_figures.py` redraws Figs. 1–3 from the tables already on disk.

Table II intervals are the episode-weighted ones in `adapt.stats`.
Shrinkage and the spike-count runs write under `../archive/`.
