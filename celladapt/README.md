# celladapt

Swap, fine-tuning, LoRA, and the review runs for the ICCII paper.
Numbers: `docs/STATUS.md`. Tables: `../docs/PAPER.md`.

```bash
export MPLCONFIGDIR=.mplconfig
export PYTHONPATH=src:celladapt
```

E4 pool is 12728 users before the power cut log10 ||H||^2 >= -13.

```bash
python scripts/freeze_pools.py          # 2027 / 88 / 1007
python scripts/run_geometry.py           # angles, one-sided bounds
python scripts/run_completion.py          # completion, q = min(k, r)
python scripts/run_finetune.py         # fine-tuning, 5 seeds
python scripts/make_figures.py
python scripts/run_lora.py    # LoRA, target PCA
python scripts/run_sites.py       # E2, E3
python scripts/run_uplink_bits.py           # 8-bit vs 16-bit collection
python scripts/run_paired_delta.py     # Table II intervals
python scripts/run_large_k.py   # large k, LoRA at 128 and 256
python scripts/export_finetune_recon.py            # W reconstructions for SE
```

Review commands are in `review/README.md`.
Figs. 1–3:

```bash
python review/plot_figures.py \
  results/figures \
  results/tables/cost_accuracy.md
```

`spectral_rule.py`, `e2_grid_check.py`, and `sigma_robustness.py` are in `archive/off_paper_scripts/`.
