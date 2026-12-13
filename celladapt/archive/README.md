# Archive

Stuff we ran and then left out of the ICCII paper. A journal pass might want it.

| Path | Contents |
|------|----------|
| `review_extensions/` | `run_shrink_lr.py`, `run_shrink_lw.py`, `extras.py` (trace `spike_rule`, `ShrinkageFamily`, Grassmann), pre-cleanup `methods.py` |
| `logs/` | shrink/LW/rule JSON+logs; early `baseline_w` seed42 run log; timestamped W freeze copy |
| `figures/` | `fig_review_rule.pdf`, `fig_review_bits.pdf` |
| `legacy_leakage/` | Pre-fix leakage-paper scripts |
| `off_paper_scripts/` | `spectral_rule.py`, `e2_grid_check.py`, `sigma_robustness.py` |
| `docs/` | empty slot for old drafts |

Review code that we still run is `../review/`.

```bash
export PYTHONPATH=src:celladapt
```

The shrink / LW / rule logs on E2 and E3 used all 350 included-train users. `X_val` was empty in that loader. The paper uses 280 collectable and 70 held out (`adapt.pools.eligible_collect_pool`). Don't put those archived E2/E3 numbers next to Table I. We did not rerun them.
