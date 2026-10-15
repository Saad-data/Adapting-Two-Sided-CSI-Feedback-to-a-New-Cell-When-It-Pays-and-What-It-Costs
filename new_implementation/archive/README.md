# Archive — off-paper / superseded artifacts

Kept for a possible journal extension. **Not** on the submitted paper path.

| Path | Contents |
|------|----------|
| `review_extensions/` | `run_shrink_lr.py`, `run_shrink_lw.py`, `extras.py` (trace `spike_rule`, `ShrinkageFamily`, Grassmann), pre-cleanup `methods.py` |
| `logs/` | shrink/LW/rule JSON+logs; early `baseline_w` seed42 run log; timestamped W freeze copy |
| `figures/` | `fig_review_rule.pdf`, `fig_review_bits.pdf` |
| `legacy_leakage/` | Pre-fix leakage-paper scripts (if moved) |
| `docs/` | Reserved for retired drafts |

Active review code: `../review/` only. Run with `PYTHONPATH=src:new_implementation`.

**E2/E3 pool note:** archived shrink/LW/rule logs collected from **all 350**
included-train users (`X_val` was empty in the old Sionna loader). Stage-1 and
the paper use **280 collectable + 70 held-out** (`adapt.pools.eligible_collect_pool`).
Those archived E2/E3 numbers are therefore not comparable to Table II; they are
out of the paper and were not re-run.
