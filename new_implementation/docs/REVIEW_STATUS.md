# Reviewer experiments — status

**Numbers:** see [STATUS.md](STATUS.md) (single source of truth).

**Gate:** PASS (`REVIEW_SOURCE_FIT=raw`, `adapt.pools.draw_collection`).

**Paper path methods:** `completion_qval`, `completion_qfull` (`q=min(k,r)`),
target PCA, random-drop ablation, noise, quant. Completion code is
`adapt.subspace_swap.fixed_rank_swap` (review wraps it).

## Cost claim (updated)

Not “rescued by q_rule”. The parameter-free operating point is **`completion_qfull`**:

| k | ant | bits | qfull/W (n_val=0) |
|--:|----:|-----:|------------------:|
| 8 | **0.533** | **0.79 Mbit** | **0.091** |

Held-out: qfull charges **0**; q_val and W charge **88** (`adapt/cost_ledger.py`).

## Site diagnostic (renamed)

Stage-1 scripts 08/11 emit **`q_site_cap`** / **`n_spikes_pool`** on
`spectrum: pool_ref` (full collectable pool). Not a k-user selector.

## Archived (not in paper)

Shrinkage, Ledoit–Wolf, Grassmann, trace `spike_rule` / `completion_qrule`,
and `fig_review_{rule,bits}.pdf` → `new_implementation/archive/`.
See [IMPLEMENTATION_REPORT.md](IMPLEMENTATION_REPORT.md) appendix for the
extension study if needed for a journal version.
