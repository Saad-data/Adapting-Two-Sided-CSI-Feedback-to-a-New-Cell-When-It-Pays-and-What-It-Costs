# Source-Anchored Rank Completion for Cell-Level CSI Feedback

Self-contained home for the new paper direction. Reuses the frozen parent
pipeline (data, manifests, `deployment.evaluate`); keeps method code, logs,
figures, and docs here.

**Canonical numbers:** [`docs/STATUS.md`](docs/STATUS.md).

## Contribution (one sentence)

A two-sided linear CSI codec moved to a new site should adapt by
**source-anchored rank completion** at fixed latent size (cell level), with a
parameter-free operating point `q = min(k, r)` for the cost law and held-out
`q_val` when validation users are available; adapt only when the target residual
is structured (E2/E3 checks).

## Layout

```
new_implementation/
  adapt/           # canonical method (swap, geometry, cost, site diagnostic, pools)
  review/          # gate + paper-path experiments (noise, quant, main)
  scripts/         # frozen pipeline 00…12
  docs/            # STATUS (source of truth), SPEC, …
  results/         # logs, tables, figures
  archive/         # off-paper extensions (shrinkage, LW, trace rule, …)
```

## Environment

```bash
export MPLCONFIGDIR=.mplconfig
export PYTHONPATH=src:new_implementation
```

Requires the frozen full-pool E4 build (`num_users=12728`, inclusion `≥−13`).

## Pipeline

| Step | Script | Output |
|------|--------|--------|
| 0 | `scripts/00_freeze_status.py` | `freeze_status_latest.json` |
| 1 | `scripts/01_run_geometry.py` | `geometry_latest.json` |
| 2 | `scripts/02_run_cell_swap.py` | `cell_swap_latest.json` (+ `completion_qfull`) |
| 3 | `scripts/03_run_baseline_w.py` | `baseline_w_latest.json` (5 seeds) |
| 4–12 | figures, extras, multi-target, bc sweep, site diagnostic, paired Δ, … | see `docs/STATUS.md` |

Review suite: `python -m review.gate` then `python -m review.run_review --exp main --bc 8`.

## Success criteria

See `docs/STATUS.md`. Cost claim uses **`completion_qfull`**, not a spike selector.
