# Implementation status — paper source of truth

**Frozen pipeline:** 2026-10-04 · **Cleanup:** 2026-10-15  
Every number cited in the paper should appear here with its log. Other docs point here.

## Framing (submitted paper)

**Method:** source-anchored rank completion at fixed `r=128`, with two operating points:

| Name | Swap count | Held-out `n_val` | Role |
|------|------------|-----------------:|------|
| `completion_qval` | `q*` on 88 holdout users | 88 | Best accuracy (uses validation) |
| `completion_qfull` | `q = min(k, r)` | **0** | Parameter-free; **paper cost claim** |

**Not in the paper:** covariance shrinkage, Ledoit–Wolf, Grassmann geodesic, and the
trace-based `spike_rule` selector. Those live under `archive/`.

**Site diagnostic (not a selector):** `q_site_cap` / `n_spikes_pool` from
`adapt/crossover_rule.py`, computed on the **full collectable pool** spectrum
(`spectrum: pool_ref`). σ² = median of economy-SVD residual eigenvalues (the
nonzero ones). Scripts 08/11. Do not call this `q_rule` in prose.

**G (sole definition):** ridge LS decoder on frozen encoder `We=Vᵀ`
(`adapt/geometry.py::g_bound_nmse`).

## Success criteria

| # | Criterion | Status | Log |
|---|-----------|--------|-----|
| 1 | `q_val` never worse than A | **Holds** (paired CI) | `paired_delta_latest.json` |
| 2 | Completion ≥ W at `k ≤ 256` | **Holds** | `paired_delta_latest.json` / `baseline_w_latest.json` |
| 3 | Cost law (qfull vs W) | **Holds** — see below | `cost_law.md` / `cost_ledger.py` |
| 4 | Site diagnostic class-stable | **Holds** (E2 don't / E3–E4 adapt) | `sigma_robustness_latest.json` |
| 5 | When: E2 don't-adapt / E3 adapts | **Holds** | `spectral_rule_latest.json` / `multi_target_latest.json` |

Criterion 4 is a **site-level diagnostic**, not “selector near `q_val`”.

## Main paired Δ (E4, antenna NMSE)

**Weighting: episode-weighted** (paper Table I). Source: `results/tables/paired_delta.md`
← `paired_delta_latest.json`.

| k | q_val | completion | Δ vs A | Δ vs W | Δ vs LoRA (matched) |
|--:|------:|-----------:|-------:|-------:|--------------------:|
| 8 | 8 | 0.534 | −0.025 [−0.031, −0.019] | −0.028 | −0.022 |
| 32 | 32 | 0.461 | −0.100 | −0.079 | −0.082 |
| 128 | 128 | **0.315** | **−0.251** | **−0.120** | **−0.112** |
| 256 | 128 | 0.243 | −0.322 | −0.048 | −0.060 |
| 2027 | 128 | 0.168 | −0.401 | −0.003 | −0.003 |

No-adapt A ≈ **0.559** ant (`cell_swap_latest.json` / gate).

## Cost claim — `completion_qfull` (no held-out)

From `review_main_latest.json` (b_c=8) + `adapt/cost_ledger.py`:

| k | ant (qfull) | bits | vs W (same k, n_val=0) |
|--:|------------:|-----:|-----------------------:|
| **8** | **0.533** | **0.79 Mbit** | **0.091** |
| 32 | 0.462 | 3.15 Mbit | 0.333 |
| 128 | 0.320 | 12.58 Mbit | ≈1 |

`n_val` policy: qfull=0, q_val=88, W=88. Fair W+val ratios in `results/tables/cost_law.md`.

## When to adapt (Fig. 5 / site diagnostic)

| env | outside energy | spikes_pool @128 | q* (q_val mode) | class |
|-----|---------------:|-----------------:|----------------:|-------|
| E2 | 0.627 | 0 | 0 | don't adapt |
| E3 | 0.395 | 57 | 128 | adapt |
| E4 | 0.537 | 128 | 128 | adapt |

σ² robustness: class unchanged (`sigma_robustness.md`).

## Review suite (paper path)

Gate **PASS** (`review_gate_latest.json`). Active experiments: `main`, `noise`, `quant`.
`review/` lives only under `new_implementation/review/` (`PYTHONPATH=src:new_implementation`).

Random-drop ablation (internal): k=8 → **0.527**, k=32 → **0.465** (`review_tables.md`).

## Bit-width note

| Log | b_c |
|-----|----:|
| `cell_swap_latest.json` (historical freeze) | **16** |
| Cost claim / review_main (cited) | **8** |

After deadline: rerun `02_run_cell_swap.py --b-c 8` → `cell_swap_bc8_latest.json`.

## Fine-tuning log

Only **`baseline_w_latest.json`** (5 E1 seeds, adequate budget). Early single-seed run archived.

## Archive (not paper path)

`new_implementation/archive/` — shrinkage/LW scripts+logs, trace `spike_rule`, Grassmann,
`fig_review_{rule,bits}.pdf`, pre-cleanup `methods.py`, legacy leakage logs.
