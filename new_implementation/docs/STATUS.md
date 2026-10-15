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

## Main paired Δ (E4, antenna NMSE) — **b_c = 8**

**Weighting: episode-weighted** (paper Table I).  
Logs: `cell_swap_bc8_latest.json`, `paired_delta_bc8_latest.json`, `paired_delta.md`.  
W/LoRA still train on **unquantized** channels (stated in caption).

| k | q_val | qval ant | qfull ant | Δ qval−A | Δ qfull−A | Δ qval−W | Δ qfull−W |
|--:|------:|---------:|----------:|---------:|----------:|---------:|----------:|
| 8 | 8 | 0.5347 | 0.5328 | −0.0249 [−0.0307, −0.0188] | −0.0270 [−0.0333, −0.0207] | −0.0277 [−0.0315, −0.0238] | −0.0298 [−0.0341, −0.0254] |
| 16 | 16 | 0.5017 | 0.5017 | −0.0570 [−0.0700, −0.0438] | −0.0570 [−0.0714, −0.0441] | −0.0526 [−0.0615, −0.0439] | −0.0526 [−0.0613, −0.0439] |
| 32 | 32 | 0.4625 | 0.4625 | −0.0980 [−0.1173, −0.0789] | −0.0980 [−0.1165, −0.0786] | −0.0768 [−0.0864, −0.0669] | −0.0768 [−0.0866, −0.0671] |
| 64 | 64 | 0.3987 | 0.3987 | −0.1587 [−0.1833, −0.1344] | −0.1587 [−0.1836, −0.1359] | −0.1265 [−0.1329, −0.1195] | −0.1265 [−0.1331, −0.1196] |
| 128 | 128 | **0.3198** | **0.3198** | **−0.2456 [−0.2787, −0.2085]** | −0.2456 [−0.2798, −0.2087] | **−0.1148 [−0.1220, −0.1082]** | −0.1148 [−0.1219, −0.1081] |
| 256 | 128 | 0.2435 | 0.2435 | −0.3207 [−0.3550, −0.2857] | −0.3207 [−0.3547, −0.2857] | −0.0469 [−0.0573, −0.0376] | −0.0469 [−0.0575, −0.0375] |
| 512 | 128 | 0.2091 | 0.2091 | −0.3587 [−0.3945, −0.3249] | −0.3587 [−0.3951, −0.3233] | −0.0119 [−0.0166, −0.0087] | −0.0119 [−0.0164, −0.0085] |
| 1024 | 128 | 0.1826 | 0.1826 | −0.3852 [−0.4177, −0.3543] | −0.3852 [−0.4181, −0.3541] | −0.0034 [−0.0044, −0.0026] | −0.0034 [−0.0044, −0.0026] |
| 2027 | 128 | 0.1685 | 0.1685 | −0.4004 [−0.4316, −0.3682] | −0.4004 [−0.4330, −0.3699] | −0.0037 [−0.0056, −0.0021] | −0.0037 [−0.0055, −0.0022] |

No-adapt A = **0.5587**. k=8 qval subset range: **0.5198 – 0.5431** (seeds 100–104).

Matches `review_main_latest.json` qval to &lt; 1e-6 after aligning uplink quantizer to per-row max-abs.

## Cost claim — `completion_qfull` (no held-out)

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
| `cell_swap_bc16_latest.json` (historical) | 16 |
| `cell_swap_bc8_latest.json` / `cell_swap_latest.json` (paper) | **8** |
| `paired_delta_bc8_latest.json` | **8** |

Gate: `python -m review.gate --log cell_swap_bc16_latest.json` (completion-row check is unquantized; checks 1–2 confirm A=0.5587 and identity &lt;1e-6).
## Fine-tuning log

Only **`baseline_w_latest.json`** (5 E1 seeds, adequate budget). Early single-seed run archived.

## Archive (not paper path)

`new_implementation/archive/` — shrinkage/LW scripts+logs, trace `spike_rule`, Grassmann,
`fig_review_{rule,bits}.pdf`, pre-cleanup `methods.py`, legacy leakage logs.
