# Cost law (criterion 3)

**Canonical numbers live in `docs/STATUS.md`.** This file is the regenerated ledger.

Held-out policy (`adapt/cost_ledger.py`, E4):

| method | n_val |
|--------|------:|
| `completion_qfull` (`q = min(k,r)`) | **0** |
| `completion_qval` | **88** |
| fine-tuning W | **88** |

## Paper claim at `b_c=8`, `b_w=16` (closed form, index bits omitted)

Comparing protocols on the **same uplink collection size k** (n_val=0 on both):

| k | qfull bits | W bits (n_val=0) | qfull/W |
|--:|-----------:|-----------------:|--------:|
| 8 | 786,432 | 8,662,304 | 0.091 |
| 32 | 3,145,728 | 9,448,736 | 0.333 |
| 128 | 12,582,912 | 12,594,464 | 0.999 |

**k=8 headline:** completion_qfull antenna NMSE **0.533** (`review_main_latest.json`) for **0.79 Mbit**, ratio vs W **0.091**.

## Fair comparison charging held-out for W / q_val

| k | qfull (n_val=0) | qval if q=k (n_val=88) | W (n_val=88) | qfull/W_fair |
|--:|----------------:|----------------------:|-------------:|-------------:|
| 8 | 786,432 | 3,670,016 | 11,545,888 | 0.068 |
| 32 | 3,145,728 | 6,029,312 | 12,332,320 | 0.255 |
| 128 | 12,582,912 | 15,466,496 | 15,478,048 | 0.813 |

## Uplink `b_c` sweep (from `bc_sweep_latest.json`)

| k | b_c=8 | b_c=16 | Δ |
|--:|------:|-------:|--:|
| 32 | 0.466 | 0.461 | +0.005 |
| 128 | 0.324 | 0.315 | +0.009 |
| 256 | 0.250 | 0.243 | +0.007 |
| 1024 | 0.185 | 0.182 | +0.003 |

Prefer `b_c=8`. Label every log with `b_c` (see `cell_swap_bc{b_c}_latest.json`).

