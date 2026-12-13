# Headline numbers (extension pass)

## E4 completion vs adequate-budget W (5 E1 seeds)

| k | completion `q_val` | W (5×E1) | target PCA | A |
|--:|-------------------:|---------:|-----------:|--:|
| 8 | 0.534 | 0.559±0.006 | — | 0.559 |
| 32 | 0.461 | 0.539±0.011 | — | 0.559 |
| 128 | 0.315 | 0.438±0.016 | — | 0.559 |
| 256 | **0.243** | 0.291±0.006 | — | 0.559 |
| 1024 | 0.182 | 0.187±0.003 | — | 0.559 |
| 2027 | 0.168 | 0.171±0.000 | **0.168** [0.14,0.19] | 0.559 |

Target PCA episode CI on included test: mean 0.168, 95% CI [0.143, 0.186].

## LoRA-q (mean ant NMSE)

| k | q=4 | q=8 | q=16 | q=32 | completion |
|--:|----:|----:|-----:|-----:|-----------:|
| 128 | 0.525 | 0.498 | 0.468 | 0.442 | **0.315** |
| 256 | 0.506 | 0.474 | 0.436 | 0.374 | **0.243** |

## Fig. 5 — `q*` vs shift (outside energy)

| env | shift | `q*` at k=128 |
|-----|------:|--------------:|
| e2_uma | 0.627 | **0** |
| e3_rma | 0.395 | 128 |
| e4_raymobtime | 0.537 | 128 |

E2: do not adapt. E3: medium shift where completion helps (not `q*=0`).

## `b_c` sweep

8-bit uplink ≈ 16-bit NMSE; uplink cost ×½. Prefer `b_c=8`.
