# Paper notes

ICCII 2026. Title: Adapting Two-Sided CSI Feedback to a New Cell: When It Pays and What It Costs.

Uplink is 8 bits per coefficient, broadcast weights are 16 bits. W and LoRA are trained on unquantized channels. Intervals are paired episode bootstrap (2000 resamples, 16 E4 test episodes). The cell update used in the cost plots is *q* = min(*k*, *r*), with no held-out users. Held-out *q*\* matched that choice in 39 of 41 cells.

## Table I

| Site | Scenario | Users | Outside energy | NMSE of A |
|------|----------|------:|---------------:|----------:|
| E1 | Sionna UMi, 3.5 GHz | 1400 / 300 / 300 | 0.502 | — |
| E2 | Sionna UMa | 280 / 70 / 75 | 0.627 | 0.694 |
| E3 | Sionna RMa | 280 / 70 / 75 | 0.395 | 0.404 |
| E4 | Raymobtime s007, 2.8 GHz | 2027 / 88 / 1007 | 0.537 | 0.559 |

E4: 12728 snapshots, 50 episodes, 30 train / 16 test, 4 episodes unused. Keep users with log10 of ||H||^2 at least -13. The 88 held-out users are two training episodes. A draw of *k* users uses max(2, ceil(*k*/40)) training episodes. Array 8x8, 256 subcarriers, 32 beams, DCT length 64, so *D* = 4096 and *r* = 128. Mean retained energy on the E4 test set is 0.947.

## Table II and Fig. 1

Antenna NMSE, and single-user SE at 10 dB. A is 0.559 NMSE and 7.83 bit/s/Hz. Perfect CSI is 9.24. SE uses *q* = min(*k*, *r*).

| k | W | LoRA | Completion | SE |
|--:|----:|-----:|-----------:|---:|
| 8 | 0.559 | — | 0.535 | 8.01 |
| 32 | 0.539 | — | 0.462 | 8.22 |
| 128 | 0.438 | 0.424 | 0.320 | 8.61 |
| 256 | 0.291 | 0.303 | 0.244 | 8.81 |
| 1024 | 0.187 | — | 0.183 | 8.93 |
| 2027 | 0.171 | — | 0.169 | 8.95 |

Paired delta of completion against A, from the paper:

| k | delta vs A |
|--:|------------|
| 8 | -0.025 [-0.031, -0.019] |
| 32 | -0.098 [-0.117, -0.079] |
| 128 | -0.246 [-0.279, -0.209] |
| 256 | -0.321 [-0.355, -0.286] |
| 1024 | -0.385 [-0.418, -0.354] |
| 2027 | -0.400 [-0.432, -0.368] |

SE gain of completion over W is +0.15 at k=8, about +0.26 at k=32 and 128, +0.11 at k=256, +0.010 at k=1024, and +0.004 at k=2027 (that last interval covers zero).

At k=8 the five subsets sit between 0.520 and 0.543. Resampling the subsets together with the test episodes widens the k=8 interval by 1.75, to [-0.036, -0.015].

Random drops: 0.529 at k=8 and 0.465 at k=32, next to 0.533 and 0.462 for weakest-first. Target PCA is 0.897 at k=8 and 0.687 at k=32.

Section III. On E4 test users the autoencoder and rank-128 PCA both have mean error 0.537, correlation above 0.999, and 99.8% of the autoencoder output energy lies in the PCA subspace. Median principal angle between the source and target PCA subspaces is 49.4 degrees. Transform NMSE: unadapted and the encoder-only bound 0.537, ridge decoder on the 2115 included training users 0.294, target PCA 0.122.

## Table III, Fig. 2, Table IV

k=128, mean and range over five subsets.

| Site | Residual energy | Norm. eff. rank | q* |
|------|----------------:|----------------:|---:|
| E2 | 0.612 [0.607, 0.615] | 0.771 [0.764, 0.781] | 0 |
| E3 | 0.361 [0.351, 0.373] | 0.424 [0.405, 0.437] | 128 |
| E4 | 0.553 [0.517, 0.593] | 0.314 [0.248, 0.341] | 128 |

From k=16 up, the lowest E2 effective rank stays above the highest E3 and E4 values (0.89 vs 0.84 at k=16). At k=8 the ranges overlap.

CV on the collected users, one episode per fold, q = min(k_train, r), six budgets from 8 to 256, five subsets:

| Site | Correct | Regret mean / max | Always-adapt max | Never-adapt max |
|------|--------:|------------------:|-----------------:|----------------:|
| E2 | 30/30 | 0.000 / 0.000 | 0.116 | 0.000 |
| E3 | 29/30 | 0.000 / 0.001 | 0.001 | 0.189 |
| E4 | 27/30 | 0.009 / 0.100 | 0.000 | 0.315 |

86 of 90 calls match the better fixed action. E2 is never adapted. The three E4 mistakes are at k=16 and 32.

## Fig. 3

k=8, q = min(k, r): completion NMSE 0.533 at 0.79 Mbit. Fine-tuning on the same k is 8.66 Mbit, ratio 0.091. If both also pay for the 88 held-out users: 3.67 vs 11.55 Mbit, ratio 0.32. Ratio 0.33 at k=32 and 1.0 at k=128. CV TL-PCA at k=8 is 8.7 Mbit because it broadcasts the full basis. Below 6 Mbit the only method under the unadapted line is completion (about 0.03 to 0.10). Collecting at 16 bits changes NMSE by at most 0.009.

0 dB collection noise at k=256: 0.244 goes to 0.295. A is still 0.559.

## Scripts

```
src/csixenv/transforms.py                         beam-DCT and inverse
src/csixenv/eval/deployment.py                    antenna NMSE
src/csixenv/baselines/pca.py                      V_s
src/csixenv/models/autoencoder.py                 source codec
scripts/train.py                                  train it
scripts/generate_sionna.py                        E1, E2, E3
scripts/generate_raymobtime.py                    E4
scripts/preprocess.py                             fit beams, scale, PCA
scripts/freeze_data.sh                            remanifest

celladapt/adapt/subspace_swap.py         completion
celladapt/adapt/geometry.py              encoder-only bound, ridge decoder
celladapt/adapt/cost_ledger.py           bits
celladapt/adapt/lora.py                  LoRA
celladapt/scripts/run_finetune.py   fine-tuning
celladapt/scripts/run_lora.py
celladapt/scripts/run_paired_delta.py
celladapt/scripts/run_large_k.py
celladapt/scripts/run_geometry.py
celladapt/scripts/run_sites.py E2, E3
celladapt/scripts/run_uplink_bits.py     8 vs 16 bit uplink
celladapt/scripts/export_finetune_recon.py      W channels for the SE plot
celladapt/review/run_kuser_diag.py       Fig. 2
celladapt/review/run_cv_decide.py        Table IV
celladapt/review/run_tlpca.py            TL-PCA
celladapt/review/plot_cost_accuracy.py   Fig. 3 table
celladapt/review/run_rate.py             SE
celladapt/review/run_ae_vs_pca.py        Section III
celladapt/review/plot_figures.py
```

```bash
python -m review.run_review --exp noise --bc 8
python -m review.run_review --exp quant --bc 8
```

The decision in the paper is the CV test above. The spike-count and sigma scripts are in `celladapt/archive/off_paper_scripts/`. Shrinkage runs are in `celladapt/archive/review_extensions/`.
