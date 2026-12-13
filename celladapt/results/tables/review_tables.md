# Review experiments (e4_raymobtime, b_c=8, b_w=16)

No adaptation: antenna NMSE 0.5587

## Antenna NMSE (seed-averaged per user)

| k | completion_qval | completion_qrule | completion_qfull | target_pca | ablation_random_drop | shrinkage_val | shrinkage_oracle | grassmann_val | grassmann_oracle |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 8 | 0.5347 | 0.5428 | 0.5328 | 0.8972 | 0.5267 | 0.5269 | 0.5269 | 0.5328 | 0.5328 |
| 16 | 0.5017 | 0.5241 | 0.5017 | 0.8198 | 0.5015 | 0.4945 | 0.4938 | 0.5017 | 0.5016 |
| 32 | 0.4625 | 0.4930 | 0.4625 | 0.6868 | 0.4654 | 0.4474 | 0.4473 | 0.4624 | 0.4623 |
| 64 | 0.3987 | 0.4352 | 0.3987 | 0.5058 | 0.4039 | 0.3833 | 0.3832 | 0.3987 | 0.3983 |
| 128 | 0.3198 | 0.4103 | 0.3198 | 0.3198 | 0.3198 | 0.3196 | 0.3081 | 0.3195 | 0.3193 |
| 256 | 0.2435 | 0.3715 | 0.2435 | 0.2435 | 0.2435 | 0.2433 | 0.2424 | 0.2435 | 0.2435 |
| 512 | 0.2091 | 0.3502 | 0.2091 | 0.2091 | 0.2091 | 0.2085 | 0.2082 | 0.2091 | 0.2091 |
| 1024 | 0.1826 | 0.3309 | 0.1826 | 0.1826 | 0.1826 | – | – | 0.1826 | 0.1826 |
| 2027 | 0.1685 | 0.3170 | 0.1685 | 0.1685 | 0.1685 | – | – | 0.1685 | 0.1685 |

## Paired delta vs no adaptation (user-weighted, episode bootstrap 95% CI)

| k | method | Δ user-wt [CI] | Δ episode-wt [CI] |
|--:|---|---|---|
| 8 | completion_qval | -0.0241 [-0.0302, -0.0181] | -0.0249 [-0.0307, -0.0190] |
| 8 | completion_qrule | -0.0160 [-0.0202, -0.0123] | -0.0172 [-0.0216, -0.0129] |
| 8 | completion_qfull | -0.0259 [-0.0324, -0.0199] | -0.0270 [-0.0330, -0.0208] |
| 8 | target_pca | +0.3384 [+0.3117, +0.3628] | +0.3340 [+0.3113, +0.3593] |
| 8 | ablation_random_drop | -0.0320 [-0.0368, -0.0274] | -0.0316 [-0.0364, -0.0267] |
| 8 | shrinkage_val | -0.0318 [-0.0359, -0.0277] | -0.0306 [-0.0354, -0.0258] |
| 8 | shrinkage_oracle | -0.0319 [-0.0359, -0.0277] | -0.0307 [-0.0354, -0.0260] |
| 8 | grassmann_val | -0.0259 [-0.0324, -0.0199] | -0.0270 [-0.0330, -0.0208] |
| 8 | grassmann_oracle | -0.0259 [-0.0324, -0.0199] | -0.0270 [-0.0330, -0.0208] |
| 16 | completion_qval | -0.0570 [-0.0715, -0.0433] | -0.0570 [-0.0703, -0.0439] |
| 16 | completion_qrule | -0.0347 [-0.0446, -0.0253] | -0.0347 [-0.0440, -0.0256] |
| 16 | completion_qfull | -0.0570 [-0.0715, -0.0433] | -0.0570 [-0.0703, -0.0439] |
| 16 | target_pca | +0.2611 [+0.2266, +0.2932] | +0.2576 [+0.2263, +0.2882] |
| 16 | ablation_random_drop | -0.0573 [-0.0710, -0.0442] | -0.0566 [-0.0697, -0.0440] |
| 16 | shrinkage_val | -0.0642 [-0.0754, -0.0539] | -0.0620 [-0.0737, -0.0510] |
| 16 | shrinkage_oracle | -0.0649 [-0.0755, -0.0553] | -0.0625 [-0.0740, -0.0516] |
| 16 | grassmann_val | -0.0570 [-0.0715, -0.0433] | -0.0570 [-0.0703, -0.0439] |
| 16 | grassmann_oracle | -0.0571 [-0.0715, -0.0434] | -0.0570 [-0.0704, -0.0440] |
| 32 | completion_qval | -0.0962 [-0.1190, -0.0743] | -0.0980 [-0.1168, -0.0789] |
| 32 | completion_qrule | -0.0657 [-0.0841, -0.0483] | -0.0682 [-0.0834, -0.0529] |
| 32 | completion_qfull | -0.0962 [-0.1190, -0.0743] | -0.0980 [-0.1168, -0.0789] |
| 32 | target_pca | +0.1281 [+0.0870, +0.1674] | +0.1243 [+0.0903, +0.1593] |
| 32 | ablation_random_drop | -0.0933 [-0.1182, -0.0692] | -0.0952 [-0.1153, -0.0748] |
| 32 | shrinkage_val | -0.1114 [-0.1293, -0.0938] | -0.1104 [-0.1252, -0.0958] |
| 32 | shrinkage_oracle | -0.1114 [-0.1293, -0.0940] | -0.1106 [-0.1253, -0.0961] |
| 32 | grassmann_val | -0.0963 [-0.1191, -0.0744] | -0.0981 [-0.1169, -0.0791] |
| 32 | grassmann_oracle | -0.0964 [-0.1190, -0.0745] | -0.0981 [-0.1168, -0.0793] |
| 64 | completion_qval | -0.1600 [-0.1878, -0.1338] | -0.1587 [-0.1831, -0.1356] |
| 64 | completion_qrule | -0.1235 [-0.1481, -0.1007] | -0.1243 [-0.1441, -0.1045] |
| 64 | completion_qfull | -0.1600 [-0.1878, -0.1338] | -0.1587 [-0.1831, -0.1356] |
| 64 | target_pca | -0.0529 [-0.0900, -0.0178] | -0.0527 [-0.0847, -0.0216] |
| 64 | ablation_random_drop | -0.1549 [-0.1848, -0.1259] | -0.1554 [-0.1803, -0.1309] |
| 64 | shrinkage_val | -0.1754 [-0.1996, -0.1522] | -0.1735 [-0.1950, -0.1531] |
| 64 | shrinkage_oracle | -0.1755 [-0.1991, -0.1526] | -0.1736 [-0.1946, -0.1535] |
| 64 | grassmann_val | -0.1601 [-0.1877, -0.1339] | -0.1588 [-0.1832, -0.1357] |
| 64 | grassmann_oracle | -0.1604 [-0.1876, -0.1349] | -0.1594 [-0.1830, -0.1368] |
| 128 | completion_qval | -0.2389 [-0.2827, -0.1975] | -0.2456 [-0.2804, -0.2098] |
| 128 | completion_qrule | -0.1484 [-0.1727, -0.1249] | -0.1530 [-0.1752, -0.1309] |
| 128 | completion_qfull | -0.2389 [-0.2827, -0.1975] | -0.2456 [-0.2804, -0.2098] |
| 128 | target_pca | -0.2389 [-0.2827, -0.1975] | -0.2456 [-0.2804, -0.2098] |
| 128 | ablation_random_drop | -0.2389 [-0.2827, -0.1975] | -0.2456 [-0.2804, -0.2098] |
| 128 | shrinkage_val | -0.2391 [-0.2818, -0.1987] | -0.2462 [-0.2812, -0.2107] |
| 128 | shrinkage_oracle | -0.2507 [-0.2862, -0.2162] | -0.2551 [-0.2847, -0.2253] |
| 128 | grassmann_val | -0.2393 [-0.2829, -0.1978] | -0.2462 [-0.2808, -0.2101] |
| 128 | grassmann_oracle | -0.2394 [-0.2823, -0.1987] | -0.2461 [-0.2801, -0.2107] |
| 256 | completion_qval | -0.3152 [-0.3525, -0.2800] | -0.3207 [-0.3546, -0.2881] |
| 256 | completion_qrule | -0.1872 [-0.2173, -0.1578] | -0.1887 [-0.2160, -0.1612] |
| 256 | completion_qfull | -0.3152 [-0.3525, -0.2800] | -0.3207 [-0.3546, -0.2881] |
| 256 | target_pca | -0.3152 [-0.3525, -0.2800] | -0.3207 [-0.3546, -0.2881] |
| 256 | ablation_random_drop | -0.3152 [-0.3525, -0.2800] | -0.3207 [-0.3546, -0.2881] |
| 256 | shrinkage_val | -0.3154 [-0.3526, -0.2804] | -0.3209 [-0.3546, -0.2884] |
| 256 | shrinkage_oracle | -0.3163 [-0.3528, -0.2815] | -0.3217 [-0.3552, -0.2898] |
| 256 | grassmann_val | -0.3152 [-0.3525, -0.2800] | -0.3207 [-0.3546, -0.2881] |
| 256 | grassmann_oracle | -0.3152 [-0.3525, -0.2800] | -0.3207 [-0.3546, -0.2881] |
| 512 | completion_qval | -0.3497 [-0.3874, -0.3154] | -0.3587 [-0.3943, -0.3258] |
| 512 | completion_qrule | -0.2085 [-0.2448, -0.1733] | -0.2120 [-0.2462, -0.1791] |
| 512 | completion_qfull | -0.3497 [-0.3874, -0.3154] | -0.3587 [-0.3943, -0.3258] |
| 512 | target_pca | -0.3497 [-0.3874, -0.3154] | -0.3587 [-0.3943, -0.3258] |
| 512 | ablation_random_drop | -0.3497 [-0.3874, -0.3154] | -0.3587 [-0.3943, -0.3258] |
| 512 | shrinkage_val | -0.3502 [-0.3877, -0.3161] | -0.3592 [-0.3947, -0.3265] |
| 512 | shrinkage_oracle | -0.3505 [-0.3879, -0.3166] | -0.3595 [-0.3948, -0.3269] |
| 512 | grassmann_val | -0.3497 [-0.3874, -0.3154] | -0.3587 [-0.3943, -0.3258] |
| 512 | grassmann_oracle | -0.3497 [-0.3874, -0.3154] | -0.3587 [-0.3943, -0.3258] |
| 1024 | completion_qval | -0.3761 [-0.4103, -0.3459] | -0.3852 [-0.4171, -0.3554] |
| 1024 | completion_qrule | -0.2278 [-0.2649, -0.1951] | -0.2307 [-0.2662, -0.1976] |
| 1024 | completion_qfull | -0.3761 [-0.4103, -0.3459] | -0.3852 [-0.4171, -0.3554] |
| 1024 | target_pca | -0.3761 [-0.4103, -0.3459] | -0.3852 [-0.4171, -0.3554] |
| 1024 | ablation_random_drop | -0.3761 [-0.4103, -0.3459] | -0.3852 [-0.4171, -0.3554] |
| 1024 | grassmann_val | -0.3761 [-0.4103, -0.3459] | -0.3852 [-0.4171, -0.3554] |
| 1024 | grassmann_oracle | -0.3761 [-0.4103, -0.3459] | -0.3852 [-0.4171, -0.3554] |
| 2027 | completion_qval | -0.3903 [-0.4231, -0.3610] | -0.4004 [-0.4314, -0.3712] |
| 2027 | completion_qrule | -0.2418 [-0.2799, -0.2064] | -0.2484 [-0.2845, -0.2150] |
| 2027 | completion_qfull | -0.3903 [-0.4231, -0.3610] | -0.4004 [-0.4314, -0.3712] |
| 2027 | target_pca | -0.3903 [-0.4231, -0.3610] | -0.4004 [-0.4314, -0.3712] |
| 2027 | ablation_random_drop | -0.3903 [-0.4231, -0.3610] | -0.4004 [-0.4314, -0.3712] |
| 2027 | grassmann_val | -0.3903 [-0.4231, -0.3610] | -0.4004 [-0.4314, -0.3712] |
| 2027 | grassmann_oracle | -0.3903 [-0.4231, -0.3610] | -0.4004 [-0.4314, -0.3712] |

## Paired delta vs completion (q by held-out), user-weighted

| k | method | Δ [CI] |
|--:|---|---|
| 8 | completion_qrule | +0.0081 [+0.0050, +0.0112] |
| 8 | completion_qfull | -0.0019 [-0.0030, -0.0008] |
| 8 | target_pca | +0.3625 [+0.3410, +0.3827] |
| 8 | ablation_random_drop | -0.0080 [-0.0106, -0.0054] |
| 8 | shrinkage_val | -0.0078 [-0.0117, -0.0040] |
| 8 | shrinkage_oracle | -0.0078 [-0.0117, -0.0041] |
| 8 | grassmann_val | -0.0019 [-0.0030, -0.0008] |
| 8 | grassmann_oracle | -0.0019 [-0.0030, -0.0008] |
| 16 | completion_qrule | +0.0224 [+0.0170, +0.0278] |
| 16 | completion_qfull | +0.0000 [+0.0000, +0.0000] |
| 16 | target_pca | +0.3181 [+0.2960, +0.3378] |
| 16 | ablation_random_drop | -0.0002 [-0.0019, +0.0015] |
| 16 | shrinkage_val | -0.0072 [-0.0117, -0.0018] |
| 16 | shrinkage_oracle | -0.0079 [-0.0132, -0.0020] |
| 16 | grassmann_val | +0.0000 [+0.0000, +0.0000] |
| 16 | grassmann_oracle | -0.0000 [-0.0001, +0.0000] |
| 32 | completion_qrule | +0.0305 [+0.0249, +0.0363] |
| 32 | completion_qfull | +0.0000 [+0.0000, +0.0000] |
| 32 | target_pca | +0.2244 [+0.2059, +0.2413] |
| 32 | ablation_random_drop | +0.0029 [+0.0005, +0.0056] |
| 32 | shrinkage_val | -0.0151 [-0.0198, -0.0096] |
| 32 | shrinkage_oracle | -0.0152 [-0.0199, -0.0097] |
| 32 | grassmann_val | -0.0001 [-0.0002, +0.0000] |
| 32 | grassmann_oracle | -0.0002 [-0.0003, +0.0001] |
| 64 | completion_qrule | +0.0365 [+0.0314, +0.0422] |
| 64 | completion_qfull | +0.0000 [+0.0000, +0.0000] |
| 64 | target_pca | +0.1071 [+0.0966, +0.1164] |
| 64 | ablation_random_drop | +0.0052 [+0.0017, +0.0086] |
| 64 | shrinkage_val | -0.0154 [-0.0190, -0.0112] |
| 64 | shrinkage_oracle | -0.0155 [-0.0193, -0.0110] |
| 64 | grassmann_val | -0.0000 [-0.0002, +0.0001] |
| 64 | grassmann_oracle | -0.0004 [-0.0011, +0.0004] |
| 128 | completion_qrule | +0.0905 [+0.0707, +0.1114] |
| 128 | completion_qfull | +0.0000 [+0.0000, +0.0000] |
| 128 | target_pca | +0.0000 [+0.0000, +0.0000] |
| 128 | ablation_random_drop | +0.0000 [+0.0000, +0.0000] |
| 128 | shrinkage_val | -0.0002 [-0.0018, +0.0013] |
| 128 | shrinkage_oracle | -0.0118 [-0.0189, -0.0041] |
| 128 | grassmann_val | -0.0004 [-0.0006, -0.0002] |
| 128 | grassmann_oracle | -0.0005 [-0.0014, +0.0004] |
| 256 | completion_qrule | +0.1280 [+0.1136, +0.1418] |
| 256 | completion_qfull | +0.0000 [+0.0000, +0.0000] |
| 256 | target_pca | +0.0000 [+0.0000, +0.0000] |
| 256 | ablation_random_drop | +0.0000 [+0.0000, +0.0000] |
| 256 | shrinkage_val | -0.0002 [-0.0004, -0.0001] |
| 256 | shrinkage_oracle | -0.0011 [-0.0017, -0.0004] |
| 256 | grassmann_val | +0.0000 [+0.0000, +0.0000] |
| 256 | grassmann_oracle | +0.0000 [+0.0000, +0.0000] |
| 512 | completion_qrule | +0.1411 [+0.1306, +0.1511] |
| 512 | completion_qfull | +0.0000 [+0.0000, +0.0000] |
| 512 | target_pca | +0.0000 [+0.0000, +0.0000] |
| 512 | ablation_random_drop | +0.0000 [+0.0000, +0.0000] |
| 512 | shrinkage_val | -0.0006 [-0.0008, -0.0003] |
| 512 | shrinkage_oracle | -0.0009 [-0.0012, -0.0005] |
| 512 | grassmann_val | +0.0000 [+0.0000, +0.0000] |
| 512 | grassmann_oracle | +0.0000 [+0.0000, +0.0000] |
| 1024 | completion_qrule | +0.1483 [+0.1406, +0.1557] |
| 1024 | completion_qfull | +0.0000 [+0.0000, +0.0000] |
| 1024 | target_pca | +0.0000 [+0.0000, +0.0000] |
| 1024 | ablation_random_drop | +0.0000 [+0.0000, +0.0000] |
| 1024 | grassmann_val | +0.0000 [+0.0000, +0.0000] |
| 1024 | grassmann_oracle | +0.0000 [+0.0000, +0.0000] |
| 2027 | completion_qrule | +0.1485 [+0.1397, +0.1571] |
| 2027 | completion_qfull | +0.0000 [+0.0000, +0.0000] |
| 2027 | target_pca | +0.0000 [+0.0000, +0.0000] |
| 2027 | ablation_random_drop | +0.0000 [+0.0000, +0.0000] |
| 2027 | grassmann_val | +0.0000 [+0.0000, +0.0000] |
| 2027 | grassmann_oracle | +0.0000 [+0.0000, +0.0000] |

## Cost ratio vs fine-tuning (cost law, b_w = 16)

| k | b_c | q | completion+val / W+val | rule (no val) / W+val | rule (no val) / W (no val) |
|--:|--:|--:|--:|--:|--:|
| 8 | 8 | 4 | 0.307 | 0.045 | 0.061 |
| 8 | 16 | 4 | 0.455 | 0.054 | 0.088 |
| 16 | 8 | 8 | 0.377 | 0.089 | 0.118 |
| 16 | 16 | 8 | 0.517 | 0.103 | 0.166 |
| 32 | 8 | 16 | 0.489 | 0.170 | 0.222 |
| 32 | 16 | 16 | 0.612 | 0.193 | 0.300 |
| 64 | 8 | 32 | 0.686 | 0.313 | 0.400 |
| 64 | 16 | 32 | 0.771 | 0.343 | 0.500 |
| 128 | 8 | 32 | 0.999 | 0.406 | 0.500 |
| 128 | 16 | 32 | 1.000 | 0.465 | 0.625 |
| 256 | 8 | 32 | 0.999 | 0.533 | 0.625 |
| 256 | 16 | 32 | 1.000 | 0.610 | 0.750 |
| 512 | 8 | 32 | 1.000 | 0.673 | 0.750 |
| 512 | 16 | 32 | 1.000 | 0.747 | 0.850 |
| 1024 | 8 | 32 | 1.000 | 0.795 | 0.850 |
| 1024 | 16 | 32 | 1.000 | 0.851 | 0.917 |
| 2027 | 8 | 32 | 1.000 | 0.882 | 0.916 |
| 2027 | 16 | 32 | 1.000 | 0.918 | 0.955 |

## Spike rule agreement

- e4_raymobtime: outside energy 0.537 (logged 0.537), agreement {'agree_within_one_step_deff=1.0': 0.5121951219512195}
  - k=8 seed=100: q_rule=4 q_val=8 q_test_best=8 spikes=6 sigma2=4.955e-05
  - k=8 seed=101: q_rule=4 q_val=8 q_test_best=8 spikes=7 sigma2=5.495e-05
  - k=8 seed=102: q_rule=4 q_val=4 q_test_best=8 spikes=7 sigma2=5.340e-05
  - k=8 seed=103: q_rule=4 q_val=8 q_test_best=8 spikes=7 sigma2=4.016e-05
  - k=8 seed=104: q_rule=4 q_val=8 q_test_best=8 spikes=6 sigma2=4.329e-05
  - k=16 seed=100: q_rule=8 q_val=16 q_test_best=16 spikes=13 sigma2=6.628e-05
  - k=16 seed=101: q_rule=8 q_val=16 q_test_best=16 spikes=15 sigma2=1.517e-05
  - k=16 seed=102: q_rule=8 q_val=16 q_test_best=16 spikes=15 sigma2=9.394e-06
  - k=16 seed=103: q_rule=8 q_val=16 q_test_best=16 spikes=15 sigma2=1.259e-05
  - k=16 seed=104: q_rule=8 q_val=16 q_test_best=16 spikes=14 sigma2=1.959e-06
  - k=32 seed=100: q_rule=16 q_val=32 q_test_best=32 spikes=31 sigma2=5.459e-07
  - k=32 seed=101: q_rule=16 q_val=32 q_test_best=32 spikes=31 sigma2=1.747e-06
  - k=32 seed=102: q_rule=16 q_val=32 q_test_best=32 spikes=31 sigma2=3.698e-09
  - k=32 seed=103: q_rule=16 q_val=32 q_test_best=32 spikes=31 sigma2=1.226e-07
  - k=32 seed=104: q_rule=16 q_val=32 q_test_best=32 spikes=28 sigma2=1.907e-05
  - k=64 seed=100: q_rule=32 q_val=64 q_test_best=64 spikes=60 sigma2=1.164e-06
  - k=64 seed=101: q_rule=32 q_val=64 q_test_best=64 spikes=59 sigma2=1.228e-05
  - k=64 seed=102: q_rule=32 q_val=64 q_test_best=64 spikes=60 sigma2=7.313e-06
  - k=64 seed=103: q_rule=32 q_val=64 q_test_best=64 spikes=60 sigma2=1.879e-06
  - k=64 seed=104: q_rule=32 q_val=64 q_test_best=64 spikes=56 sigma2=7.335e-06
  - k=128 seed=100: q_rule=32 q_val=128 q_test_best=128 spikes=122 sigma2=5.497e-08
  - k=128 seed=101: q_rule=32 q_val=128 q_test_best=128 spikes=114 sigma2=3.197e-06
  - k=128 seed=102: q_rule=32 q_val=128 q_test_best=128 spikes=118 sigma2=9.896e-07
  - k=128 seed=103: q_rule=32 q_val=128 q_test_best=128 spikes=114 sigma2=2.587e-06
  - k=128 seed=104: q_rule=32 q_val=128 q_test_best=128 spikes=114 sigma2=2.667e-06
  - k=256 seed=100: q_rule=32 q_val=128 q_test_best=128 spikes=221 sigma2=4.031e-07
  - k=256 seed=101: q_rule=32 q_val=128 q_test_best=128 spikes=210 sigma2=1.329e-06
  - k=256 seed=102: q_rule=32 q_val=128 q_test_best=128 spikes=210 sigma2=1.211e-06
  - k=256 seed=103: q_rule=32 q_val=128 q_test_best=128 spikes=211 sigma2=8.129e-07
  - k=256 seed=104: q_rule=32 q_val=128 q_test_best=128 spikes=212 sigma2=1.386e-06
  - k=350 seed=100: q_rule=32 q_val=128 q_test_best=128 spikes=288 sigma2=3.043e-07
  - k=350 seed=101: q_rule=32 q_val=128 q_test_best=128 spikes=276 sigma2=7.760e-07
  - k=350 seed=102: q_rule=64 q_val=128 q_test_best=128 spikes=274 sigma2=7.224e-07
  - k=350 seed=103: q_rule=32 q_val=128 q_test_best=128 spikes=278 sigma2=7.095e-07
  - k=350 seed=104: q_rule=32 q_val=128 q_test_best=128 spikes=281 sigma2=7.604e-07
  - k=512 seed=100: q_rule=32 q_val=128 q_test_best=128 spikes=394 sigma2=2.066e-07
  - k=512 seed=101: q_rule=32 q_val=128 q_test_best=128 spikes=389 sigma2=2.943e-07
  - k=512 seed=102: q_rule=32 q_val=128 q_test_best=128 spikes=381 sigma2=4.078e-07
  - k=512 seed=103: q_rule=32 q_val=128 q_test_best=128 spikes=384 sigma2=3.299e-07
  - k=512 seed=104: q_rule=32 q_val=128 q_test_best=128 spikes=386 sigma2=3.472e-07
  - k=2027 seed=100: q_rule=32 q_val=128 q_test_best=128 spikes=1165 sigma2=1.028e-09
- e2_uma: outside energy 0.627 (logged 0.627), agreement {'agree_within_one_step_deff=1.0': 0.0}
  - k=8 seed=100: q_rule=4 q_val=None q_test_best=0 spikes=7 sigma2=9.812e-05
  - k=8 seed=101: q_rule=4 q_val=None q_test_best=0 spikes=7 sigma2=1.061e-04
  - k=8 seed=102: q_rule=4 q_val=None q_test_best=0 spikes=6 sigma2=1.022e-04
  - k=8 seed=103: q_rule=4 q_val=None q_test_best=0 spikes=7 sigma2=7.501e-05
  - k=8 seed=104: q_rule=4 q_val=None q_test_best=0 spikes=7 sigma2=2.751e-05
  - k=16 seed=100: q_rule=8 q_val=None q_test_best=0 spikes=15 sigma2=3.425e-05
  - k=16 seed=101: q_rule=8 q_val=None q_test_best=0 spikes=11 sigma2=1.104e-04
  - k=16 seed=102: q_rule=8 q_val=None q_test_best=0 spikes=14 sigma2=6.336e-05
  - k=16 seed=103: q_rule=8 q_val=None q_test_best=0 spikes=15 sigma2=4.998e-05
  - k=16 seed=104: q_rule=8 q_val=None q_test_best=0 spikes=11 sigma2=9.943e-05
  - k=32 seed=100: q_rule=16 q_val=None q_test_best=0 spikes=26 sigma2=5.745e-05
  - k=32 seed=101: q_rule=16 q_val=None q_test_best=0 spikes=24 sigma2=9.082e-05
  - k=32 seed=102: q_rule=16 q_val=None q_test_best=0 spikes=29 sigma2=6.011e-05
  - k=32 seed=103: q_rule=16 q_val=None q_test_best=0 spikes=26 sigma2=8.418e-05
  - k=32 seed=104: q_rule=16 q_val=None q_test_best=0 spikes=22 sigma2=9.986e-05
  - k=64 seed=100: q_rule=16 q_val=None q_test_best=0 spikes=45 sigma2=8.593e-05
  - k=64 seed=101: q_rule=32 q_val=None q_test_best=0 spikes=48 sigma2=7.347e-05
  - k=64 seed=102: q_rule=16 q_val=None q_test_best=0 spikes=44 sigma2=8.813e-05
  - k=64 seed=103: q_rule=32 q_val=None q_test_best=0 spikes=54 sigma2=6.210e-05
  - k=64 seed=104: q_rule=32 q_val=None q_test_best=0 spikes=52 sigma2=5.780e-05
  - k=128 seed=100: q_rule=32 q_val=None q_test_best=0 spikes=76 sigma2=8.689e-05
  - k=128 seed=101: q_rule=32 q_val=None q_test_best=2 spikes=75 sigma2=8.488e-05
  - k=128 seed=102: q_rule=32 q_val=None q_test_best=0 spikes=77 sigma2=8.817e-05
  - k=128 seed=103: q_rule=32 q_val=None q_test_best=0 spikes=80 sigma2=8.067e-05
  - k=128 seed=104: q_rule=32 q_val=None q_test_best=0 spikes=79 sigma2=8.018e-05
  - k=256 seed=100: q_rule=32 q_val=None q_test_best=0 spikes=133 sigma2=7.920e-05
  - k=256 seed=101: q_rule=32 q_val=None q_test_best=0 spikes=131 sigma2=7.973e-05
  - k=256 seed=102: q_rule=32 q_val=None q_test_best=0 spikes=138 sigma2=7.524e-05
  - k=256 seed=103: q_rule=32 q_val=None q_test_best=2 spikes=141 sigma2=7.357e-05
  - k=256 seed=104: q_rule=32 q_val=None q_test_best=2 spikes=139 sigma2=7.500e-05
  - k=350 seed=100: q_rule=32 q_val=None q_test_best=4 spikes=179 sigma2=7.059e-05
- e3_rma: outside energy 0.395 (logged 0.395), agreement {'agree_within_one_step_deff=1.0': 0.6451612903225806}
  - k=8 seed=100: q_rule=4 q_val=None q_test_best=8 spikes=7 sigma2=3.180e-05
  - k=8 seed=101: q_rule=4 q_val=None q_test_best=8 spikes=7 sigma2=5.392e-05
  - k=8 seed=102: q_rule=4 q_val=None q_test_best=8 spikes=7 sigma2=2.472e-05
  - k=8 seed=103: q_rule=4 q_val=None q_test_best=8 spikes=7 sigma2=3.494e-05
  - k=8 seed=104: q_rule=4 q_val=None q_test_best=8 spikes=6 sigma2=2.822e-05
  - k=16 seed=100: q_rule=8 q_val=None q_test_best=16 spikes=14 sigma2=1.911e-05
  - k=16 seed=101: q_rule=8 q_val=None q_test_best=16 spikes=14 sigma2=2.196e-05
  - k=16 seed=102: q_rule=8 q_val=None q_test_best=16 spikes=15 sigma2=1.223e-05
  - k=16 seed=103: q_rule=8 q_val=None q_test_best=16 spikes=15 sigma2=2.098e-05
  - k=16 seed=104: q_rule=8 q_val=None q_test_best=16 spikes=13 sigma2=2.560e-05
  - k=32 seed=100: q_rule=16 q_val=None q_test_best=32 spikes=28 sigma2=1.475e-05
  - k=32 seed=101: q_rule=16 q_val=None q_test_best=32 spikes=29 sigma2=1.414e-05
  - k=32 seed=102: q_rule=16 q_val=None q_test_best=32 spikes=28 sigma2=2.430e-05
  - k=32 seed=103: q_rule=16 q_val=None q_test_best=32 spikes=31 sigma2=7.893e-06
  - k=32 seed=104: q_rule=16 q_val=None q_test_best=32 spikes=27 sigma2=2.428e-05
  - k=64 seed=100: q_rule=32 q_val=None q_test_best=64 spikes=56 sigma2=1.294e-05
  - k=64 seed=101: q_rule=32 q_val=None q_test_best=64 spikes=58 sigma2=9.657e-06
  - k=64 seed=102: q_rule=32 q_val=None q_test_best=64 spikes=55 sigma2=1.107e-05
  - k=64 seed=103: q_rule=32 q_val=None q_test_best=64 spikes=57 sigma2=9.994e-06
  - k=64 seed=104: q_rule=32 q_val=None q_test_best=64 spikes=56 sigma2=1.037e-05
  - k=128 seed=100: q_rule=32 q_val=None q_test_best=128 spikes=107 sigma2=6.983e-06
  - k=128 seed=101: q_rule=32 q_val=None q_test_best=128 spikes=111 sigma2=3.534e-06
  - k=128 seed=102: q_rule=32 q_val=None q_test_best=128 spikes=109 sigma2=5.139e-06
  - k=128 seed=103: q_rule=32 q_val=None q_test_best=128 spikes=106 sigma2=6.354e-06
  - k=128 seed=104: q_rule=32 q_val=None q_test_best=128 spikes=109 sigma2=4.659e-06
  - k=256 seed=100: q_rule=32 q_val=None q_test_best=128 spikes=208 sigma2=1.586e-06
  - k=256 seed=101: q_rule=32 q_val=None q_test_best=128 spikes=209 sigma2=1.645e-06
  - k=256 seed=102: q_rule=32 q_val=None q_test_best=128 spikes=208 sigma2=1.586e-06
  - k=256 seed=103: q_rule=32 q_val=None q_test_best=128 spikes=207 sigma2=1.678e-06
  - k=256 seed=104: q_rule=32 q_val=None q_test_best=128 spikes=207 sigma2=1.569e-06
  - k=350 seed=100: q_rule=32 q_val=None q_test_best=128 spikes=278 sigma2=8.316e-07

## Noisy collection (mean over subsets)

| SNR | k | rule | held-out | q_full | target PCA | spikes |
|--|--:|--:|--:|--:|--:|--:|
| 0.0 | 8 | 0.5483 | 0.5453 | 0.5451 | 0.9094 | 6.6 |
| 0.0 | 32 | 0.5063 | 0.4986 | 0.4986 | 0.7281 | 26.2 |
| 0.0 | 128 | 0.4246 | 0.3997 | 0.4188 | 0.4188 | 76.4 |
| 0.0 | 256 | 0.3823 | 0.2947 | 0.2947 | 0.2947 | 117.2 |
| 10.0 | 8 | 0.5446 | 0.5367 | 0.5346 | 0.8984 | 6.6 |
| 10.0 | 32 | 0.4948 | 0.4674 | 0.4674 | 0.6925 | 30.4 |
| 10.0 | 128 | 0.4121 | 0.3400 | 0.3400 | 0.3400 | 102.2 |
| 10.0 | 256 | 0.3725 | 0.2489 | 0.2489 | 0.2489 | 170.0 |
| 20.0 | 8 | 0.5428 | 0.5337 | 0.5317 | 0.8972 | 6.6 |
| 20.0 | 32 | 0.4940 | 0.4626 | 0.4626 | 0.6872 | 30.4 |
| 20.0 | 128 | 0.4102 | 0.3205 | 0.3205 | 0.3205 | 113.2 |
| 20.0 | 256 | 0.3713 | 0.2434 | 0.2434 | 0.2434 | 201.6 |
| clean | 8 | 0.5440 | 0.5343 | 0.5320 | 0.8970 | 6.6 |
| clean | 32 | 0.4938 | 0.4606 | 0.4606 | 0.6848 | 30.4 |
| clean | 128 | 0.4101 | 0.3149 | 0.3149 | 0.3149 | 116.4 |
| clean | 256 | 0.3715 | 0.2428 | 0.2428 | 0.2428 | 212.8 |

## Basis quantization

| k | b_w | decoder | NMSE | orth err | broadcast bits |
|--:|--:|---|--:|--:|--:|
| 8 | 4 | reorth | 0.5389 | 6.57e-01 | 118015 |
| 8 | 4 | transpose | 0.5415 | 6.57e-01 | 118015 |
| 8 | 6 | reorth | 0.5355 | 1.76e-01 | 176998 |
| 8 | 6 | transpose | 0.5357 | 1.76e-01 | 176998 |
| 8 | 8 | reorth | 0.5344 | 4.21e-02 | 235980 |
| 8 | 8 | transpose | 0.5345 | 4.21e-02 | 235980 |
| 8 | 12 | reorth | 0.5343 | 2.50e-03 | 353945 |
| 8 | 12 | transpose | 0.5343 | 2.50e-03 | 353945 |
| 8 | 16 | reorth | 0.5343 | 1.58e-04 | 471910 |
| 8 | 16 | transpose | 0.5343 | 1.58e-04 | 471910 |
| 8 | float | reorth | 0.5343 | 4.29e-14 | 943769 |
| 8 | float | transpose | 0.5343 | 4.29e-14 | 943769 |
| 32 | 4 | reorth | 0.4798 | 1.27e+00 | 524512 |
| 32 | 4 | transpose | 0.4884 | 1.27e+00 | 524512 |
| 32 | 6 | reorth | 0.4644 | 2.91e-01 | 786656 |
| 32 | 6 | transpose | 0.4649 | 2.91e-01 | 786656 |
| 32 | 8 | reorth | 0.4610 | 6.53e-02 | 1048800 |
| 32 | 8 | transpose | 0.4611 | 6.53e-02 | 1048800 |
| 32 | 12 | reorth | 0.4606 | 4.01e-03 | 1573088 |
| 32 | 12 | transpose | 0.4606 | 4.01e-03 | 1573088 |
| 32 | 16 | reorth | 0.4606 | 2.45e-04 | 2097376 |
| 32 | 16 | transpose | 0.4606 | 2.45e-04 | 2097376 |
| 32 | float | reorth | 0.4606 | 3.64e-14 | 4194528 |
| 32 | float | transpose | 0.4606 | 3.64e-14 | 4194528 |
| 128 | 4 | reorth | 0.3624 | 1.99e+00 | 2098048 |
| 128 | 4 | transpose | 0.3851 | 1.99e+00 | 2098048 |
| 128 | 6 | reorth | 0.3220 | 4.62e-01 | 3146624 |
| 128 | 6 | transpose | 0.3235 | 4.62e-01 | 3146624 |
| 128 | 8 | reorth | 0.3156 | 1.12e-01 | 4195200 |
| 128 | 8 | transpose | 0.3157 | 1.12e-01 | 4195200 |
| 128 | 12 | reorth | 0.3149 | 6.83e-03 | 6292352 |
| 128 | 12 | transpose | 0.3149 | 6.83e-03 | 6292352 |
| 128 | 16 | reorth | 0.3149 | 4.27e-04 | 8389504 |
| 128 | 16 | transpose | 0.3149 | 4.27e-04 | 8389504 |
| 128 | float | reorth | 0.3149 | 2.03e-14 | 16778112 |
| 128 | float | transpose | 0.3149 | 2.03e-14 | 16778112 |
