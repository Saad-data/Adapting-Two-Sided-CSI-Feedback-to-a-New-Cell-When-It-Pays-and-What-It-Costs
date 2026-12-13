"""Frozen constants for the cell-level subspace adaptation paper."""

from __future__ import annotations

E1 = "e1_umi"
E4 = "e4_raymobtime"
RANK = 128
D = 4096  # 2 * 32 * 64 beam–DCT
INCLUSION_LOG10_H2 = -13.0
N_HOLDOUT_EPISODES = 2
HOLDOUT_SEED = 0
SUBSET_SEEDS = (100, 101, 102, 103, 104)
K_GRID = (8, 16, 32, 64, 128, 256, 512, 1024, 2027)
Q_GRID = (0, 2, 4, 8, 16, 32, 64, 128)
BITS_PER_CSI_REPORT = 520  # r*4 + 8 for s_u (paper convention)
P_ENC = 525_010
P_DEC = 528_384
# W downlink: P_ENC * b_w bits at b_w=16 → 8.400160 Mbit ≈ 8.4 Mbit
W_DOWNLINK_BITS_BW16 = P_ENC * 16
