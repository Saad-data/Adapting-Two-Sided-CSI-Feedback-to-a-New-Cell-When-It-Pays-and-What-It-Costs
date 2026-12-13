"""End-to-end bit accounting for cell-level vs per-UE protocols.

Held-out channels used to choose a free parameter are charged on the uplink
via ``n_val`` (E4 default: 88 users for q_val / fine-tuning early-stop;
0 for completion_qfull = q = min(k, r)).
"""

from __future__ import annotations

import math
from typing import Any

from adapt.constants import (
    BITS_PER_CSI_REPORT,
    D,
    P_DEC,
    P_ENC,
    RANK,
    W_DOWNLINK_BITS_BW16,
)

# E4 held-out episode users (episodes 34, 41).
N_VAL_E4 = 88


def swap_total_bits_k_le_r(
    k: int,
    *,
    b_c: int = 8,
    b_w: int = 16,
    n_val: int = 0,
) -> int:
    """Exact law when q*=k ≤ r: total = (k+n_val)·4096·b_c + k·4096·b_w.

    Index bits omitted. ``n_val=0`` for completion_qfull; ``n_val=88`` when
    q is chosen on held-out users.
    """
    up = (int(k) + int(n_val)) * D * int(b_c)
    down = int(k) * D * int(b_w)
    return up + down


def w_total_bits(
    k: int,
    *,
    b_c: int = 8,
    b_w: int = 16,
    p_enc: int = P_ENC,
    n_val: int = N_VAL_E4,
) -> int:
    """Exact law: total = (k+n_val)·4096·b_c + P_enc·b_w (8.4 Mbit at b_w=16).

    Fine-tuning uses held-out for early stopping, so default n_val=88 on E4.
    """
    return (int(k) + int(n_val)) * D * int(b_c) + int(p_enc) * int(b_w)


def cost_law_table(
    ks: tuple[int, ...] = (8, 32, 128),
    *,
    b_c: int = 8,
    b_w: int = 16,
    n_val_qval: int = N_VAL_E4,
    n_val_qfull: int = 0,
    n_val_w: int = N_VAL_E4,
) -> list[dict[str, Any]]:
    """Citation table for criterion 3 — charges held-out where applicable."""
    rows = []
    for k in ks:
        qfull = swap_total_bits_k_le_r(k, b_c=b_c, b_w=b_w, n_val=n_val_qfull)
        qval = (
            (int(k) + int(n_val_qval)) * D * int(b_c)
            + int(k) * D * int(b_w)  # law when q_val = k ≤ r
        )
        ww = w_total_bits(k, b_c=b_c, b_w=b_w, n_val=n_val_w)
        rows.append(
            {
                "k": int(k),
                "b_c": int(b_c),
                "b_w": int(b_w),
                "n_val_completion_qfull": int(n_val_qfull),
                "n_val_completion_qval": int(n_val_qval),
                "n_val_w": int(n_val_w),
                "completion_qfull_total_bits": qfull,
                "completion_qval_total_bits_if_q_eq_k": qval,
                "w_total_bits": ww,
                "qfull_over_w": float(qfull / max(ww, 1)),
                "qval_over_w": float(qval / max(ww, 1)),
                "w_downlink_mbits": W_DOWNLINK_BITS_BW16 / 1e6 if b_w == 16 else (P_ENC * b_w) / 1e6,
            }
        )
    return rows


def cell_swap_cost(
    k: int,
    q: int,
    *,
    b_c: int = 16,
    b_w: int = 16,
    N: int = 100,
    r: int = RANK,
    n_val: int = 0,
) -> dict[str, Any]:
    """Uplink collection of x (+ optional held-out) + downlink broadcast of q directions."""
    uplink = (int(k) + int(n_val)) * D * int(b_c)
    idx_bits = int(math.ceil(math.log2(max(r, 2))))
    downlink = int(q) * (D * int(b_w) + idx_bits)
    total = uplink + downlink
    per_ue = total / max(int(N), 1)
    law_k_le_r = (
        swap_total_bits_k_le_r(k, b_c=b_c, b_w=b_w, n_val=n_val)
        if int(q) == int(k) and k <= r
        else None
    )
    return {
        "protocol": "cell_swap",
        "k": int(k),
        "q": int(q),
        "b_c": int(b_c),
        "b_w": int(b_w),
        "n_val": int(n_val),
        "N": int(N),
        "uplink_bits": uplink,
        "downlink_bits": downlink,
        "total_bits": total,
        "per_ue_bits": float(per_ue),
        "csi_report_equiv_per_ue": float(per_ue / BITS_PER_CSI_REPORT),
        "law_total_bits_k_le_r": law_k_le_r,
    }


def cell_w_cost(
    k: int,
    *,
    b_c: int = 16,
    b_w: int = 16,
    N: int = 100,
    p_enc: int = P_ENC,
    n_val: int = N_VAL_E4,
) -> dict[str, Any]:
    """Collection (+ held-out for early-stop) + broadcast full encoder (cell-level W)."""
    uplink = (int(k) + int(n_val)) * D * int(b_c)
    downlink = int(p_enc) * int(b_w)
    total = uplink + downlink
    per_ue = total / max(int(N), 1)
    return {
        "protocol": "cell_W",
        "k": int(k),
        "b_c": int(b_c),
        "b_w": int(b_w),
        "n_val": int(n_val),
        "N": int(N),
        "uplink_bits": uplink,
        "downlink_bits": downlink,
        "total_bits": total,
        "per_ue_bits": float(per_ue),
        "csi_report_equiv_per_ue": float(per_ue / BITS_PER_CSI_REPORT),
        "law_total_bits": w_total_bits(k, b_c=b_c, b_w=b_w, p_enc=p_enc, n_val=n_val),
    }


def per_ue_ft_cost(*, b_w: int = 16, p_dec: int = P_DEC) -> dict[str, Any]:
    """2501-style: each UE ships decoder updates on the uplink."""
    bits = int(p_dec) * int(b_w)
    return {
        "protocol": "per_ue_FT",
        "uplink_bits": bits,
        "downlink_bits": 0,
        "total_bits": bits,
        "per_ue_bits": float(bits),
        "csi_report_equiv_per_ue": float(bits / BITS_PER_CSI_REPORT),
    }


def summarize_cost(
    k: int,
    q: int,
    *,
    b_c: int = 16,
    b_w: int = 16,
    Ns: tuple[int, ...] = (10, 100, 1000),
    n_val: int = 0,
) -> dict[str, Any]:
    return {
        "cell_swap": {
            str(N): cell_swap_cost(k, q, b_c=b_c, b_w=b_w, N=N, n_val=n_val) for N in Ns
        },
        "cell_W": {str(N): cell_w_cost(k, b_c=b_c, b_w=b_w, N=N) for N in Ns},
        "per_ue_FT": per_ue_ft_cost(b_w=b_w),
        "n_val": int(n_val),
    }
