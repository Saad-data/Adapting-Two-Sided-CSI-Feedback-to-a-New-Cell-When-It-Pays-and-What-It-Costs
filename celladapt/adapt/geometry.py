"""Geometry of E1→E4 transfer (closed-form diagnostics)."""

from __future__ import annotations

from typing import Any

import numpy as np

from adapt.constants import RANK
from adapt.subspace_swap import (
    fixed_rank_swap,
    orthonormal_basis_from_svd,
    projector_nmse,
    source_energies,
    unit_normalize,
)


def principal_angles_deg(V_a: np.ndarray, V_b: np.ndarray) -> np.ndarray:
    """Principal angles (degrees) between column spaces of V_a, V_b."""
    # Cosines = singular values of V_aᵀ V_b
    M = V_a.T @ V_b
    s = np.linalg.svd(M, compute_uv=False)
    s = np.clip(s, 0.0, 1.0)
    return np.degrees(np.arccos(s))


def decoder_span_floor(V: np.ndarray, X: np.ndarray) -> dict[str, float]:
    """Mean per-user NMSE of projector VVᵀ (= U bound for orthonormal codec)."""
    nmse = projector_nmse(V, X)
    Xu = unit_normalize(X)
    outside = 1.0 - np.sum((Xu @ V) ** 2, axis=1)  # energy outside span on unit sphere
    return {
        "mean_transform_nmse": float(np.mean(nmse)),
        "mean_outside_energy_unit": float(np.mean(outside)),
        "median_transform_nmse": float(np.median(nmse)),
    }


def residual_spectrum(V: np.ndarray, X: np.ndarray, n_keep: int = 256) -> dict[str, Any]:
    """Eigenvalues of residual Gram on unit-normalized X after projecting out V."""
    Xu = unit_normalize(X)
    R = Xu - (Xu @ V) @ V.T
    # Economy SVD of R
    _, s, _ = np.linalg.svd(R, full_matrices=False)
    s = s[:n_keep]
    return {
        "singular_values": s.astype(np.float64),
        "eigenvalues": (s**2 / max(len(Xu), 1)).astype(np.float64),
        "n": int(len(Xu)),
    }


def g_bound_nmse(V: np.ndarray, X_train: np.ndarray, X_eval: np.ndarray) -> float:
    """G = ridge least-squares decoder on a frozen encoder We = Vᵀ.

    Sole definition used in this paper:
      Z = X_train V,
      Wd = X_trainᵀ Z (ZᵀZ + λI)⁻¹ with λ = 1e-6 · tr(ZᵀZ)/r,
      reconstruct X̂ = (X_eval V) Wdᵀ,
      report mean per-user transform NMSE.
    """
    Xt = np.asarray(X_train, dtype=np.float64).reshape(len(X_train), -1)
    Xe = np.asarray(X_eval, dtype=np.float64).reshape(len(X_eval), -1)
    Z = Xt @ V
    gram = Z.T @ Z
    lam = 1e-6 * float(np.trace(gram) / max(gram.shape[0], 1))
    Wd = Xt.T @ Z @ np.linalg.inv(gram + lam * np.eye(V.shape[1]))  # (D, r)
    rec = (Xe @ V) @ Wd.T
    num = np.sum((Xe - rec) ** 2, axis=1)
    den = np.sum(Xe**2, axis=1) + 1e-30
    return float(np.mean(num / den))


def oracle_swap_curve(
    V: np.ndarray,
    X_fit: np.ndarray,
    X_eval: np.ndarray,
    q_grid: list[int] | tuple[int, ...],
) -> list[dict[str, Any]]:
    """Population (oracle) swap: estimate directions on X_fit, score on X_eval."""
    rows = []
    for q in q_grid:
        out = fixed_rank_swap(V, X_fit, int(q), unit_norm=True)
        nmse = projector_nmse(out["V"], X_eval)
        rows.append(
            {
                "q": int(q),
                "mean_transform_nmse": float(np.mean(nmse)),
                "G_hat_insample": float(out["G_hat"]),
                "dropped_idx": out["dropped_idx"],
            }
        )
    return rows


def characterize(
    V_e1: np.ndarray,
    X_e1_train: np.ndarray,
    X_e4_fit: np.ndarray,
    X_e4_eval: np.ndarray,
    q_grid: list[int] | tuple[int, ...],
) -> dict[str, Any]:
    V_e4 = orthonormal_basis_from_svd(X_e4_fit, RANK)
    angles = principal_angles_deg(V_e1, V_e4)
    floor = decoder_span_floor(V_e1, X_e4_eval)
    e = source_energies(V_e1, unit_normalize(X_e4_fit))
    spec = residual_spectrum(V_e1, X_e4_fit)
    g = g_bound_nmse(V_e1, X_e4_fit, X_e4_eval)
    a_nmse = float(np.mean(projector_nmse(V_e1, X_e4_eval)))
    e4_nmse = float(np.mean(projector_nmse(V_e4, X_e4_eval)))
    curve = oracle_swap_curve(V_e1, X_e4_fit, X_e4_eval, q_grid)
    return {
        "principal_angles_deg": {
            "min": float(angles.min()),
            "median": float(np.median(angles)),
            "max": float(angles.max()),
            "mean": float(angles.mean()),
            "all": angles.astype(float).tolist(),
        },
        "A_transform_nmse": a_nmse,
        "U_bound_transform_nmse": floor["mean_transform_nmse"],
        "G_bound_transform_nmse": g,
        "E4_PCA_transform_nmse": e4_nmse,
        "decoder_span_floor": floor,
        "source_energies_on_e4": {
            "min": float(e.min()),
            "median": float(np.median(e)),
            "max": float(e.max()),
            "sorted_asc": np.sort(e).astype(float).tolist(),
        },
        "residual_spectrum": {
            "top16_eigenvalues": spec["eigenvalues"][:16].tolist(),
            "n_fit": spec["n"],
        },
        "oracle_swap_curve": curve,
        "n_e1_train": int(len(X_e1_train)),
        "n_e4_fit": int(len(X_e4_fit)),
        "n_e4_eval": int(len(X_e4_eval)),
    }
