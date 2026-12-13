"""Site-level residual spike diagnostic (BBP spike count → q_site_cap).

Site-level diagnostic computed on the whole collectable pool. Not a k-user
selection rule; uses more data than a cell collects.

Default: estimate residual eigenvalues on the full collect pool (stable bulk),
then at each k apply threshold 1+√(D/k_eff) and set
q_site_cap = min(#spikes_pool, k, r).

σ² estimator: median over the eigenvalues returned by the economy SVD of the
residual (length = min(n_pool, D)). Those are the nonzero sample eigenvalues;
the D−n_pool trailing population directions contribute zero and are not in
the SVD output.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from adapt.constants import D, Q_GRID, RANK
from adapt.subspace_swap import unit_normalize


def design_effect_k_eff(k: int, m: float, kappa: float) -> float:
    """k_eff = k / (1 + (m-1)κ)."""
    return float(k) / max(1.0 + (float(m) - 1.0) * float(kappa), 1e-12)


def residual_eigenvalues(V: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Descending residual eigenvalues λ_i = σ_i²(R)/n after projecting out V.

    Economy SVD returns exactly the nonzero sample eigenvalues (length ≤ n).
    """
    Xu = unit_normalize(X)
    R = Xu - (Xu @ V) @ V.T
    s = np.linalg.svd(R, compute_uv=False)
    return (s**2) / max(len(Xu), 1)


def effective_rank(lam: np.ndarray) -> float:
    """(Σλ)² / Σλ² (Roy & Vetterli)."""
    lam = np.asarray(lam, dtype=np.float64)
    lam = lam[lam > 0]
    if lam.size == 0:
        return 0.0
    return float(np.sum(lam) ** 2) / max(float(np.sum(lam**2)), 1e-30)


def snap_to_q_grid(q: int, grid: tuple[int, ...] | list[int] = Q_GRID) -> int:
    g = sorted(int(x) for x in grid)
    return min(g, key=lambda x: (abs(x - int(q)), x))


def within_one_grid_step(
    q_a: int, q_b: int, grid: tuple[int, ...] | list[int] = Q_GRID
) -> bool:
    g = sorted(int(x) for x in grid)
    qa = snap_to_q_grid(q_a, g) if q_a not in g else int(q_a)
    qb = snap_to_q_grid(q_b, g) if q_b not in g else int(q_b)
    return abs(g.index(qa) - g.index(qb)) <= 1


def bulk_level(lam: np.ndarray, how: str = "median") -> float:
    """Estimate residual bulk level σ².

    - ``median``: median of all eigenvalues from the economy SVD (default).
      These are the nonzero sample eigenvalues; zeros from the null space
      are not present in ``lam``.
    - ``trimmed_mean_lower_half``: 10%-trimmed mean of the lower half.
    - ``lower_half_median``: median of the lower half only.
    """
    lam = np.asarray(lam, dtype=np.float64)
    if lam.size == 0:
        return 1e-12
    if how == "lower_half_median":
        n_bulk = max(1, int(len(lam) * 0.5))
        return max(float(np.median(lam[-n_bulk:])), 1e-12)
    if how == "trimmed_mean_lower_half":
        n_bulk = max(1, int(len(lam) * 0.5))
        bulk = np.sort(lam[-n_bulk:])
        lo = int(np.floor(0.10 * len(bulk)))
        hi = max(lo + 1, int(np.ceil(0.90 * len(bulk))))
        return max(float(np.mean(bulk[lo:hi])), 1e-12)
    return max(float(np.median(lam)), 1e-12)


def count_spikes(
    lam: np.ndarray,
    *,
    k_eff: float,
    D: int = D,
    sigma2: float | None = None,
    bulk: str = "median",
) -> dict[str, Any]:
    sig = float(sigma2) if sigma2 is not None else bulk_level(lam, how=bulk)
    gamma = float(D) / max(float(k_eff), 1.0)
    thresh = 1.0 + float(np.sqrt(gamma))
    n_spikes = int(np.sum((lam / sig) > thresh))
    return {
        "n_spikes_pool": n_spikes,
        "sigma2": sig,
        "threshold": thresh,
        "gamma": gamma,
        "effective_rank": effective_rank(lam),
        "bulk": bulk,
    }


def predict_q_site_cap(
    V: np.ndarray,
    X_collect: np.ndarray,
    *,
    k: int | None = None,
    k_eff: float | None = None,
    lam_ref: np.ndarray | None = None,
    D: int = D,
    r: int = RANK,
    bulk: str = "median",
) -> dict[str, Any]:
    """BBP spike count on the pool spectrum → q_site_cap = min(#spikes, k, r).

    Diagnostic only — not a k-user selector. Prefer ``lam_ref`` from the full
    collectable pool so the spectrum does not change with the collection draw.
    """
    k_use = int(k) if k is not None else int(len(np.asarray(X_collect).reshape(len(X_collect), -1)))
    if k_use <= 0:
        return {
            "q_site_cap": 0,
            "q_site_cap_grid": 0,
            "n_spikes_pool": 0,
            "effective_rank": 0.0,
            "sigma2": float("nan"),
            "threshold": float("nan"),
            "k": 0,
            "k_eff": 0.0,
            "gamma": float("nan"),
            "eigenvalues": [],
            "spectrum": "empty",
            "n_spectrum": 0,
            "bulk": bulk,
        }

    if lam_ref is not None:
        lam = np.asarray(lam_ref, dtype=np.float64)
        spectrum = "pool_ref"
        n_spectrum = int(len(lam))
    else:
        lam = residual_eigenvalues(V, X_collect)
        spectrum = "collect_k"
        n_spectrum = int(len(lam))

    ke = float(k_eff) if k_eff is not None else float(k_use)
    sp = count_spikes(lam, k_eff=ke, D=D, bulk=bulk)
    q_raw = min(int(sp["n_spikes_pool"]), int(k_use), int(r))
    return {
        "q_site_cap": int(q_raw),
        "q_site_cap_grid": int(snap_to_q_grid(q_raw)),
        # Back-compat aliases (deprecated — do not use as a selector name).
        "q_rule": int(q_raw),
        "q_rule_grid": int(snap_to_q_grid(q_raw)),
        "n_spikes_pool": int(sp["n_spikes_pool"]),
        "n_spikes": int(sp["n_spikes_pool"]),
        "n_spikes_capped": int(q_raw),
        "effective_rank": float(sp["effective_rank"]),
        "sigma2": float(sp["sigma2"]),
        "threshold": float(sp["threshold"]),
        "k": int(k_use),
        "k_eff": ke,
        "gamma": float(sp["gamma"]),
        "eigenvalues": lam[: min(32, len(lam))].astype(float).tolist(),
        "n_eigs": int(len(lam)),
        "spectrum": spectrum,
        "n_spectrum": n_spectrum,
        "bulk": bulk,
    }


# Deprecated name kept for import compatibility during transition.
predict_q_rule = predict_q_site_cap


def predict_q_star(V, X_ref, k, **kwargs):
    out = predict_q_site_cap(V, X_ref, k=k, k_eff=kwargs.get("k_eff"), D=kwargs.get("D", D))
    out["q_star"] = out["q_site_cap"]
    return out
