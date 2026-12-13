"""Pure-numpy methods for the reviewer experiments.

Every codec here is a linear two-sided map on unit-normalized beam-DCT rows
x (shape [n, D]). The UE sends z = E^T x and the gNB returns x_hat = G z.
For an orthonormal basis V, E = G = V and the per-user transform error is
1 - ||V^T x||^2.
"""
from __future__ import annotations

import math
import numpy as np

# ---------------------------------------------------------------- basics


def unit_rows(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, 1e-300)


def top_right_sv(M: np.ndarray, q: int) -> np.ndarray:
    """Top-q right singular vectors of M as columns, shape [D, q]."""
    if q <= 0:
        return np.zeros((M.shape[1], 0))
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    return Vt[:q].T.copy()


def eps_tr_basis(X: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Per-user transform NMSE of the orthonormal codec V on unit rows X."""
    return 1.0 - ((X @ V) ** 2).sum(1)


def eps_tr_codec(X: np.ndarray, E: np.ndarray, G: np.ndarray) -> np.ndarray:
    """Per-user transform NMSE of encoder E, decoder G on unit rows X."""
    Xh = (X @ E) @ G.T
    return ((X - Xh) ** 2).sum(1)


def eps_ant(eps_tr: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """Antenna NMSE via the exact identity eps_ant = (1 - rho) + rho * eps_tr."""
    return (1.0 - rho) + rho * eps_tr


# ---------------------------------------------------------- quantization


def quantize_rows(X: np.ndarray, bits: int | None) -> np.ndarray:
    """Symmetric uniform quantizer, one max-abs scale per row.

    bits includes the sign bit (b=8 gives 255 levels). None returns X.
    The scale costs SCALE_BITS extra bits per row in the cost model.
    """
    if bits is None:
        return X
    L = 2 ** (bits - 1) - 1
    m = np.abs(X).max(1, keepdims=True)
    m = np.where(m == 0, 1.0, m)
    return np.round(X / m * L) / L * m


# ------------------------------------------------------ the main method


def completion_basis(Vs: np.ndarray, Xc: np.ndarray, q: int,
                     drop: str = "weakest", rng: np.random.Generator | None = None):
    """Source-anchored completion (SPEC.md steps 1-6).

    drop='weakest' drops the q source directions with the smallest
    collected energy e_j; drop='random' is the ablation for the
    "why the weakest directions" comment.
    Returns (V_new [D, r], dropped indices, e [r]).
    """
    r = Vs.shape[1]
    e = ((Xc @ Vs) ** 2).mean(0)
    if q == 0:
        return Vs.copy(), np.array([], int), e
    if drop == "weakest":
        order = np.argsort(e, kind="stable")
    elif drop == "random":
        order = (rng or np.random.default_rng(0)).permutation(r)
    else:
        raise ValueError(drop)
    dropped, keep = order[:q], np.sort(order[q:])
    VK = Vs[:, keep]
    R = Xc - (Xc @ VK) @ VK.T
    Q = top_right_sv(R, q)
    Q = Q - VK @ (VK.T @ Q)              # remove round-off leakage into V_K
    Q, _ = np.linalg.qr(Q)
    return np.hstack([VK, Q]), dropped, e


def q_grid_for(k: int, r: int, grid) -> list[int]:
    return [q for q in grid if q <= min(k, r)]


def select_q_val(Vs, Xc, Xval, grid):
    """q* chosen on held-out rows (ties -> smallest q). Returns q, curve."""
    k, r = Xc.shape[0], Vs.shape[1]
    curve = {}
    for q in q_grid_for(k, r, grid):
        V, _, _ = completion_basis(Vs, Xc, q)
        curve[q] = float(eps_tr_basis(Xval, V).mean())
    q_best = min(curve, key=lambda q: (curve[q], q))
    return q_best, curve


# ------------------------------------------------ spike rule (no val data)
#
# Residual R0 = Xc (I - Vs Vs^T) lives in the (D - r)-dim complement of the
# source span. Its sample covariance (1/k) R0^T R0 has at most k nonzero
# eigenvalues, so the median of the full spectrum is zero when k < (D-r)/2.
# We therefore estimate the bulk level sigma^2 from the trace, which is an
# unbiased estimate of the population trace whatever k is:
#
#   sum_{i>s} lam_i  ~=  sigma^2 [ (D_res - s) - gamma * sum_{i<=s} l_i/(l_i - 1) ]
#
# where s is the number of detected spikes, gamma = D_res / k, and l_i is
# the population spike (in units of sigma^2) recovered from the sample
# eigenvalue by inverting mu = l + gamma l / (l - 1). The second term is the
# bulk energy that the spike sample eigenvalues absorb. Spikes are sample
# eigenvalues above the BBP edge sigma^2 (1 + sqrt(gamma))^2. We iterate
# detection and sigma^2 to a fixed point (Kritchman-Nadler style).


def mp_debias(mu: np.ndarray, gamma: float) -> np.ndarray:
    """Population spike l from sample spike mu (both in units of sigma^2)."""
    b = mu + 1.0 - gamma
    disc = b * b - 4.0 * mu
    l_ = (b + np.sqrt(np.maximum(disc, 0.0))) / 2.0
    return np.where(disc > 0, l_, 1.0 + math.sqrt(gamma))


def paul_overlap(l_: np.ndarray, gamma: float) -> np.ndarray:
    """Squared overlap of sample and population eigenvectors (Paul 2007)."""
    a = l_ - 1.0
    psi2 = (1.0 - gamma / a ** 2) / (1.0 + gamma / a)
    return np.where(l_ > 1.0 + math.sqrt(gamma), np.clip(psi2, 0, 1), 0.0)


def _sigma_given(lam, s, d_res, gamma, iters=200):
    tail = lam[s:].sum()
    sig = tail / max(d_res - s, 1)
    for _ in range(iters):
        if s == 0:
            break
        l_ = mp_debias(lam[:s] / sig, gamma)
        corr = (gamma * l_ / np.maximum(l_ - 1.0, 1e-9)).sum()
        denom = d_res - s - corr
        if denom <= 1.0:
            return np.inf                 # s spikes not consistent with the data
        new = tail / denom
        if abs(new - sig) <= 1e-12 * sig:
            sig = new
            break
        sig = new
    return sig


def estimate_bulk(lam: np.ndarray, d_res: int, k_eff: float, max_iter=100):
    """Return (sigma^2, n_spikes) for sample eigenvalues lam (descending)."""
    gamma = d_res / k_eff
    edge = (1.0 + math.sqrt(gamma)) ** 2
    nnz = int((lam > 0).sum())
    s = 0
    sig = _sigma_given(lam, 0, d_res, gamma)
    for _ in range(max_iter):
        new = int((lam > sig * edge).sum())
        new = min(new, max(nnz - 1, 0))
        # shrink s until the trace equation is consistent
        while new > 0 and not np.isfinite(_sigma_given(lam, new, d_res, gamma)):
            new -= 1
        if new == s:
            break
        s = new
        sig = _sigma_given(lam, s, d_res, gamma)
    return float(sig), int(s)


def spike_rule(Xc: np.ndarray, Vs: np.ndarray, grid, deff: float = 1.0):
    """Predicted swap count from the collected rows only.

    Pair i swaps the i-th sample residual direction in for the i-th
    weakest source direction. Expected population energy captured by a
    sample direction with overlap psi^2 is sigma^2 (psi^2 (l - 1) + 1):
    psi^2 of the spike plus the bulk level. Swap while this exceeds e_(i).
    deff > 1 shrinks the effective sample size for episode correlation.
    """
    k, D = Xc.shape
    r = Vs.shape[1]
    P = Xc @ Vs
    e_sorted = np.sort((P ** 2).mean(0))
    R0 = Xc - P @ Vs.T
    sv = np.linalg.svd(R0, compute_uv=False)
    lam = sv ** 2 / k
    d_res = D - r
    k_eff = k / deff
    gamma = d_res / k_eff
    sig, n_sp = estimate_bulk(lam, d_res, k_eff)
    l_ = mp_debias(lam[:n_sp] / sig, gamma)
    psi2 = paul_overlap(l_, gamma)
    gain = sig * (psi2 * (l_ - 1.0) + 1.0)
    profitable = 0
    for i in range(min(n_sp, r)):
        if gain[i] > e_sorted[i]:
            profitable += 1
        else:
            break
    cap = min(profitable, k, r)
    q = max(q for q in grid if q <= cap)
    diag = dict(sigma2=sig, n_spikes=n_sp, profitable=profitable, gamma=gamma,
                bbp_edge=sig * (1 + math.sqrt(gamma)) ** 2,
                residual_trace=float(lam.sum()),
                top_lam=lam[:8].tolist(), top_gain=gain[:8].tolist(),
                top_psi2=psi2[:8].tolist(), weakest_e=e_sorted[:8].tolist())
    return q, diag


# ------------------------------------------------------------- baselines


def target_pca(Xc: np.ndarray, r: int) -> np.ndarray:
    """Uncentered target PCA at rank min(k, r). Feedback size is min(k, r)."""
    return top_right_sv(Xc, min(Xc.shape[0], r))


class ShrinkageFamily:
    """Top-r eigenvectors of alpha*Sigma_s + (1-alpha)*Sigma_t.

    Sigma_s = Xs^T Xs / n_s, Sigma_t = Xc^T Xc / k (both uncentered on unit
    rows, the same second moment the codec minimizes). Computed exactly from
    the stacked factor B = [sqrt(a/n_s) Xs ; sqrt((1-a)/k) Xc], B^T B = Sigma.
    alpha=1 is the source codec, alpha=0 is target PCA (padded with
    arbitrary null directions when k < r).
    """

    def __init__(self, Xs: np.ndarray, r: int, tol: float = 1e-12):
        self.r = r
        _, s, Wt = np.linalg.svd(Xs, full_matrices=False)
        keep = s ** 2 > tol * s[0] ** 2
        self.W = Wt[keep].T                       # [D, m] source span
        self.ls = s[keep] ** 2 / Xs.shape[0]      # Sigma_s eigenvalues
        self._cache = None

    def _prepare(self, Xc):
        """Joint orthonormal basis Z = [W, Q_perp] covering both spans."""
        import hashlib
        key = (Xc.shape, hashlib.sha1(np.ascontiguousarray(Xc).tobytes()).hexdigest())
        if self._cache and self._cache[0] == key:
            return self._cache[1:]
        P = Xc - (Xc @ self.W) @ self.W.T
        Qp, Rp = np.linalg.qr(P.T)                # [D, k]
        good = np.abs(np.diag(Rp)) > 1e-10
        Z = np.hstack([self.W, Qp[:, good]])
        C = Xc @ Z                                # Xc in Z coordinates (exact)
        St = C.T @ C / Xc.shape[0]
        Ss = np.zeros_like(St)
        m = self.W.shape[1]
        Ss[np.arange(m), np.arange(m)] = self.ls
        self._cache = (key, Z, Ss, St)
        return Z, Ss, St

    def basis(self, Xc: np.ndarray, alpha: float) -> np.ndarray:
        """Exact top-r eigenvectors of alpha*Sigma_s + (1-alpha)*Sigma_t."""
        from scipy.linalg import eigh
        Z, Ss, St = self._prepare(Xc)
        n = Z.shape[1]
        w, U = eigh(alpha * Ss + (1 - alpha) * St, subset_by_index=[n - self.r, n - 1])
        V = Z @ U[:, ::-1]
        # alpha = 0 with k < r: directions beyond rank k are arbitrary (zero
        # eigenvalue); they still lie in Z, which only changes the arbitrary part.
        return V


def grassmann_geodesic(U0: np.ndarray, U1: np.ndarray, t: float) -> np.ndarray:
    """Point at fraction t on the Grassmann geodesic from span(U0) to span(U1)."""
    A, c, Bt = np.linalg.svd(U0.T @ U1)
    c = np.clip(c, -1.0, 1.0)
    th = np.arccos(c)
    s = np.sin(th)
    Y = U1 @ Bt.T - (U0 @ A) * c
    Q = np.where(s > 1e-9, Y / np.maximum(s, 1e-12), 0.0)
    Ut = (U0 @ A) * np.cos(t * th) + Q * np.sin(t * th)
    return np.linalg.qr(Ut)[0]


# ------------------------------------------------- basis quantization


def quantized_codec(Vs, Xc, q, b_w, decoder: str):
    """Completion basis with the q broadcast columns quantized at b_w bits.

    decoder='transpose': both sides use E = [V_K, Q_hat] as is (naive).
    decoder='reorth'   : both sides re-orthonormalize [V_K, Q_hat] with the
                         same deterministic QR, so the codec is an exact
                         projection onto span(E). Costs no extra bits.
    Returns (E, G, orth_err = ||E^T E - I||_F before re-orthonormalization).
    """
    V, _, _ = completion_basis(Vs, Xc, q)
    r = Vs.shape[1]
    VK, Q = V[:, : r - q], V[:, r - q:]
    Qh = quantize_rows(Q.T, b_w).T if q > 0 else Q
    E = np.hstack([VK, Qh])
    orth_err = float(np.linalg.norm(E.T @ E - np.eye(r)))
    if decoder == "reorth":
        E = np.linalg.qr(E)[0]
        return E, E, orth_err
    if decoder == "transpose":
        return E, E, orth_err
    raise ValueError(decoder)


# ------------------------------------------------------------ cost model

D_DEFAULT = 4096
P_ENC = 525_010           # encoder parameters: P_enc * 16 = 8,400,160 bit
SCALE_BITS = 0            # per-vector quantizer scale; set 32 to charge it


def bits_collect(n: int, D: int, b_c: int) -> int:
    return n * (D * b_c + SCALE_BITS)


def bits_broadcast(q: int, D: int, b_w: int, r: int, with_index=True) -> int:
    idx = math.ceil(math.log2(r)) if with_index else 0
    return q * (D * b_w + SCALE_BITS + idx)


def cost(protocol: str, *, k: int, D: int, r: int, b_c: int, b_w: int,
         q: int = 0, n_val: int = 0) -> dict:
    """Total cell bits. n_val > 0 charges held-out collection to the method."""
    up = bits_collect(k + n_val, D, b_c)
    if protocol in ("completion", "target_pca"):
        down = bits_broadcast(q, D, b_w, r, with_index=(protocol == "completion"))
    elif protocol in ("full_basis",):          # shrinkage / Grassmann move all r
        down = bits_broadcast(r, D, b_w, r, with_index=False)
    elif protocol == "W":
        down = P_ENC * b_w
    elif protocol == "none":
        up, down = 0, 0
    else:
        raise ValueError(protocol)
    return dict(uplink_bits=int(up), downlink_bits=int(down), total_bits=int(up + down),
                n_collected=k + n_val)


# ------------------------------------------------------- paired bootstrap


def paired_cluster_bootstrap(d: np.ndarray, ep: np.ndarray, B=2000, seed=0) -> dict:
    """Paired difference d_u (method - baseline) per test user.

    user_weighted: mean over users, CI from resampling whole episodes
    (the estimate the tables should report). episode_weighted: mean of
    episode means (what the old paired_delta.md reported); kept to show
    where the Table I discrepancy came from.
    """
    eps = np.unique(ep)
    groups = [np.flatnonzero(ep == e) for e in eps]
    sums = np.array([d[g].sum() for g in groups])
    cnts = np.array([len(g) for g in groups])
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(eps), size=(B, len(eps)))
    uw = sums[draw].sum(1) / cnts[draw].sum(1)
    em = sums / cnts
    ew = em[draw].mean(1)
    pct = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    return dict(user_weighted=float(d.mean()), user_weighted_ci=pct(uw),
                episode_weighted=float(em.mean()), episode_weighted_ci=pct(ew),
                n_users=int(len(d)), n_episodes=int(len(eps)))
