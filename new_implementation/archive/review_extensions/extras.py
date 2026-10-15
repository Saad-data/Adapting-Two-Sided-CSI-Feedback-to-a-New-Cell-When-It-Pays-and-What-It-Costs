"""Off-paper review methods (archived). Not used by the submitted paper path."""
from __future__ import annotations
import math
import numpy as np
from review.methods import top_right_sv, eps_tr_basis, quantize_rows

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


