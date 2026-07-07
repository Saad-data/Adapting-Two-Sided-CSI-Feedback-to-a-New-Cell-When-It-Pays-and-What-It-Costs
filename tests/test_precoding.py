"""ZF/MRT precoding sanity checks and torch parity."""

from __future__ import annotations

import numpy as np
import pytest

from csixenv.precoding import (
    mrt_precoder,
    se_mismatched,
    sinr,
    spectral_efficiency,
    t_se_mismatched,
    t_zf_precoder,
    zf_precoder,
)

RNG = np.random.default_rng(0)
SIGMA2 = 1e-3


def _single_user_channel(nt: int = 64, nsc: int = 1) -> np.ndarray:
    h = RNG.standard_normal(nt) + 1j * RNG.standard_normal(nt)
    return h[None, :, None]  # [1, Nt, 1]


def test_single_user_zf_closed_form():
    H = _single_user_channel()
    se = se_mismatched(H, H, SIGMA2, "zf")[0]
    h_norm2 = float(np.sum(np.abs(H[0, :, 0]) ** 2))
    expected = np.log2(1.0 + h_norm2 / SIGMA2)
    assert se == pytest.approx(expected, rel=1e-6)


def test_precoder_columns_unit_power():
    u, nt, nsc = 4, 16, 8
    H = RNG.standard_normal((u, nt, nsc)) + 1j * RNG.standard_normal((u, nt, nsc))
    for fn in (zf_precoder, mrt_precoder):
        W = fn(H, SIGMA2) if fn is zf_precoder else fn(H)
        norms = np.sqrt(np.sum(np.abs(W) ** 2, axis=1))
        assert np.allclose(norms, 1.0, atol=1e-6)


def test_perfect_csi_zf_nulls_interference():
    u, nt, nsc = 3, 16, 4
    H = RNG.standard_normal((u, nt, nsc)) + 1j * RNG.standard_normal((u, nt, nsc))
    W = zf_precoder(H, SIGMA2)
    s = sinr(H, W, SIGMA2)
    # Diagonal dominance: each user's SINR should exceed off-diagonal leakage.
    Hs = np.transpose(H, (2, 0, 1))
    for sc in range(nsc):
        R = np.conj(Hs[sc]) @ W[sc]
        P = np.abs(R) ** 2
        for k in range(u):
            assert P[k, k] >= 0.9 * P[k].sum()


def test_mismatch_degrades_se():
    u, nt, nsc = 4, 16, 16
    H = RNG.standard_normal((u, nt, nsc)) + 1j * RNG.standard_normal((u, nt, nsc))
    noise = 0.05 * (RNG.standard_normal(H.shape) + 1j * RNG.standard_normal(H.shape))
    H_hat = H + noise
    se_perf = np.mean(se_mismatched(H, H, SIGMA2, "zf"))
    se_mis = np.mean(se_mismatched(H, H_hat, SIGMA2, "zf"))
    assert se_mis < se_perf


def test_zf_more_sensitive_than_mrt_under_error():
    u, nt, nsc = 12, 16, 32
    H = RNG.standard_normal((u, nt, nsc)) + 1j * RNG.standard_normal((u, nt, nsc))
    H_hat = H + 0.15 * (RNG.standard_normal(H.shape) + 1j * RNG.standard_normal(H.shape))
    zf_loss = np.mean(se_mismatched(H, H, SIGMA2, "zf")) - np.mean(
        se_mismatched(H, H_hat, SIGMA2, "zf")
    )
    mrt_loss = np.mean(se_mismatched(H, H, SIGMA2, "mrt")) - np.mean(
        se_mismatched(H, H_hat, SIGMA2, "mrt")
    )
    assert zf_loss > mrt_loss


def test_unknown_precoder_raises():
    H = _single_user_channel()
    with pytest.raises(ValueError, match="unknown precoder"):
        se_mismatched(H, H, SIGMA2, "mmse")


def test_torch_numpy_zf_parity():
    torch = pytest.importorskip("torch")
    u, nt, nsc = 4, 16, 8
    H = RNG.standard_normal((u, nt, nsc)) + 1j * RNG.standard_normal((u, nt, nsc))
    Ht = torch.from_numpy(H.astype(np.complex64))
    W_np = zf_precoder(H, SIGMA2)
    W_t = t_zf_precoder(Ht, SIGMA2).detach().numpy()
    assert np.allclose(W_np, W_t, atol=1e-5)


def test_torch_zf_gradient_flows():
    torch = pytest.importorskip("torch")
    u, nt, nsc = 3, 8, 4
    H_true = torch.randn(u, nt, nsc, dtype=torch.complex64)
    H_hat = H_true + 0.1 * torch.randn_like(H_true)
    H_hat.requires_grad_(True)
    se = t_se_mismatched(H_true, H_hat, SIGMA2, "zf").sum()
    se.backward()
    assert H_hat.grad is not None
    assert torch.isfinite(H_hat.grad).all()
