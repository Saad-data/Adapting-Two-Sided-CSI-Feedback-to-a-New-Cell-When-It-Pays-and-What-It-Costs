"""Precoding-aware loss and differentiable inverse chain tests."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from csixenv.models.autoencoder import CSIAutoencoder
from csixenv.models.losses import PrecodingLossConfig, precoding_aware_loss
from csixenv.torch_transforms import t_inverse_to_antenna, verify_torch_inverse_matches_numpy
from csixenv.transforms import fit_beam_selection, forward

RNG = np.random.default_rng(0)
PANEL = (8, 8)
NSC = 256
K = 64
NB = 32


def _synthetic_batch(u=8):
    B = np.zeros((u, 64, NSC), dtype=np.complex128)
    pool = RNG.choice(64, size=20, replace=False)
    for i in range(u):
        for b in RNG.choice(pool, size=6, replace=False):
            B[i, b] = RNG.standard_normal() + 1j * RNG.standard_normal()
    from csixenv.transforms import from_beamspace

    H = from_beamspace(B)
    idx = fit_beam_selection(H, nb=NB, panel=PANEL)
    x, scale = forward(H, idx, k_dct=K, panel=PANEL)
    return H.astype(np.complex64), x.astype(np.float32), idx, scale


def test_torch_inverse_matches_numpy():
    _, x, idx, scale = _synthetic_batch(u=4)
    assert verify_torch_inverse_matches_numpy(x, idx, NSC, PANEL, scale, atol=1e-4)


def test_precoding_loss_finite_and_differentiable():
    H, x, idx, scale = _synthetic_batch(u=8)
    model = CSIAutoencoder(latent_dim=16, in_shape=(2, NB, K))
    xt = torch.from_numpy(x / np.sqrt(np.mean(x**2)))
    Ht = torch.from_numpy(H)
    bi = torch.from_numpy(idx)
    us = torch.from_numpy(scale.astype(np.float32))
    cfg = PrecodingLossConfig(train_rms=float(np.sqrt(np.mean(x**2))))
    sc = torch.arange(16)

    x_hat, _ = model(xt)
    loss, metrics = precoding_aware_loss(x_hat, xt, Ht, bi, us, cfg, sc_indices=sc)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_precoding_loss_se_term_responds_to_reconstruction():
    H, x, idx, scale = _synthetic_batch(u=8)
    Ht = torch.from_numpy(H)
    bi = torch.from_numpy(idx)
    us = torch.from_numpy(scale.astype(np.float32))
    rms = float(np.sqrt(np.mean(x**2)))
    xt = torch.from_numpy(x / rms)
    cfg = PrecodingLossConfig(train_rms=rms, subcarrier_subsample=16)
    sc = torch.arange(16)

    model = CSIAutoencoder(latent_dim=16, in_shape=(2, NB, K))
    x_hat_good, _ = model(xt)
    _, m_good = precoding_aware_loss(x_hat_good, xt, Ht, bi, us, cfg, sc_indices=sc)

    x_hat_bad = torch.zeros_like(x_hat_good)
    _, m_bad = precoding_aware_loss(x_hat_bad, xt, Ht, bi, us, cfg, sc_indices=sc)
    assert m_good["se"] > m_bad["se"]


def test_precoding_loss_full_band_fixed_indices():
    H, x, idx, scale = _synthetic_batch(u=8)
    Ht = torch.from_numpy(H)
    bi = torch.from_numpy(idx)
    us = torch.from_numpy(scale.astype(np.float32))
    rms = float(np.sqrt(np.mean(x**2)))
    xt = torch.from_numpy(x / rms)
    cfg = PrecodingLossConfig(train_rms=rms, nsc=NSC, subcarrier_subsample=NSC)
    sc = torch.arange(NSC)

    model = CSIAutoencoder(latent_dim=16, in_shape=(2, NB, K))
    x_hat, _ = model(xt)
    loss, metrics = precoding_aware_loss(x_hat, xt, Ht, bi, us, cfg, sc_indices=sc)
    assert torch.isfinite(loss)
    assert metrics["nmse"].ndim == 0


def test_user_group_batch_sampler_disjoint():
    from csixenv.datasets import UserGroupBatchSampler

    sampler = UserGroupBatchSampler(50, group_size=8, seed=1)
    batches = list(sampler)
    assert len(batches) == 6
    flat = [i for b in batches for i in b]
    assert len(flat) == len(set(flat))
    assert all(len(b) == 8 for b in batches)
