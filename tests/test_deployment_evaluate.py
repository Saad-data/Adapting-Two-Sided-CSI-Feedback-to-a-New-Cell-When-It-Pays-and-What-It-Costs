"""Phase 0.1 evaluate() identity and explicit-state checks."""

from __future__ import annotations

import numpy as np

from csixenv.eval.deployment import evaluate, identity_residual, make_linear_codec, weights_label
from csixenv.eval.results_log import append_evaluate, rows_from_evaluate
from csixenv.transforms import fit_beam_selection


def test_weights_label():
    assert weights_label("e4_raymobtime", "e1_umi") == "theta_e4_raymobtime|P_e1_umi"


def test_evaluate_identity_codec_residual():
    rng = np.random.default_rng(0)
    u, nt, nsc = 6, 64, 32
    H = (rng.normal(size=(u, nt, nsc)) + 1j * rng.normal(size=(u, nt, nsc))).astype(np.complex128)
    S = fit_beam_selection(H, nb=8, panel=(8, 8))
    k_dct = 8
    s_fit = 1.0

    def identity_codec(x):
        return x.copy()

    ev = evaluate(
        H,
        S,
        s_fit,
        identity_codec,
        cell="A",
        env="synth",
        ns_prep="e1_umi",
        ns_weights="theta_e1_umi|P_e1_umi",
        seed=42,
        k_dct=k_dct,
        panel=(8, 8),
    )
    assert np.all(ev["eps_tr"] < 1e-10)
    resid = identity_residual(ev["eps_tr"], ev["eps_ant"], ev["rho"])
    assert float(np.max(np.abs(resid))) < 1e-5
    # Perfect transform recon => antenna NMSE equals truncation floor (1-rho)
    assert np.allclose(ev["eps_ant"], 1.0 - ev["rho"], atol=1e-5)


def test_evaluate_linear_codec_shape():
    rng = np.random.default_rng(1)
    u, nt, nsc, nb, k = 4, 64, 16, 4, 4
    H = (rng.normal(size=(u, nt, nsc)) + 1j * rng.normal(size=(u, nt, nsc))).astype(np.complex128)
    S = np.sort(rng.choice(nt, size=nb, replace=False))
    d = 2 * nb * k
    r = 2
    We = rng.normal(size=(r, d))
    Wd = rng.normal(size=(d, r))
    codec = make_linear_codec(We, Wd)
    ev = evaluate(
        H,
        S,
        0.5,
        codec,
        cell="lin",
        env="synth",
        ns_prep="e1",
        ns_weights="theta_e1|P_e1",
        seed=0,
        k_dct=k,
        panel=(8, 8),
    )
    assert ev["eps_tr"].shape == (u,)
    assert ev["eps_ant"].shape == (u,)
    assert ev["rho"].shape == (u,)
    assert np.all(ev["rho"] >= 0) and np.all(ev["rho"] <= 1 + 1e-6)


def test_results_log_roundtrip(tmp_path):
    rng = np.random.default_rng(2)
    u = 3
    ev = {
        "cell": "A",
        "env": "e4_raymobtime",
        "ns_prep": "e1_umi",
        "ns_weights": "theta_e1_umi|P_e1_umi",
        "seed": 42,
        "eps_tr": rng.random(u),
        "eps_ant": rng.random(u),
        "rho": rng.random(u),
    }
    path = tmp_path / "per_user.csv"
    n = append_evaluate(
        path,
        ev,
        user_ids=list(range(u)),
        episode_ids=[10, 10, 11],
        rank=128,
        init="pca_e1_umi",
        optimizer="adam",
    )
    assert n == u
    rows = rows_from_evaluate(ev, user_ids=list(range(u)), rank=128)
    assert len(rows) == u
    assert rows[0]["cell"] == "A"
