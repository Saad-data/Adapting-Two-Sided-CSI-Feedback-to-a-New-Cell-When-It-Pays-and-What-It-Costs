"""Weakness 1: is the source autoencoder really the subspace V_s on the target site?

Compares, user by user on the E4 test set, the reconstructions of the trained
source autoencoders (no fine-tuning) with the rank-128 PCA codec V_s.

Input: an .npz exported from the torch side with
  X_in            [n_test, D]  the exact rows fed to the autoencoder, in ctx.X_test order
                               (raw or unit rows, whatever the AE expects)
  AE_e{seed}      [n_test, D]  the autoencoder output for X_in, NOT re-normalized
  test_ids        optional, checked against ctx.meta["test_ids"]
One AE_e* key per source checkpoint (seeds 42-46).

Per checkpoint it reports
  - per-user transform error  eps = ||x - x_hat||^2 / ||x||^2  for AE and for PCA (x V_s V_s^T)
  - mean errors, Pearson correlation of the per-user errors, median and 95th-percentile |diff|,
    share of users with |diff| < 0.01
  - projection agreement: cosine between the AE and PCA reconstructions per user, and
    ||x_hat_AE - x_hat_PCA||^2 / ||x||^2
  - subspace agreement: share of the AE output energy inside span(V_s), and principal angles
    between V_s and the top-128 right singular vectors of the AE output matrix
plus a per-user scatter (AE vs PCA error) as a diagnostic figure.

Usage (repo root, PYTHONPATH=src:celladapt):
  python -m review.run_ae_vs_pca --recon celladapt/results/logs/ae_source_recon.npz
Outputs: results/logs/review_ae_vs_pca_latest.json, results/tables/ae_vs_pca.md,
         results/figures/fig_ae_vs_pca.pdf
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from review import context as C
from review import methods as M


def compare(X, Xh, Vs):
    n2 = (X ** 2).sum(1)
    Xp = (X @ Vs) @ Vs.T
    e_ae = ((X - Xh) ** 2).sum(1) / n2
    e_pca = ((X - Xp) ** 2).sum(1) / n2
    d = e_ae - e_pca
    cos = (Xh * Xp).sum(1) / np.maximum(np.linalg.norm(Xh, axis=1) * np.linalg.norm(Xp, axis=1), 1e-300)
    gap = ((Xh - Xp) ** 2).sum(1) / n2
    inside = float(((Xh @ Vs) ** 2).sum() / (Xh ** 2).sum())
    U = M.top_right_sv(Xh, Vs.shape[1])
    sv = np.clip(np.linalg.svd(Vs.T @ U, compute_uv=False), 0, 1)
    ang = np.degrees(np.arccos(sv))
    return dict(mean_ae=float(e_ae.mean()), mean_pca=float(e_pca.mean()),
                pearson=float(np.corrcoef(e_ae, e_pca)[0, 1]),
                absdiff_median=float(np.median(np.abs(d))), absdiff_p95=float(np.percentile(np.abs(d), 95)),
                share_absdiff_lt_0p01=float((np.abs(d) < 0.01).mean()),
                cos_mean=float(cos.mean()), cos_p5=float(np.percentile(cos, 5)),
                recon_gap_mean=float(gap.mean()), recon_gap_p95=float(np.percentile(gap, 95)),
                energy_inside_Vs=inside, angle_median_deg=float(np.median(ang)),
                angle_max_deg=float(ang.max())), e_ae, e_pca


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--recon", required=True)
    p.add_argument("--env", default="e4")
    p.add_argument("--skip-gate", action="store_true")
    a = p.parse_args()
    if not a.skip_gate:
        g = C.ROOT / "celladapt/results/logs/review_gate_latest.json"
        if not g.exists() or not json.loads(g.read_text()).get("PASS"):
            raise SystemExit("Gate has not passed. Run: python -m review.gate")
    ctx = C.load(a.env)
    R = np.load(a.recon)
    X = np.asarray(R["X_in"], np.float64)
    if "test_ids" in R.files and "test_ids" in ctx.meta:
        assert np.array_equal(np.asarray(R["test_ids"]), np.asarray(ctx.meta["test_ids"])), "row order differs"
    c = (M.unit_rows(X) * ctx.X_test).sum(1)
    assert c.min() > 0.999, f"X_in does not match ctx.X_test row by row (min cos {c.min():.4f})"
    keys = sorted(k for k in R.files if k.startswith("AE_e"))
    assert keys, "no AE_e* arrays in the file"

    out = dict(eval_type="review_ae_vs_pca", created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
               env=ctx.env, n_test=len(X), per_checkpoint={})
    E_ae, E_pca = [], None
    for k in keys:
        res, e_ae, e_pca = compare(X, np.asarray(R[k], np.float64), ctx.Vs)
        out["per_checkpoint"][k] = res
        E_ae.append(e_ae)
        E_pca = e_pca
        print(k, " ".join(f"{n}={v:.4f}" for n, v in res.items()), flush=True)
    E_ae = np.mean(E_ae, 0)
    agg = {n: float(np.mean([r[n] for r in out["per_checkpoint"].values()])) for n in
           next(iter(out["per_checkpoint"].values()))}
    out["mean_over_checkpoints"] = agg

    logs = C.ROOT / "celladapt/results/logs"
    tabs = C.ROOT / "celladapt/results/tables"
    figs = C.ROOT / "celladapt/results/figures"
    for d in (logs, tabs, figs):
        d.mkdir(parents=True, exist_ok=True)
    (logs / "review_ae_vs_pca_latest.json").write_text(json.dumps(out, indent=1))
    L = [f"# Source autoencoder vs rank-128 PCA on {ctx.env} test users (transform domain)", "",
         "| quantity | " + " | ".join(keys) + " | mean |", "|---|" + "--:|" * (len(keys) + 1)]
    for n in agg:
        L.append(f"| {n} | " + " | ".join(f"{out['per_checkpoint'][k][n]:.4f}" for k in keys)
                 + f" | {agg[n]:.4f} |")
    (tabs / "ae_vs_pca.md").write_text("\n".join(L) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from review.paper_style import apply
    apply()
    fig, ax = plt.subplots(figsize=(3.0, 2.6))
    ax.scatter(E_pca, E_ae, s=3, color="#7a1f2b", alpha=0.5, lw=0)
    lim = [0, max(E_pca.max(), E_ae.max()) * 1.02]
    ax.plot(lim, lim, color="0.4", lw=0.7, ls="--")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Per-user error, PCA $\\mathbf{V}_s$")
    ax.set_ylabel("Per-user error, autoencoder")
    fig.savefig(figs / "fig_ae_vs_pca.pdf")
    print("wrote", logs / "review_ae_vs_pca_latest.json", tabs / "ae_vs_pca.md")


if __name__ == "__main__":
    main()
