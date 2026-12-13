"""Export source autoencoder reconstructions on E4 test (no fine-tuning).

Writes ae_source_recon.npz for review.run_ae_vs_pca:
  X_in       [n_test, D]  s_fit-normalized beam–DCT rows (exact AE input)
  AE_e{seed} [n_test, D]  raw AE outputs (not unit-normalized)
  test_ids   included E4 test indices (ctx.meta order)

Usage (repo root, PYTHONPATH=src:celladapt):
  python -m review.export_ae_source_recon
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

import yaml

from review import context as C
from csixenv.baselines.pca import train_rms
from csixenv.eval.deployment import make_torch_codec
from csixenv.eval.factorial import discover_e1_checkpoints
from csixenv.eval.runner import load_checkpoint
from csixenv.fitted import resolve_fitted_dir
from csixenv.transforms import forward

E1 = "e1_umi"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default=None)
    a = p.parse_args()

    root = C.ROOT
    cfg = yaml.safe_load((root / "configs/default.yaml").read_text())
    k_dct = int(cfg["transform"]["k_dct"])
    ctx = C.load("e4")
    test_ids = np.asarray(ctx.meta["test_ids"], dtype=np.int64)
    S = np.load(resolve_fitted_dir(root, E1) / "beam_indices.npy")
    s_fit = float(train_rms(root, E1))
    H = np.load(root / "data/raw/e4_raymobtime/H.npy", mmap_mode="r")
    H_test = np.asarray(H[test_ids])
    x_phys, _ = forward(H_test, S, k_dct)
    x_sfit = (np.asarray(x_phys, np.float64) / s_fit).astype(np.float32)
    X_in = x_sfit.reshape(len(H_test), -1).astype(np.float64)

    ckpts = discover_e1_checkpoints(root, 128)
    print(
        f"export AE source recon: n_test={len(X_in)} D={X_in.shape[1]} "
        f"ckpts={len(ckpts)} device={a.device}",
        flush=True,
    )
    arrays = {"X_in": X_in.astype(np.float32), "test_ids": test_ids}
    for ckpt in ckpts:
        model, meta = load_checkpoint(ckpt, a.device)
        seed = int(meta.get("seed", -1))
        model.eval()
        codec = make_torch_codec(model, a.device)
        xhat = codec(x_sfit).reshape(len(H_test), -1).astype(np.float32)
        key = f"AE_e{seed}"
        arrays[key] = xhat
        # quick sanity: mean transform NMSE on s_fit rows
        n2 = (X_in ** 2).sum(1)
        eps = ((X_in - xhat.astype(np.float64)) ** 2).sum(1) / n2
        print(f"  {key} ({ckpt.name}): mean eps_tr={float(eps.mean()):.5f}", flush=True)

    out = C.ROOT / "celladapt/results/logs" / (
        a.out or "ae_source_recon.npz"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    print(f"wrote {out} at {time.strftime('%Y-%m-%dT%H:%M:%S')}", flush=True)


if __name__ == "__main__":
    main()
