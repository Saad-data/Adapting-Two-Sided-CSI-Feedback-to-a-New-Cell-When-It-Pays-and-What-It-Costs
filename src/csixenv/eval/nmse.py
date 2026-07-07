from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..datasets import CSIDataset
from ..fitted import DEFAULT_FIT_ID, resolve_fitted_dir
from ..transforms import antenna_nmse, inverse


def load_fitted(root: str | Path, fit_id: str = DEFAULT_FIT_ID):
    root = Path(root)
    fitted = resolve_fitted_dir(root, fit_id)
    beam_indices = np.load(fitted / "beam_indices.npy")
    train_rms = json.loads((fitted / "scale.json").read_text())["train_rms"]
    return beam_indices, float(train_rms)


def model_reconstruct(model, x: np.ndarray, device: str = "cpu", batch: int = 256) -> np.ndarray:
    import torch

    model.eval().to(device)
    outs = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(x[i : i + batch]).float().to(device)
            x_hat, _ = model(xb)
            outs.append(x_hat.cpu().numpy())
    return np.concatenate(outs, axis=0)


def reconstruct_antenna(
    root,
    env_id: str,
    subset: str,
    model,
    nsc: int,
    device: str = "cpu",
    *,
    fit_id: str = DEFAULT_FIT_ID,
):
    """Manifest-verified subset -> (H_hat, H_true, indices).
    Path: x / train_rms -> model -> * train_rms -> inverse with per-user scale."""
    root = Path(root)
    ds = CSIDataset(root, env_id, subset, fit_id=fit_id)
    x, user_scale, idx = ds.numpy()
    beam_indices, train_rms = load_fitted(root, fit_id)

    x_hat = model_reconstruct(model, x / train_rms, device=device) * train_rms
    H_hat = inverse(x_hat, beam_indices, nsc=nsc, scale=user_scale)

    H_raw = np.load(root / "data" / "raw" / env_id / "H.npy", mmap_mode="r")
    H_true = np.array(H_raw[idx])
    return H_hat, H_true, idx


def evaluate_antenna_nmse(
    root,
    env_id: str,
    subset: str,
    model,
    nsc: int,
    device: str = "cpu",
    *,
    fit_id: str = DEFAULT_FIT_ID,
) -> dict:
    """Total antenna-domain NMSE (autoencoder + truncation error) vs raw H."""
    H_hat, H_true, idx = reconstruct_antenna(
        root, env_id, subset, model, nsc, device, fit_id=fit_id
    )
    per_user = antenna_nmse(H_true, H_hat)
    return {
        "env_id": env_id,
        "fit_id": fit_id,
        "subset": subset,
        "num_users": int(len(idx)),
        "nmse_mean": float(np.mean(per_user)),
        "nmse_std": float(np.std(per_user)),
        "nmse_per_user": per_user.tolist(),
    }
