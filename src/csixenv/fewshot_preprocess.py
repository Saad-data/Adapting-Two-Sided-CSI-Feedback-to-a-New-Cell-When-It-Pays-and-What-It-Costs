"""Per-(k, seed) E4 fit namespaces for few-shot refit and hybrids."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from csixenv.fitted import fitted_dir, processed_env_dir, resolve_fitted_dir, sha256_file
from csixenv.transforms import fit_beam_selection, forward

EVAL_ENV = "e4_raymobtime"
E1 = "e1_umi"


def kshot_fit_id(k: int, seed: int) -> str:
    return f"e4_raymobtime_k{int(k)}_seed{int(seed)}"


def beams_only_fit_id(k: int, seed: int) -> str:
    return f"e4_beams_e1_scale_k{int(k)}_seed{int(seed)}"


def scale_only_fit_id(k: int, seed: int) -> str:
    return f"e1_beams_e4_scale_k{int(k)}_seed{int(seed)}"


def _load_cfg(root: Path) -> tuple[int, int, tuple[int, int]]:
    cfg = yaml.safe_load((root / "configs/default.yaml").read_text())
    nb = int(cfg["transform"]["nb"])
    k_dct = int(cfg["transform"]["k_dct"])
    panel = tuple(cfg["system"]["panel"])
    return nb, k_dct, panel


def ensure_kshot_namespace(
    root: Path,
    *,
    k: int,
    seed: int,
    train_user_indices: list[int],
) -> str:
    """Fit beams + train_rms on k users; transform all E4 users into by_fit namespace."""
    fit_id = kshot_fit_id(k, seed)
    fitted_root = fitted_dir(root, fit_id)
    proc_dir = processed_env_dir(root, EVAL_ENV, fit_id)
    beam_file = fitted_root / "beam_indices.npy"
    scale_file = fitted_root / "scale.json"
    x_file = proc_dir / "x.npy"

    if x_file.exists() and beam_file.exists() and scale_file.exists():
        return fit_id

    nb, k_dct, panel = _load_cfg(root)
    raw = root / "data/raw" / EVAL_ENV / "H.npy"
    if not raw.exists():
        raise FileNotFoundError(f"missing raw channels: {raw}")
    H = np.load(raw, mmap_mode="r")
    train_user_indices = sorted(int(u) for u in train_user_indices)
    H_train = np.array(H[train_user_indices], dtype=np.complex128, copy=True)
    beam_indices = fit_beam_selection(H_train, nb=nb, panel=panel)

    H_full = np.array(H, dtype=np.complex128, copy=True)
    x, user_scale = forward(H_full, beam_indices, k_dct=k_dct, panel=panel)

    train_x = x[np.asarray(train_user_indices, dtype=np.int64)]
    train_rms = float(np.sqrt(np.mean(train_x.astype(np.float64) ** 2)))

    fitted_root.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)
    np.save(beam_file, beam_indices)
    scale_file.write_text(json.dumps({"train_rms": train_rms}, indent=2))
    np.save(x_file, x)
    np.save(proc_dir / "user_scale.npy", user_scale)
    (fitted_root / "fit_meta.json").write_text(
        json.dumps(
            {
                "fit_env": fit_id,
                "k_shot": int(k),
                "seed": int(seed),
                "num_train_users": len(train_user_indices),
                "train_user_indices": train_user_indices,
                "raw_h_sha256": sha256_file(raw),
            },
            indent=2,
        )
    )
    return fit_id


def ensure_beams_only_namespace(
    root: Path,
    *,
    k: int,
    seed: int,
    train_user_indices: list[int],
) -> str:
    """k-shot E4 beams + frozen E1 train_rms (beams-only few-shot)."""
    fit_id = beams_only_fit_id(k, seed)
    fitted_root = fitted_dir(root, fit_id)
    proc_dir = processed_env_dir(root, EVAL_ENV, fit_id)
    beam_file = fitted_root / "beam_indices.npy"
    scale_file = fitted_root / "scale.json"
    x_file = proc_dir / "x.npy"
    if x_file.exists() and beam_file.exists() and scale_file.exists():
        return fit_id

    nb, k_dct, panel = _load_cfg(root)
    raw = root / "data/raw" / EVAL_ENV / "H.npy"
    H = np.load(raw, mmap_mode="r")
    train_user_indices = sorted(int(u) for u in train_user_indices)
    H_train = np.array(H[train_user_indices], dtype=np.complex128, copy=True)
    beam_indices = fit_beam_selection(H_train, nb=nb, panel=panel)
    H_full = np.array(H, dtype=np.complex128, copy=True)
    x, user_scale = forward(H_full, beam_indices, k_dct=k_dct, panel=panel)

    e1_scale = json.loads((resolve_fitted_dir(root, E1) / "scale.json").read_text())
    train_rms = float(e1_scale["train_rms"])

    fitted_root.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)
    np.save(beam_file, beam_indices)
    scale_file.write_text(
        json.dumps(
            {
                "train_rms": train_rms,
                "scale_source": E1,
                "note": "beams-only: k-shot beams, E1 train_rms",
            },
            indent=2,
        )
    )
    np.save(x_file, x.astype(np.float32))
    np.save(proc_dir / "user_scale.npy", user_scale)
    (fitted_root / "fit_meta.json").write_text(
        json.dumps(
            {
                "fit_env": fit_id,
                "condition": "beams_only",
                "k_shot": int(k),
                "seed": int(seed),
                "train_user_indices": train_user_indices,
                "raw_h_sha256": sha256_file(raw),
            },
            indent=2,
        )
    )
    return fit_id


def ensure_scale_only_namespace(
    root: Path,
    *,
    k: int,
    seed: int,
    train_user_indices: list[int],
) -> str:
    """Frozen E1 beams + k-shot train_rms (scale-only few-shot)."""
    fit_id = scale_only_fit_id(k, seed)
    fitted_root = fitted_dir(root, fit_id)
    proc_dir = processed_env_dir(root, EVAL_ENV, fit_id)
    beam_file = fitted_root / "beam_indices.npy"
    scale_file = fitted_root / "scale.json"
    x_file = proc_dir / "x.npy"
    if x_file.exists() and beam_file.exists() and scale_file.exists():
        return fit_id

    _, k_dct, panel = _load_cfg(root)
    raw = root / "data/raw" / EVAL_ENV / "H.npy"
    H = np.load(raw, mmap_mode="r")
    train_user_indices = sorted(int(u) for u in train_user_indices)
    beam_indices = np.load(resolve_fitted_dir(root, E1) / "beam_indices.npy")
    H_full = np.array(H, dtype=np.complex128, copy=True)
    x, user_scale = forward(H_full, beam_indices, k_dct=k_dct, panel=panel)
    train_x = x[np.asarray(train_user_indices, dtype=np.int64)]
    train_rms = float(np.sqrt(np.mean(train_x.astype(np.float64) ** 2)))

    fitted_root.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)
    np.save(beam_file, beam_indices)
    scale_file.write_text(
        json.dumps(
            {
                "train_rms": train_rms,
                "beam_source": E1,
                "note": "scale-only: E1 beams, k-shot train_rms",
            },
            indent=2,
        )
    )
    np.save(x_file, x.astype(np.float32))
    np.save(proc_dir / "user_scale.npy", user_scale)
    (fitted_root / "fit_meta.json").write_text(
        json.dumps(
            {
                "fit_env": fit_id,
                "condition": "scale_only",
                "k_shot": int(k),
                "seed": int(seed),
                "train_user_indices": train_user_indices,
                "raw_h_sha256": sha256_file(raw),
            },
            indent=2,
        )
    )
    return fit_id
