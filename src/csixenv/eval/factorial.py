"""E4 v2 factorial transfer cells (beam / scale / weight decomposition)."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from csixenv import manifest
from csixenv.baselines.pca import train_rms
from csixenv.datasets import CSIDataset
from csixenv.eval.bootstrap import bootstrap_block_mean_ci, test_episode_ids
from csixenv.eval.runner import load_checkpoint
from csixenv.fitted import DEFAULT_FIT_ID, processed_env_dir, resolve_fitted_dir
from csixenv.models.losses import nmse_loss
from csixenv.transforms import forward, to_beamspace

EVAL_ENV = "e4_raymobtime"
SUBSET = "test"
E1 = DEFAULT_FIT_ID
E4 = EVAL_ENV
CELL_B_TENSOR_FIT = "e4_beams_e1_scale"
CELL_F_TENSOR_FIT = "e1_beams_e4_scale"  # scale-only hybrid
DEFAULT_RANKS = (32, 64, 128, 256)
# Canonical order for new tables. "D" remains an alias of D_transplant.
CELL_ORDER = ("A", "B", "F", "C", "D_transplant", "E")
# Paper / legacy log key order (D = D_transplant).
CELL_ORDER_LEGACY = ("A", "B", "F", "C", "D", "E")


@dataclass(frozen=True)
class FactorialCell:
    key: str
    label: str
    slug: str
    beam_fit: str
    scale_fit: str
    weight_fit: str
    tensor_fit: str | None
    checkpoint: str  # "e1" | "e4" | "d_scratch"


CELLS: dict[str, FactorialCell] = {
    "A": FactorialCell("A", "zero-shot", "zero_shot", E1, E1, E1, E1, "e1"),
    "B": FactorialCell(
        "B", "beam-only-clean", "beam_only_clean", E4, E1, E1, CELL_B_TENSOR_FIT, "e1"
    ),
    "F": FactorialCell(
        "F",
        "scale-only",
        "scale_only",
        E1,
        E4,
        E1,
        CELL_F_TENSOR_FIT,
        "e1",
    ),
    "C": FactorialCell(
        "C",
        "target-preproc+source-weights",
        "cell_C_target_preproc",
        E4,
        E4,
        E1,
        E4,
        "e1",
    ),
    # θ_{E4|P_E4} trained under E4 prep, scored under P_E1 (weight transplant).
    "D_transplant": FactorialCell(
        "D_transplant",
        "weight-transplant θ_{E4|P_E4}@P_E1",
        "weight_transplant",
        E1,
        E1,
        E4,
        E1,
        "e4",
    ),
    # Scratch train under P_E1 from intended 0.602 init (not yet required for Phase 0).
    "D_scratch": FactorialCell(
        "D_scratch",
        "weight-scratch under P_E1",
        "weight_scratch_P_E1",
        E1,
        E1,
        E4,
        E1,
        "d_scratch",
    ),
    "E": FactorialCell(
        "E", "target-matched-reference", "full_oracle", E4, E4, E4, E4, "e4"
    ),
}
# Backward-compatible alias: old "D" means the transplant cell.
CELLS["D"] = CELLS["D_transplant"]


def resolve_cell(key: str) -> FactorialCell:
    """Lookup by canonical or legacy key (D → D_transplant)."""
    k = key.strip()
    if k not in CELLS:
        raise KeyError(f"unknown factorial cell {key!r}; known={sorted(CELLS)}")
    return CELLS[k]


class _ArraySet(torch.utils.data.Dataset):
    def __init__(self, x_norm: np.ndarray):
        self.x = torch.from_numpy(x_norm.astype(np.float32))

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], idx


def manifest_sha256(root: Path) -> str:
    path = root / "data/manifests" / f"{EVAL_ENV}_manifest.json"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_v2(root: Path) -> list[int]:
    manifest.verify(root, EVAL_ENV)
    m = manifest.load(root, EVAL_ENV)
    if m.get("protocol_version") != "v2":
        raise SystemExit(f"{EVAL_ENV} must be protocol v2")
    test_idx = manifest.subset_indices(m, SUBSET)
    if not test_idx:
        raise SystemExit(f"{EVAL_ENV} {SUBSET} split is empty")
    return test_idx


def parse_seed(path: Path) -> int:
    m = re.search(r"_seed(\d+)", path.stem)
    return int(m.group(1)) if m else -1


def _dedupe_by_seed(paths: list[Path]) -> list[Path]:
    """Keep one checkpoint per seed; prefer earlier paths (aligned before sweep)."""
    by_seed: dict[int, Path] = {}
    for p in paths:
        seed = parse_seed(p)
        if seed not in by_seed:
            by_seed[seed] = p
    return [by_seed[s] for s in sorted(by_seed)]


def discover_e1_checkpoints(root: Path, r: int) -> list[Path]:
    ckpt_dir = root / "results/checkpoints"
    # Prefer aligned naming; fall back to sweep copies of the same weights.
    patterns = [f"nmse_aligned_r{r}_seed*.pt", f"nmse_r{r}_seed*.pt"]
    paths: list[Path] = []
    for pat in patterns:
        paths.extend(sorted(ckpt_dir.glob(pat)))
    paths = [
        p for p in paths if "e4_raymobtime" not in p.stem and "linear" not in p.stem
    ]
    paths = _dedupe_by_seed(paths)
    if not paths:
        raise FileNotFoundError(f"no E1 nmse r={r} checkpoints")
    return paths


def discover_e4_checkpoints(root: Path, r: int) -> list[Path]:
    paths = sorted((root / "results/checkpoints").glob(f"nmse_e4_raymobtime_r{r}_seed*.pt"))
    paths = [p for p in paths if "linear" not in p.stem]
    paths = _dedupe_by_seed(paths)
    if not paths:
        raise FileNotFoundError(f"no E4 oracle r={r} checkpoints")
    return paths


def discover_d_scratch_checkpoints(root: Path, r: int) -> list[Path]:
    """Checkpoints for Cell D_scratch: trained under P_E1 from intended init."""
    paths = sorted((root / "results/checkpoints").glob(f"nmse_d_scratch_r{r}_seed*.pt"))
    paths = _dedupe_by_seed(paths)
    if not paths:
        raise FileNotFoundError(f"no D_scratch r={r} checkpoints (train under P_E1 first)")
    return paths


def discover_checkpoints_for_cell(root: Path, cell: FactorialCell, r: int) -> list[Path]:
    if cell.checkpoint == "e4":
        return discover_e4_checkpoints(root, r)
    if cell.checkpoint == "d_scratch":
        return discover_d_scratch_checkpoints(root, r)
    return discover_e1_checkpoints(root, r)


def load_cfg(root: Path) -> dict:
    return yaml.safe_load((root / "configs/default.yaml").read_text())


def build_tensor_on_the_fly(
    root: Path,
    user_indices: list[int],
    cell: FactorialCell,
) -> np.ndarray:
    cfg = load_cfg(root)
    k_dct = int(cfg["transform"]["k_dct"])
    panel = tuple(cfg["system"]["panel"])
    H = np.load(root / "data/raw" / EVAL_ENV / "H.npy", mmap_mode="r")
    beam_idx = np.load(resolve_fitted_dir(root, cell.beam_fit) / "beam_indices.npy")
    H_sub = np.array(H[user_indices], dtype=np.complex128, copy=True)
    x, _ = forward(H_sub, beam_idx, k_dct=k_dct, panel=panel)
    rms = train_rms(root, cell.scale_fit)
    return x / rms


def load_normalized_tensor(root: Path, cell: FactorialCell) -> np.ndarray:
    rms = train_rms(root, cell.scale_fit)
    if cell.tensor_fit is not None:
        proc = processed_env_dir(root, EVAL_ENV, cell.tensor_fit)
        if (proc / "x.npy").exists():
            x, _, _ = CSIDataset(root, EVAL_ENV, SUBSET, fit_id=cell.tensor_fit).numpy()
            return x / rms
    test_idx = verify_v2(root)
    return build_tensor_on_the_fly(root, test_idx, cell)


def eval_model_on_x(
    model,
    x_norm: np.ndarray,
    device: str,
    batch: int = 64,
) -> tuple[float, np.ndarray]:
    """Exact mean-of-per-user-NMSE via unreduced batch accumulation.

    Returns ``(mean, per_user_vector)`` with ``per_user_vector.shape == (N,)``.
    """
    loader = DataLoader(_ArraySet(x_norm), batch_size=batch, shuffle=False, drop_last=False)
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for batch_x, _ in loader:
            batch_x = batch_x.to(device)
            x_hat, _ = model(batch_x)
            chunks.append(nmse_loss(x_hat, batch_x, reduction="none").detach().cpu().numpy())
    per_user = np.concatenate(chunks, axis=0).astype(np.float64)
    return float(per_user.mean()), per_user


def per_user_nmse_on_x(
    model,
    x_norm: np.ndarray,
    device: str,
    batch: int = 64,
) -> np.ndarray:
    """Per-user transform NMSE; identical to ``eval_model_on_x(...)[1]``."""
    _, per_user = eval_model_on_x(model, x_norm, device, batch=batch)
    return per_user


def eval_model_on_x_batched_mean(
    model,
    x_norm: np.ndarray,
    device: str,
    batch: int = 64,
) -> float:
    """Legacy mean-of-batch-means (pre-fix). Kept for verification only."""
    loader = DataLoader(_ArraySet(x_norm), batch_size=batch, shuffle=False, drop_last=False)
    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for batch_x, _ in loader:
            batch_x = batch_x.to(device)
            x_hat, _ = model(batch_x)
            losses.append(float(nmse_loss(x_hat, batch_x)))
    return float(np.mean(losses))


def post_scale_rms_stats(x_norm: np.ndarray) -> dict[str, float]:
    flat = x_norm.reshape(len(x_norm), -1)
    per_user = np.sqrt(np.mean(flat.astype(np.float64) ** 2, axis=1))
    return {
        "mean": float(per_user.mean()),
        "std": float(per_user.std()),
        "median": float(np.median(per_user)),
        "p05": float(np.percentile(per_user, 5)),
        "p95": float(np.percentile(per_user, 95)),
    }


def scale_diagnostic_row(root: Path, cell: FactorialCell) -> dict:
    x_norm = load_normalized_tensor(root, cell)
    return {
        "cell": cell.key,
        "beam_fit": cell.beam_fit,
        "scale_fit": cell.scale_fit,
        "train_rms": float(train_rms(root, cell.scale_fit)),
        "post_scale_rms": post_scale_rms_stats(x_norm),
    }


def scale_diagnostic_table(root: Path, cells: tuple[str, ...] = ("A", "B", "C")) -> list[dict]:
    return [scale_diagnostic_row(root, CELLS[k]) for k in cells]


def eval_cell(
    root: Path,
    cell: FactorialCell,
    r: int,
    device: str,
    *,
    per_user: bool = False,
    bootstrap: bool = False,
    bootstrap_seed: int = 0,
) -> dict:
    test_idx = verify_v2(root)
    x_norm = load_normalized_tensor(root, cell)
    if len(x_norm) != len(test_idx):
        raise SystemExit(
            f"tensor length {len(x_norm)} != test split {len(test_idx)} for cell {cell.key}"
        )
    ckpts = discover_checkpoints_for_cell(root, cell, r)
    per_seed: list[dict] = []
    per_user_by_seed: list[np.ndarray] = []
    for ckpt_path in ckpts:
        seed = parse_seed(ckpt_path)
        model, meta = load_checkpoint(ckpt_path, device)
        nmse, pu = eval_model_on_x(model, x_norm, device)
        if per_user or bootstrap:
            per_user_by_seed.append(pu)
        per_seed.append(
            {
                "seed": seed,
                "checkpoint": str(ckpt_path.relative_to(root)),
                "transform_nmse": nmse,
                "checkpoint_fit_id": meta.get("fit_id"),
            }
        )
    vals = [row["transform_nmse"] for row in per_seed]
    tensor_src = (
        f"by_fit/{cell.tensor_fit}/{EVAL_ENV}"
        if cell.tensor_fit
        and (processed_env_dir(root, EVAL_ENV, cell.tensor_fit) / "x.npy").exists()
        else f"raw_H beams={cell.beam_fit} scale={cell.scale_fit}"
    )
    out = {
        "cell": cell.key,
        "label": cell.label,
        "slug": cell.slug,
        "beam_fit": cell.beam_fit,
        "scale_fit": cell.scale_fit,
        "weight_fit": cell.weight_fit,
        "tensor_source": tensor_src,
        "nmse": {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "n": len(vals),
        },
        "per_seed": per_seed,
    }
    if per_user or bootstrap:
        per_user_mean = np.mean(np.stack(per_user_by_seed, axis=0), axis=0)
        out["per_user_nmse"] = per_user_mean.tolist()
        out["per_user_nmse_stats"] = {
            "mean": float(per_user_mean.mean()),
            "std": float(per_user_mean.std()),
            "median": float(np.median(per_user_mean)),
            "p05": float(np.percentile(per_user_mean, 5)),
            "p95": float(np.percentile(per_user_mean, 95)),
        }
        if bootstrap:
            # E4: episode-blocked cluster bootstrap (users within an episode
            # are correlated). User-level resampling understates uncertainty.
            ep = test_episode_ids(root, EVAL_ENV, test_idx)
            out["nmse"]["bootstrap_95ci"] = bootstrap_block_mean_ci(
                per_user_mean, ep, seed=bootstrap_seed
            )
    return out


def beam_energy_retention(
    root: Path,
    user_indices: list[int],
    beam_fit: str,
    panel: tuple[int, int],
) -> dict[str, float]:
    H = np.load(root / "data/raw" / EVAL_ENV / "H.npy", mmap_mode="r")
    beam_idx = np.load(resolve_fitted_dir(root, beam_fit) / "beam_indices.npy")
    ratios: list[float] = []
    for u in user_indices:
        B = to_beamspace(H[u : u + 1], panel)
        total = float(np.sum(np.abs(B) ** 2))
        kept = float(np.sum(np.abs(B[:, beam_idx, :]) ** 2))
        if total > 0:
            ratios.append(kept / total)
    arr = np.asarray(ratios, dtype=np.float64)
    return {
        "beam_fit": beam_fit,
        "n_users": len(arr),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p05": float(np.percentile(arr, 5)),
        "p95": float(np.percentile(arr, 95)),
    }


def random_beam_retention(
    root: Path,
    user_indices: list[int],
    panel: tuple[int, int],
    nb: int,
    seed: int = 0,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    nt = panel[0] * panel[1]
    beam_idx = np.sort(rng.choice(nt, size=nb, replace=False))
    H = np.load(root / "data/raw" / EVAL_ENV / "H.npy", mmap_mode="r")
    ratios: list[float] = []
    for u in user_indices:
        B = to_beamspace(H[u : u + 1], panel)
        total = float(np.sum(np.abs(B) ** 2))
        kept = float(np.sum(np.abs(B[:, beam_idx, :]) ** 2))
        if total > 0:
            ratios.append(kept / total)
    arr = np.asarray(ratios, dtype=np.float64)
    return {
        "beam_fit": f"random_{nb}_seed{seed}",
        "n_users": len(arr),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p05": float(np.percentile(arr, 5)),
        "p95": float(np.percentile(arr, 95)),
    }


def gap_table(results: dict[str, dict]) -> dict:
    a = results["A"]["nmse"]["mean"]
    e = results["E"]["nmse"]["mean"]
    total = a - e
    out = {"A_zero_shot": a, "E_full_oracle": e, "total_gap_A_minus_E": total, "cells": {}}
    for key, row in results.items():
        m = row["nmse"]["mean"]
        out["cells"][key] = {
            "nmse": m,
            "delta_vs_A": m - a,
            "fraction_of_total_gap": (a - m) / total if total > 0 else None,
        }
    return out


def load_rank_reports(root: Path, ranks: tuple[int, ...] = DEFAULT_RANKS) -> dict[str, dict]:
    root = Path(root)
    log_dir = root / "results/logs"
    out: dict[str, dict] = {}
    for r in ranks:
        latest = log_dir / f"e4_v2_factorial_transfer_r{r}_latest.json"
        if not latest.exists():
            cands = sorted(log_dir.glob(f"e4_v2_factorial_transfer_r{r}_*.json"))
            if not cands:
                raise FileNotFoundError(f"no factorial log for r={r}")
            latest = cands[-1]
        out[str(r)] = json.loads(latest.read_text())
    return out


def aggregate_multi_rank(reports_by_rank: dict[str, dict]) -> dict:
    ranks = sorted(int(r) for r in reports_by_rank)
    by_rank: dict[str, dict] = {}
    for r in ranks:
        rep = reports_by_rank[str(r)]
        by_rank[str(r)] = {
            "results": rep.get("results", {}),
            "gap_analysis": rep.get("gap_analysis"),
        }
    return {
        "eval_type": "e4_v2_factorial_transfer_multi_rank",
        "ranks": ranks,
        "by_rank": by_rank,
    }


def write_multi_rank_summary(root: Path) -> Path | None:
    """Aggregate all available per-rank factorial logs on disk."""
    root = Path(root)
    log_dir = root / "results/logs"
    reports: dict[str, dict] = {}
    for r in DEFAULT_RANKS:
        latest = log_dir / f"e4_v2_factorial_transfer_r{r}_latest.json"
        if latest.exists():
            reports[str(r)] = json.loads(latest.read_text())
    if len(reports) < 2:
        return None
    multi = aggregate_multi_rank(reports)
    out = log_dir / "e4_v2_factorial_transfer_multi_rank_latest.json"
    out.write_text(json.dumps(multi, indent=2))
    return out
