"""Few-shot adaptation on E4 from E1 NMSE r=128 checkpoints.

Spec: docs/fewshot_spec.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from csixenv import manifest  # noqa: E402
from csixenv.baselines.pca import train_rms  # noqa: E402
from csixenv.datasets import CSIDataset  # noqa: E402
from csixenv.eval.runner import load_checkpoint  # noqa: E402
from csixenv.models.losses import nmse_loss  # noqa: E402

EXP_NAME = "e4_fewshot_adaptation"
EVAL_ENV = "e4_raymobtime"
FROZEN_FIT = "e1_umi"
REFIT_FIT = "e4_raymobtime"
DEFAULT_BUDGETS = (8, 32, 128, 512, 1400)
DEFAULT_SEEDS = (42, 43, 44, 45, 46)
DEFAULT_CONDITIONS = ("frozen", "refit")
PATIENCE = 10


@dataclass(frozen=True)
class FewShotConfig:
    budgets: tuple[int, ...]
    seeds: tuple[int, ...]
    conditions: tuple[str, ...]
    device: str
    max_epochs: int = 100


def git_commit(root: Path) -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root)
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def resolve_fit_id(condition: str) -> str:
    if condition == "frozen":
        return FROZEN_FIT
    if condition == "refit":
        return REFIT_FIT
    raise ValueError(f"unknown condition: {condition}")


def verify_protocol(root: Path) -> tuple[list[int], list[int], str]:
    manifest.verify(root, EVAL_ENV)
    m = manifest.load(root, EVAL_ENV)
    if m.get("protocol_version") != "v2":
        raise SystemExit(f"{EVAL_ENV} must be protocol v2")
    train_idx = manifest.subset_indices(m, "train")
    test_idx = manifest.subset_indices(m, "test")
    if len(test_idx) != 300:
        raise SystemExit(f"expected 300 test users, got {len(test_idx)}")
    if set(train_idx) & set(test_idx):
        raise SystemExit("train/test overlap in manifest")
    mh = hashlib.sha256((root / "data/manifests" / f"{EVAL_ENV}_manifest.json").read_bytes()).hexdigest()
    return train_idx, test_idx, mh


def sample_users(train_indices: list[int], k: int, seed: int) -> list[int]:
    if k > len(train_indices):
        raise ValueError(f"k={k} exceeds train pool {len(train_indices)}")
    rng = np.random.default_rng(np.random.SeedSequence([k, seed]))
    sel = rng.choice(np.asarray(train_indices, dtype=np.int64), size=k, replace=False)
    return [int(x) for x in sel.tolist()]


def split_train_val(selected: list[int], k: int, seed: int) -> tuple[list[int], list[int]]:
    if k < 32:
        return selected, []
    rng = np.random.default_rng(np.random.SeedSequence([k, seed, 1]))
    perm = np.asarray(selected, dtype=np.int64).copy()
    rng.shuffle(perm)
    n_val = max(1, int(round(0.2 * k)))
    val = [int(x) for x in perm[:n_val].tolist()]
    trn = [int(x) for x in perm[n_val:].tolist()]
    return trn, val


def discover_base_checkpoint(root: Path, seed: int) -> Path:
    p = root / "results/checkpoints" / f"nmse_aligned_r128_seed{seed}.pt"
    if p.exists():
        return p
    p2 = root / "results/checkpoints" / f"nmse_r128_seed{seed}.pt"
    if p2.exists():
        return p2
    raise FileNotFoundError(f"missing r128 NMSE checkpoint for seed {seed}")


def nmse_mean(model, x_norm: np.ndarray, device: str, batch: int = 64) -> float:
    ds = TensorDataset(torch.from_numpy(x_norm.astype(np.float32)))
    dl = DataLoader(ds, batch_size=batch, shuffle=False)
    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for (x,) in dl:
            x = x.to(device)
            x_hat, _ = model(x)
            losses.append(float(nmse_loss(x_hat, x)))
    return float(np.mean(losses))


def train_nmse_fewshot(
    model,
    x_train_norm: np.ndarray,
    x_val_norm: np.ndarray | None,
    *,
    k: int,
    device: str,
    max_epochs: int,
) -> int:
    ds = TensorDataset(torch.from_numpy(x_train_norm.astype(np.float32)))
    dl = DataLoader(ds, batch_size=min(64, k), shuffle=True)
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_state = None
    best_val = float("inf")
    bad_epochs = 0
    ran = 0
    use_early_stop = x_val_norm is not None and len(x_val_norm) > 0 and k >= 32
    model.train()
    for epoch in range(max_epochs):
        for (x,) in dl:
            x = x.to(device)
            optim.zero_grad(set_to_none=True)
            x_hat, _ = model(x)
            loss = nmse_loss(x_hat, x)
            loss.backward()
            optim.step()
        ran = epoch + 1
        if not use_early_stop:
            continue
        model.eval()
        val_nmse = nmse_mean(model, x_val_norm, device=device)
        model.train()
        if val_nmse < best_val:
            best_val = val_nmse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                break
    if use_early_stop and best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return ran


def select_rows(x: np.ndarray, subset_idx: list[int], chosen_users: list[int]) -> np.ndarray:
    pos = {u: i for i, u in enumerate(subset_idx)}
    return np.asarray([x[pos[u]] for u in chosen_users], dtype=np.float32)


def run_experiment(root: Path, cfg: FewShotConfig) -> dict:
    train_idx, test_idx, mhash = verify_protocol(root)
    results: list[dict] = []
    for condition in cfg.conditions:
        fit_id = resolve_fit_id(condition)
        rms = train_rms(root, fit_id)
        ds_train = CSIDataset(root, EVAL_ENV, "train", fit_id=fit_id)
        x_train, _, train_subset_idx = ds_train.numpy()
        ds_test = CSIDataset(root, EVAL_ENV, "test", fit_id=fit_id)
        x_test, _, test_subset_idx = ds_test.numpy()
        if test_subset_idx != test_idx:
            raise SystemExit("test subset indices mismatch with manifest")
        x_test_norm = x_test / rms
        for seed in cfg.seeds:
            ckpt_path = discover_base_checkpoint(root, seed)
            for k in cfg.budgets:
                selected = sample_users(train_idx, k, seed)
                if set(selected) & set(test_idx):
                    raise SystemExit("few-shot selected users overlap test pool")
                train_users, val_users = split_train_val(selected, k, seed)
                xk_train = select_rows(x_train, train_subset_idx, train_users) / rms
                xk_val = (
                    select_rows(x_train, train_subset_idx, val_users) / rms if val_users else None
                )
                model, _ = load_checkpoint(ckpt_path, cfg.device)
                epochs_run = train_nmse_fewshot(
                    model, xk_train, xk_val, k=k, device=cfg.device, max_epochs=cfg.max_epochs
                )
                nmse = nmse_mean(model, x_test_norm, device=cfg.device)
                results.append(
                    {
                        "k": int(k),
                        "seed": int(seed),
                        "condition": condition,
                        "nmse": float(nmse),
                        "epochs_run": int(epochs_run),
                    }
                )
                print(
                    f"{condition} seed={seed} k={k} nmse={nmse:.4f} epochs={epochs_run}",
                    flush=True,
                )
    return {
        "experiment": EXP_NAME,
        "manifest_hash": mhash,
        "git_commit": git_commit(root),
        "results": results,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run E4 few-shot adaptation experiment")
    ap.add_argument("--root", default=".")
    ap.add_argument("--budgets", nargs="+", type=int, default=list(DEFAULT_BUDGETS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    ap.add_argument("--conditions", nargs="+", default=list(DEFAULT_CONDITIONS))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-epochs", type=int, default=100)
    args = ap.parse_args()

    root = Path(args.root).resolve()
    cfg = FewShotConfig(
        budgets=tuple(args.budgets),
        seeds=tuple(args.seeds),
        conditions=tuple(args.conditions),
        device=args.device,
        max_epochs=int(args.max_epochs),
    )
    report = run_experiment(root, cfg)
    log_dir = root / "results/logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = log_dir / f"fewshot_adaptation_e4_{ts}.json"
    out.write_text(json.dumps(report, indent=2))
    latest = log_dir / "fewshot_adaptation_e4_latest.json"
    latest.write_text(json.dumps(report, indent=2))
    print(f"wrote {out.relative_to(root)}")
    print(f"updated {latest.relative_to(root)}")


if __name__ == "__main__":
    main()
