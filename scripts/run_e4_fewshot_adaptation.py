"""Few-shot E4 adaptation from E1 NMSE r=128 checkpoints.

Protocol: docs/fewshot_spec.md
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

from csixenv.git_guard import DirtyTreeError, assert_clean_git  # noqa: E402

from csixenv import manifest  # noqa: E402
from csixenv.baselines.pca import train_rms  # noqa: E402
from csixenv.datasets import CSIDataset  # noqa: E402
from csixenv.eval.runner import load_checkpoint  # noqa: E402
from csixenv.fewshot_preprocess import (  # noqa: E402
    ensure_beams_only_namespace,
    ensure_kshot_namespace,
    ensure_scale_only_namespace,
    kshot_fit_id,
)
from csixenv.models.losses import nmse_loss  # noqa: E402

EXP_NAME = "e4_fewshot_adaptation"
EVAL_ENV = "e4_raymobtime"
FROZEN_FIT = "e1_umi"
REFIT_FIT = "e4_raymobtime"
DEFAULT_BUDGETS = (8, 32, 128, 512, 1372)  # 1372 = full episode-blocked E4 train
DEFAULT_SEEDS = (42, 43, 44, 45, 46)
DEFAULT_CONDITIONS = ("frozen", "refit")
PATIENCE = 30


@dataclass(frozen=True)
class FewShotConfig:
    budgets: tuple[int, ...]
    seeds: tuple[int, ...]
    conditions: tuple[str, ...]
    device: str
    refit_mode: str = "kshot"
    max_epochs_small_k: int = 100
    max_epochs_large_k: int = 300


def git_commit(root: Path) -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root)
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def resolve_fit_id(
    condition: str,
    *,
    k: int | None = None,
    seed: int | None = None,
    refit_mode: str = "kshot",
) -> str:
    if condition == "frozen":
        return FROZEN_FIT
    if condition == "refit":
        if refit_mode == "full":
            return REFIT_FIT
        if refit_mode == "kshot":
            if k is None or seed is None:
                raise ValueError("kshot refit requires k and seed")
            return kshot_fit_id(k, seed)
        raise ValueError(f"unknown refit_mode: {refit_mode}")
    if condition in ("beams_only", "scale_only"):
        if k is None or seed is None:
            raise ValueError(f"{condition} requires k and seed")
        # namespaces created in run_experiment before load
        from csixenv.fewshot_preprocess import beams_only_fit_id, scale_only_fit_id

        return (
            beams_only_fit_id(k, seed)
            if condition == "beams_only"
            else scale_only_fit_id(k, seed)
        )
    raise ValueError(f"unknown condition: {condition}")


def max_epochs_for_k(k: int, cfg: FewShotConfig) -> int:
    return cfg.max_epochs_small_k if k < 32 else cfg.max_epochs_large_k


def verify_protocol(root: Path) -> tuple[list[int], list[int], str]:
    manifest.verify(root, EVAL_ENV)
    m = manifest.load(root, EVAL_ENV)
    if m.get("protocol_version") != "v2":
        raise SystemExit(f"{EVAL_ENV} must be protocol v2")
    train_idx = manifest.subset_indices(m, "train")
    test_idx = manifest.subset_indices(m, "test")
    if not test_idx:
        raise SystemExit(f"{EVAL_ENV} test split is empty")
    if set(train_idx) & set(test_idx):
        raise SystemExit("train/test overlap in manifest")
    mh = hashlib.sha256((root / "data/manifests" / f"{EVAL_ENV}_manifest.json").read_bytes()).hexdigest()
    return train_idx, test_idx, mh


def sample_users(train_indices: list[int], k: int, seed: int) -> list[int]:
    n = len(train_indices)
    if k > n:
        # Episode-blocked train is 1372, not the old IID 1400.
        print(f"warning: k={k} exceeds train pool {n}; clamping to full train")
        k = n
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
    return float(nmse_per_user(model, x_norm, device=device, batch=batch).mean())


def nmse_per_user(model, x_norm: np.ndarray, device: str, batch: int = 64) -> np.ndarray:
    ds = TensorDataset(torch.from_numpy(x_norm.astype(np.float32)))
    dl = DataLoader(ds, batch_size=batch, shuffle=False)
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for (x,) in dl:
            x = x.to(device)
            x_hat, _ = model(x)
            chunks.append(nmse_loss(x_hat, x, reduction="none").detach().cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float64)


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
            best_state = {key: v.detach().cpu().clone() for key, v in model.state_dict().items()}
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


def load_env_tensors(root: Path, fit_id: str, test_idx: list[int]) -> tuple[np.ndarray, np.ndarray, list[int], list[int]]:
    rms = train_rms(root, fit_id)
    ds_train = CSIDataset(root, EVAL_ENV, "train", fit_id=fit_id)
    x_train, _, train_subset_idx = ds_train.numpy()
    ds_test = CSIDataset(root, EVAL_ENV, "test", fit_id=fit_id)
    x_test, _, test_subset_idx = ds_test.numpy()
    if test_subset_idx != test_idx:
        raise SystemExit("test subset indices mismatch with manifest")
    return x_train, x_test / rms, train_subset_idx, test_subset_idx


def run_experiment(root: Path, cfg: FewShotConfig) -> dict:
    train_idx, test_idx, mhash = verify_protocol(root)
    results: list[dict] = []
    for seed in cfg.seeds:
        ckpt_path = discover_base_checkpoint(root, seed)
        for k in cfg.budgets:
            selected = sample_users(train_idx, k, seed)
            if set(selected) & set(test_idx):
                raise SystemExit("few-shot selected users overlap test pool")
            train_users, val_users = split_train_val(selected, k, seed)
            for condition in cfg.conditions:
                if condition == "refit" and cfg.refit_mode == "kshot":
                    ensure_kshot_namespace(root, k=k, seed=seed, train_user_indices=selected)
                elif condition == "beams_only":
                    ensure_beams_only_namespace(
                        root, k=k, seed=seed, train_user_indices=selected
                    )
                elif condition == "scale_only":
                    ensure_scale_only_namespace(
                        root, k=k, seed=seed, train_user_indices=selected
                    )
                fit_id = resolve_fit_id(
                    condition,
                    k=k,
                    seed=seed,
                    refit_mode=cfg.refit_mode,
                )
                x_train, x_test_norm, train_subset_idx, _ = load_env_tensors(
                    root, fit_id, test_idx
                )
                xk_train = select_rows(x_train, train_subset_idx, train_users)
                rms = train_rms(root, fit_id)
                xk_train = xk_train / rms
                xk_val = (
                    select_rows(x_train, train_subset_idx, val_users) / rms if val_users else None
                )
                model, _ = load_checkpoint(ckpt_path, cfg.device)
                epochs_run = train_nmse_fewshot(
                    model,
                    xk_train,
                    xk_val,
                    k=k,
                    device=cfg.device,
                    max_epochs=max_epochs_for_k(k, cfg),
                )
                pu = nmse_per_user(model, x_test_norm, device=cfg.device)
                nmse = float(pu.mean())
                results.append(
                    {
                        "k": int(k),
                        "seed": int(seed),
                        "condition": condition,
                        "fit_id": fit_id,
                        "refit_mode": cfg.refit_mode if condition == "refit" else None,
                        "nmse": nmse,
                        "epochs_run": int(epochs_run),
                        "per_user_nmse": pu.tolist(),
                    }
                )
                print(
                    f"{condition} seed={seed} k={k} fit={fit_id} "
                    f"nmse={nmse:.4f} epochs={epochs_run}",
                    flush=True,
                )
    return {
        "experiment": EXP_NAME,
        "manifest_hash": mhash,
        "git_commit": git_commit(root),
        "refit_mode": cfg.refit_mode,
        "results": results,
    }


def main() -> None:
    try:
        assert_clean_git(Path(__file__).resolve().parents[1])
    except DirtyTreeError as exc:
        raise SystemExit(str(exc)) from exc
    ap = argparse.ArgumentParser(description="Run E4 few-shot adaptation experiment")
    ap.add_argument("--rank", type=int, default=128, help="base checkpoint rank (must be 128)")
    ap.add_argument("--target-env", default=EVAL_ENV, help="target environment id")
    ap.add_argument("--base-env", default=FROZEN_FIT, help="frozen preprocessing fit id")
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default=None, help="optional JSON output path")
    ap.add_argument("--budgets", nargs="+", type=int, default=list(DEFAULT_BUDGETS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    ap.add_argument("--conditions", nargs="+", default=list(DEFAULT_CONDITIONS))
    ap.add_argument(
        "--refit-mode",
        choices=("kshot", "full"),
        default="kshot",
        help="refit preprocessing: k-shot namespace (default) or full E4 train fit",
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-epochs-small-k", type=int, default=100, help="epochs when k<32")
    ap.add_argument("--max-epochs-large-k", type=int, default=300, help="epochs when k>=32")
    args = ap.parse_args()

    if int(args.rank) != 128:
        raise SystemExit("few-shot experiment is defined for r=128 only")
    if str(args.target_env) != EVAL_ENV:
        raise SystemExit(f"only {EVAL_ENV} is supported")
    if str(args.base_env) != FROZEN_FIT:
        raise SystemExit(f"frozen fit must be {FROZEN_FIT}")
    root = Path(args.root).resolve()
    cfg = FewShotConfig(
        budgets=tuple(args.budgets),
        seeds=tuple(args.seeds),
        conditions=tuple(args.conditions),
        device=args.device,
        refit_mode=str(args.refit_mode),
        max_epochs_small_k=int(args.max_epochs_small_k),
        max_epochs_large_k=int(args.max_epochs_large_k),
    )
    report = run_experiment(root, cfg)
    log_dir = root / "results/logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    hybrid_only = set(cfg.conditions).issubset({"beams_only", "scale_only"})
    default_name = (
        f"fewshot_hybrids_e4_{ts}.json"
        if hybrid_only
        else f"fewshot_adaptation_e4_{ts}.json"
    )
    out = Path(args.out) if args.out else log_dir / default_name
    if not out.is_absolute():
        out = root / out
    out.write_text(json.dumps(report, indent=2))
    latest_name = (
        "fewshot_hybrids_e4_latest.json"
        if hybrid_only
        else "fewshot_adaptation_e4_latest.json"
    )
    latest = log_dir / latest_name
    latest.write_text(json.dumps(report, indent=2))
    try:
        print(f"wrote {out.relative_to(root)}")
    except ValueError:
        print(f"wrote {out}")
    print(f"updated {latest.relative_to(root)}")


if __name__ == "__main__":
    main()
