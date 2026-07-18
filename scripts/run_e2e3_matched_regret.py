#!/usr/bin/env python
"""E2/E3 same-pool zero-shot vs matched oracle + transfer regret.

Same test pool for both:
  zero-shot — E1 NMSE checkpoints on by_fit/e1_umi/<env>/
  matched   — <env> oracle checkpoints on by_fit/<env>/<env>/
  regret    — zero_shot − matched (transform NMSE)

Usage:
  python scripts/run_e2e3_matched_regret.py --ranks 32 64 128 256
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from csixenv.git_guard import DirtyTreeError, assert_clean_git  # noqa: E402
from csixenv.baselines.pca import train_rms  # noqa: E402
from csixenv.datasets import CSIDataset  # noqa: E402
from csixenv.eval.runner import load_checkpoint  # noqa: E402
from csixenv.models.losses import nmse_loss  # noqa: E402

ENVS = ("e2_uma", "e3_rma")
DEFAULT_RANKS = (32, 64, 128, 256)


class _NormSet(torch.utils.data.Dataset):
    def __init__(self, base: CSIDataset, rms: float):
        self.base = base
        self.rms = rms

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, user = self.base[idx]
        return x / self.rms, user


def parse_seed(path: Path) -> int:
    m = re.search(r"_seed(\d+)", path.stem)
    return int(m.group(1)) if m else -1


def discover_e1(root: Path, r: int) -> list[Path]:
    ckpt_dir = root / "results/checkpoints"
    paths = sorted(ckpt_dir.glob(f"nmse_aligned_r{r}_seed*.pt"))
    if not paths:
        paths = sorted(ckpt_dir.glob(f"nmse_r{r}_seed*.pt"))
    paths = [p for p in paths if "e2_" not in p.stem and "e3_" not in p.stem and "e4_" not in p.stem and "linear" not in p.stem]
    by: dict[int, Path] = {}
    for p in paths:
        s = parse_seed(p)
        if s not in by:
            by[s] = p
    return [by[s] for s in sorted(by)]


def discover_matched(root: Path, env: str, r: int) -> list[Path]:
    paths = sorted((root / "results/checkpoints").glob(f"nmse_{env}_r{r}_seed*.pt"))
    paths = [p for p in paths if "linear" not in p.stem]
    by: dict[int, Path] = {}
    for p in paths:
        s = parse_seed(p)
        if s not in by:
            by[s] = p
    if not by:
        raise FileNotFoundError(f"no matched checkpoints for {env} r={r}")
    return [by[s] for s in sorted(by)]


def eval_nmse(model, loader, device: str) -> tuple[float, np.ndarray]:
    model.eval()
    chunks = []
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)
            x_hat, _ = model(x)
            chunks.append(nmse_loss(x_hat, x, reduction="none").detach().cpu().numpy())
    pu = np.concatenate(chunks).astype(np.float64)
    return float(pu.mean()), pu


def eval_condition(
    root: Path,
    env: str,
    fit_id: str,
    ckpts: list[Path],
    device: str,
) -> dict:
    rms = train_rms(root, fit_id)
    ds = CSIDataset(root, env, "test", fit_id=fit_id)
    loader = DataLoader(_NormSet(ds, rms), batch_size=64, shuffle=False)
    per_seed = []
    per_user_by_seed = []
    for ckpt in ckpts:
        model, meta = load_checkpoint(ckpt, device)
        nmse, pu = eval_nmse(model, loader, device)
        per_user_by_seed.append(pu)
        per_seed.append(
            {
                "seed": parse_seed(ckpt),
                "checkpoint": str(ckpt.relative_to(root)),
                "transform_nmse": nmse,
            }
        )
    vals = [r["transform_nmse"] for r in per_seed]
    pu_mean = np.mean(np.stack(per_user_by_seed, axis=0), axis=0)
    return {
        "fit_id": fit_id,
        "num_test_users": len(ds),
        "nmse": {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)},
        "per_seed": per_seed,
        "per_user_nmse": pu_mean.tolist(),
    }


def main() -> None:
    try:
        assert_clean_git(Path(__file__).resolve().parents[1])
    except DirtyTreeError as exc:
        raise SystemExit(str(exc)) from exc

    ap = argparse.ArgumentParser(description="E2/E3 same-pool zero-shot vs matched regret")
    ap.add_argument("--root", default=".")
    ap.add_argument("--ranks", nargs="*", type=int, default=list(DEFAULT_RANKS))
    ap.add_argument("--envs", nargs="*", default=list(ENVS))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    root = Path(args.root).resolve()

    by_rank: dict[str, dict] = {}
    for r in args.ranks:
        print(f"\n=== r={r} ===")
        e1_ckpts = discover_e1(root, r)
        env_rows = {}
        for env in args.envs:
            zs = eval_condition(root, env, "e1_umi", e1_ckpts, args.device)
            matched_ckpts = discover_matched(root, env, r)
            mt = eval_condition(root, env, env, matched_ckpts, args.device)
            regret = zs["nmse"]["mean"] - mt["nmse"]["mean"]
            env_rows[env] = {
                "zero_shot": zs,
                "matched": mt,
                "regret_zero_minus_matched": regret,
                "relative_regret": regret / zs["nmse"]["mean"] if zs["nmse"]["mean"] else None,
            }
            print(
                f"  {env}: zs={zs['nmse']['mean']:.4f}±{zs['nmse']['std']:.4f}  "
                f"matched={mt['nmse']['mean']:.4f}±{mt['nmse']['std']:.4f}  "
                f"regret={regret:+.4f}"
            )
        by_rank[str(r)] = env_rows

    report = {
        "eval_type": "e2e3_same_pool_matched_regret",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "subset": "test",
            "zero_shot_fit": "e1_umi",
            "matched_fit": "env_id",
            "note": "same manifest test pool for zero-shot and matched",
        },
        "by_rank": by_rank,
    }
    log_dir = root / "results/logs"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = log_dir / f"e2e3_matched_regret_{stamp}.json"
    latest = log_dir / "e2e3_matched_regret_latest.json"
    text = json.dumps(report, indent=2)
    out.write_text(text)
    latest.write_text(text)
    print(f"\nwrote {latest.relative_to(root)}")


if __name__ == "__main__":
    main()
