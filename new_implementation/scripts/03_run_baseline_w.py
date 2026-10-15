#!/usr/bin/env python
"""Fair W baseline: adequate budget, all five E1 seeds, holdout early-stop, epoch-0 OK."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "new_implementation"))

from adapt.constants import E1, SUBSET_SEEDS  # noqa: E402
from adapt.cost_ledger import cell_w_cost, per_ue_ft_cost  # noqa: E402
from adapt.pools import (  # noqa: E402
    draw_collection,
    eligible_collect_pool,
    load_H_included_test,
    load_cfg,
    load_x_e1,
    repo_root,
)
from adapt.stats import summarize_with_ci  # noqa: E402
from csixenv.baselines.pca import train_rms  # noqa: E402
from csixenv.eval.deployment import evaluate, make_torch_codec  # noqa: E402
from csixenv.eval.factorial import discover_e1_checkpoints  # noqa: E402
from csixenv.eval.runner import load_checkpoint  # noqa: E402
from csixenv.fitted import resolve_fitted_dir  # noqa: E402
from csixenv.models.losses import nmse_loss  # noqa: E402


def set_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def epoch_budget(k: int) -> int:
    """Adequate budget (vs previous short caps)."""
    if k < 32:
        return 100
    if k < 128:
        return 150
    if k < 512:
        return 200
    return 250


def fine_tune_with_val(model, x_tr, x_va, device, max_epochs, seed: int, patience: int = 20) -> dict:
    set_seeds(seed)
    model = model.to(device)
    model.eval()
    best_state = copy.deepcopy(model.state_dict())
    if len(x_va):
        with torch.no_grad():
            xb = torch.from_numpy(x_va.astype(np.float32)).to(device)
            best_val = float(nmse_loss(model(xb)[0], xb).item())
    else:
        best_val = float("inf")

    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    dl = DataLoader(
        TensorDataset(torch.from_numpy(x_tr.astype(np.float32))),
        batch_size=min(64, len(x_tr)),
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    bad = 0
    history = [{"epoch": 0, "val": best_val}]
    for ep in range(1, max_epochs + 1):
        model.train()
        for (xb,) in dl:
            xb = xb.to(device)
            opt.zero_grad(set_to_none=True)
            nmse_loss(model(xb)[0], xb).backward()
            opt.step()
        model.eval()
        if len(x_va):
            with torch.no_grad():
                xb = torch.from_numpy(x_va.astype(np.float32)).to(device)
                val = float(nmse_loss(model(xb)[0], xb).item())
        else:
            val = float("nan")
        history.append({"epoch": ep, "val": val})
        if val < best_val - 1e-8:
            best_val = val
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return {"best_val": best_val, "epochs_run": len(history) - 1, "history": history}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", nargs="*", type=int, default=[8, 32, 128, 256, 1024, 2027])
    ap.add_argument("--subset-seeds", nargs="*", type=int, default=list(SUBSET_SEEDS))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-e1-seeds", type=int, default=5)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    root = repo_root()
    cfg = load_cfg(root)
    k_dct = int(cfg["transform"]["k_dct"])
    panel = tuple(cfg["system"]["panel"])
    S = np.load(resolve_fitted_dir(root, E1) / "beam_indices.npy")
    s_fit = float(train_rms(root, E1))
    e1_ckpts = discover_e1_checkpoints(root, 128)[: args.max_e1_seeds]

    k_grid = list(args.k)
    seeds = list(args.subset_seeds)
    if args.quick:
        k_grid = [8, 32, 128]
        seeds = [100]
        e1_ckpts = e1_ckpts[:1]

    collect, hold, val_users = eligible_collect_pool(root)
    k_max = len(collect)
    k_grid = [k for k in k_grid if 0 < k <= k_max]
    X_val = load_x_e1(root, val_users)
    H_test, _, test_ep = load_H_included_test(root)
    print(
        f"W adequate-budget: E1_seeds={len(e1_ckpts)} collect={len(collect)} "
        f"val={len(X_val)} test={len(H_test)} k_grid={k_grid}",
        flush=True,
    )

    rows = []
    for k in k_grid:
        seeds_k = seeds if k < k_max else seeds[:1]
        epochs = epoch_budget(k)
        for ss in seeds_k:
            users = draw_collection(root, collect, k, ss, hold)
            x_tr = load_x_e1(root, users)
            for ci, ckpt in enumerate(e1_ckpts):
                opt_seed = 10_000 + k * 100 + ss * 10 + ci
                model, meta = load_checkpoint(ckpt, args.device)
                e1_seed = int(meta.get("seed", ci))
                ft = fine_tune_with_val(
                    model, x_tr, X_val, args.device, epochs, opt_seed, patience=20
                )
                codec = make_torch_codec(model, args.device)
                ev = evaluate(
                    H_test, S, s_fit, codec,
                    cell="W", env="e4_raymobtime", ns_prep=E1,
                    ns_weights=f"W_e1s{e1_seed}", seed=ss, k_dct=k_dct, panel=panel,
                )
                ant_ci = summarize_with_ci(ev["eps_ant"], test_ep, seed=opt_seed)
                tr_ci = summarize_with_ci(ev["eps_tr"], test_ep, seed=opt_seed)
                rec = {
                    "k": k,
                    "subset_seed": ss,
                    "e1_seed": e1_seed,
                    "checkpoint": ckpt.name,
                    "opt_seed": opt_seed,
                    "antenna_nmse": ant_ci["mean"],
                    "transform_nmse": tr_ci["mean"],
                    "antenna_episode_ci": ant_ci["episode_ci"],
                    "transform_episode_ci": tr_ci["episode_ci"],
                    "best_val": ft["best_val"],
                    "epochs_run": ft["epochs_run"],
                    "max_epochs": epochs,
                    "cost_cell_W_N100": cell_w_cost(k, N=100),
                    "cost_per_ue_FT": per_ue_ft_cost(),
                }
                rows.append(rec)
                print(
                    f"  W k={k} sub={ss} e1={e1_seed}: ant={rec['antenna_nmse']:.4f} "
                    f"tr={rec['transform_nmse']:.4f} val={ft['best_val']:.4f} "
                    f"ep={ft['epochs_run']}/{epochs}",
                    flush=True,
                )

    agg = []
    for k in k_grid:
        sel = [r for r in rows if r["k"] == k]
        ants = [r["antenna_nmse"] for r in sel]
        agg.append(
            {
                "k": k,
                "antenna_nmse_mean": float(np.mean(ants)),
                "antenna_nmse_std": float(np.std(ants)),
                "n": len(sel),
                "n_e1_seeds": len({r["e1_seed"] for r in sel}),
                "n_subset_seeds": len({r["subset_seed"] for r in sel}),
            }
        )

    report = {
        "eval_type": "baseline_W_adequate",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "e1_checkpoints": [p.name for p in e1_ckpts],
        "holdout_episodes": sorted(hold),
        "patience": 20,
        "rows": rows,
        "aggregate": agg,
    }
    dest = root / "new_implementation/results/logs/baseline_w_latest.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2) + "\n")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (root / "new_implementation/results/logs" / f"baseline_w_{stamp}.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print("\n=== W aggregate ===", flush=True)
    for a in agg:
        print(
            f"  k={a['k']:>4}: ant={a['antenna_nmse_mean']:.4f}±{a['antenna_nmse_std']:.4f} "
            f"(n={a['n']})",
            flush=True,
        )
    print(f"\nwrote {dest.relative_to(root)}")


if __name__ == "__main__":
    main()
