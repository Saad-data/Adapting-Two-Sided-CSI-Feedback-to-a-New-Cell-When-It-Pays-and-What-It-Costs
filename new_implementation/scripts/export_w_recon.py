#!/usr/bin/env python
"""Export per-model W reconstructions for review.run_rate --recon (like-for-like).

Saves one array per (k, subset_seed, E1 init): W_k{k}_s{seed}_e{e1_seed}
plus test_ids matching review.context.load_e4. No ensemble averaging.

Before unit-normalizing each model's output, antenna NMSE is computed with
deployment.evaluate and checked against baseline_w_latest.json (tol 1e-4).
Mismatch → abort.

Usage (repo root):
  PYTHONPATH=src:new_implementation python new_implementation/scripts/export_w_recon.py
  PYTHONPATH=src:new_implementation python -m review.run_rate --Ku 1 \\
      --recon new_implementation/results/logs/w_recon_per_model.npz
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "new_implementation"))

from adapt.constants import E1, SUBSET_SEEDS  # noqa: E402
from adapt.pools import (  # noqa: E402
    draw_collection,
    eligible_collect_pool,
    load_cfg,
    load_x_e1,
    repo_root,
)
from adapt.subspace_swap import unit_normalize  # noqa: E402
from csixenv.baselines.pca import train_rms  # noqa: E402
from csixenv.eval.deployment import evaluate, make_torch_codec  # noqa: E402
from csixenv.eval.factorial import discover_e1_checkpoints  # noqa: E402
from csixenv.eval.runner import load_checkpoint  # noqa: E402
from csixenv.fitted import resolve_fitted_dir  # noqa: E402
from csixenv.transforms import forward  # noqa: E402
from review import context as C  # noqa: E402

# Table I W column (aggregate over E1 × subset); used as a final sanity check.
TABLE_I_W = {
    8: 0.559,
    32: 0.539,
    128: 0.438,
    256: 0.291,
    1024: 0.187,
    2027: 0.171,
}
NMSE_TOL = 1e-4


def _import_ft():
    path = ROOT / "new_implementation/scripts/03_run_baseline_w.py"
    spec = importlib.util.spec_from_file_location("baseline_w_mod", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.fine_tune_with_val, mod.epoch_budget


def _logged_lookup(rows: list[dict]) -> dict[tuple[int, int, int], float]:
    out = {}
    for r in rows:
        out[(int(r["k"]), int(r["subset_seed"]), int(r["e1_seed"]))] = float(r["antenna_nmse"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", nargs="*", type=int, default=[8, 32, 128, 256, 1024, 2027])
    ap.add_argument("--subset-seeds", nargs="*", type=int, default=list(SUBSET_SEEDS))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-e1-seeds", type=int, default=5)
    ap.add_argument(
        "--w-log",
        default=str(ROOT / "new_implementation/results/logs/baseline_w_latest.json"),
        help="logged W NMSE for per-model check (Table I path)",
    )
    ap.add_argument(
        "--out",
        default=str(ROOT / "new_implementation/results/logs/w_recon_per_model.npz"),
    )
    ap.add_argument("--nmse-tol", type=float, default=NMSE_TOL)
    args = ap.parse_args()

    fine_tune_with_val, epoch_budget = _import_ft()
    root = repo_root()
    cfg = load_cfg(root)
    k_dct = int(cfg["transform"]["k_dct"])
    panel = tuple(cfg["system"]["panel"])
    S = np.load(resolve_fitted_dir(root, E1) / "beam_indices.npy")
    s_fit = float(train_rms(root, E1))
    e1_ckpts = discover_e1_checkpoints(root, 128)[: args.max_e1_seeds]

    w_log = json.loads(Path(args.w_log).read_text())
    logged = _logged_lookup(w_log["rows"])
    print(f"W log={args.w_log} n_rows={len(logged)}", flush=True)

    ctx = C.load("e4")
    test_ids = np.asarray([int(u) for u in ctx.meta["test_ids"]], dtype=np.int64)
    H_test = np.asarray(
        np.load(root / "data/raw/e4_raymobtime/H.npy", mmap_mode="r")[test_ids]
    )
    x_phys, _ = forward(H_test, S, k_dct)
    x_phys = np.asarray(x_phys, np.float64)
    x_sfit = (x_phys / s_fit).astype(np.float32)

    collect, hold, val_users = eligible_collect_pool(root)
    k_max = len(collect)
    k_grid = [k for k in args.k if 0 < k <= k_max]
    # Unquantized collected channels — same as Table I / 03_run_baseline_w.
    X_val = load_x_e1(root, val_users)

    print(
        f"export W per-model: E1={len(e1_ckpts)} test={len(H_test)} "
        f"k={k_grid} device={args.device} out={args.out}",
        flush=True,
    )

    arrays: dict[str, np.ndarray] = {}
    checks: list[dict] = []
    by_k_ants: dict[int, list[float]] = {k: [] for k in k_grid}

    for k in k_grid:
        seeds_k = list(args.subset_seeds) if k < k_max else list(args.subset_seeds)[:1]
        epochs = epoch_budget(k)
        for ss in seeds_k:
            users = draw_collection(root, collect, k, ss, hold)
            x_tr = load_x_e1(root, users)  # unquantized
            for ci, ckpt in enumerate(e1_ckpts):
                opt_seed = 10_000 + k * 100 + ss * 10 + ci
                model, meta = load_checkpoint(ckpt, args.device)
                e1_seed = int(meta.get("seed", ci))
                fine_tune_with_val(
                    model, x_tr, X_val, args.device, epochs, opt_seed, patience=20
                )
                # best_state already loaded inside fine_tune_with_val; enforce eval.
                model.eval()
                codec = make_torch_codec(model, args.device)

                # Antenna NMSE via the same path as Table I / baseline_w.
                ev = evaluate(
                    H_test, S, s_fit, codec,
                    cell="W", env="e4_raymobtime", ns_prep=E1,
                    ns_weights=f"W_e1s{e1_seed}", seed=ss,
                    k_dct=k_dct, panel=panel,
                )
                ant = float(np.mean(ev["eps_ant"]))
                key_log = (k, ss, e1_seed)
                if key_log not in logged:
                    raise SystemExit(
                        f"no logged W row for k={k} sub={ss} e1={e1_seed}; "
                        f"refreeze baseline_w or check seeds"
                    )
                want = logged[key_log]
                gap = abs(ant - want)
                checks.append(dict(
                    k=k, subset_seed=ss, e1_seed=e1_seed,
                    ant_export=ant, ant_logged=want, abs_gap=gap,
                ))
                print(
                    f"  W k={k} sub={ss} e1={e1_seed}: "
                    f"ant={ant:.6f} logged={want:.6f} |Δ|={gap:.2e}",
                    flush=True,
                )
                if gap > args.nmse_tol:
                    raise SystemExit(
                        f"NMSE mismatch > {args.nmse_tol}: k={k} sub={ss} e1={e1_seed} "
                        f"export={ant:.6f} logged={want:.6f} |Δ|={gap:.2e}. "
                        f"Stop — send these numbers."
                    )

                # Unit-normalized beam–DCT rows for run_rate synthesis path.
                xhat = codec(x_sfit).reshape(len(H_test), -1).astype(np.float64)
                Xu = unit_normalize(xhat).astype(np.float32)
                key = f"W_k{k}_s{ss}_e{e1_seed}"
                arrays[key] = Xu
                by_k_ants[k].append(ant)

        mean_k = float(np.mean(by_k_ants[k]))
        want_k = TABLE_I_W.get(k)
        print(
            f"  k={k}: mean ant over models={mean_k:.4f}"
            + (f" (Table I W≈{want_k})" if want_k is not None else ""),
            flush=True,
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        # Never merge into an old ensemble file.
        raise SystemExit(f"{out} already exists; remove or choose a new --out name")
    np.savez(out, test_ids=test_ids, **arrays)

    log_path = out.with_suffix(".nmse_check.json")
    log_path.write_text(json.dumps(dict(
        w_log=args.w_log,
        nmse_tol=args.nmse_tol,
        n_arrays=len(arrays),
        checks=checks,
        mean_by_k={str(k): float(np.mean(v)) for k, v in by_k_ants.items() if v},
        table_I_W=TABLE_I_W,
    ), indent=2) + "\n")

    worst = max(checks, key=lambda r: r["abs_gap"])
    print(
        f"wrote {out} ({len(arrays)} arrays + test_ids); "
        f"worst |Δ|={worst['abs_gap']:.2e} at k={worst['k']} "
        f"sub={worst['subset_seed']} e1={worst['e1_seed']}",
        flush=True,
    )
    print(f"wrote {log_path}", flush=True)


if __name__ == "__main__":
    main()
