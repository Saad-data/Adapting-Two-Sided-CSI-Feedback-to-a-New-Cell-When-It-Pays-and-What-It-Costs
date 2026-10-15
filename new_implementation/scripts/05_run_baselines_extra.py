#!/usr/bin/env python
"""Target-only PCA + LoRA-q baselines with episode-bootstrap CIs (E4)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "new_implementation"))

from adapt.constants import E1, E4, RANK, SUBSET_SEEDS  # noqa: E402
from adapt.cost_ledger import cell_swap_cost  # noqa: E402
from adapt.lora import train_lora_q  # noqa: E402
from adapt.pools import (  # noqa: E402
    draw_collection,
    eligible_collect_pool,
    included_ids,
    load_H_included_test,
    load_cfg,
    load_x_e1,
    repo_root,
)
from adapt.stats import paired_episode_delta_ci, summarize_with_ci  # noqa: E402
from adapt.subspace_swap import (  # noqa: E402
    fixed_rank_swap,
    make_projector_codec,
    orthonormal_basis_from_svd,
)
from csixenv.baselines.pca import train_rms  # noqa: E402
from csixenv.datasets import CSIDataset  # noqa: E402
from csixenv.eval.deployment import evaluate, make_torch_codec  # noqa: E402
from csixenv.eval.factorial import discover_e1_checkpoints  # noqa: E402
from csixenv.eval.runner import load_checkpoint  # noqa: E402
from csixenv.fitted import resolve_fitted_dir  # noqa: E402


def eval_codec(root, H, S, s_fit, codec, cell, k_dct, panel, test_ep):
    ev = evaluate(
        H, S, s_fit, codec,
        cell=cell, env=E4, ns_prep=E1, ns_weights=cell, seed=-1,
        k_dct=k_dct, panel=panel,
    )
    return {
        "antenna": summarize_with_ci(ev["eps_ant"], test_ep),
        "transform": summarize_with_ci(ev["eps_tr"], test_ep),
        "eps_ant": ev["eps_ant"],
        "eps_tr": ev["eps_tr"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", nargs="*", type=int, default=[8, 32, 128, 256])
    ap.add_argument("--q-lora", nargs="*", type=int, default=[4, 8, 16, 32])
    ap.add_argument("--subset-seeds", nargs="*", type=int, default=list(SUBSET_SEEDS))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    root = repo_root()
    cfg = load_cfg(root)
    k_dct = int(cfg["transform"]["k_dct"])
    panel = tuple(cfg["system"]["panel"])
    S = np.load(resolve_fitted_dir(root, E1) / "beam_indices.npy")
    s_fit = float(train_rms(root, E1))
    base_ckpt = discover_e1_checkpoints(root, 128)[0]

    k_grid = list(args.k)
    q_lora = list(args.q_lora)
    seeds = list(args.subset_seeds)
    if args.quick:
        k_grid = [32, 128]
        q_lora = [8, 16]
        seeds = [100]

    collect, hold, val_users = eligible_collect_pool(root)
    X_val = load_x_e1(root, val_users)
    H_test, _, test_ep = load_H_included_test(root)
    train_incl = included_ids(root, "train")

    # Source V and no-adapt
    rms = train_rms(root, E1)
    x_e1, _, _ = CSIDataset(root, E1, "train", fit_id=E1).numpy()
    V0 = orthonormal_basis_from_svd((x_e1 / rms).astype(np.float64), RANK)
    a_stats = eval_codec(
        root, H_test, S, s_fit, make_projector_codec(V0), "A", k_dct, panel, test_ep
    )

    # Target-only PCA on all included train (reference floor)
    X_tgt = load_x_e1(root, train_incl)
    V_tgt = orthonormal_basis_from_svd(X_tgt.astype(np.float64), RANK)
    tgt_stats = eval_codec(
        root, H_test, S, s_fit, make_projector_codec(V_tgt), "target_PCA", k_dct, panel, test_ep
    )
    print(
        f"A ant={a_stats['antenna']['mean']:.4f}  "
        f"target_PCA ant={tgt_stats['antenna']['mean']:.4f}",
        flush=True,
    )

    lora_rows = []
    swap_rows = []
    for k in k_grid:
        if k > len(collect):
            continue
        seeds_k = seeds if k < len(collect) else seeds[:1]
        for ss in seeds_k:
            users = draw_collection(root, collect, k, ss, hold)
            x_tr = load_x_e1(root, users)

            # Completion at q=min(k,r) and q_val-style best on val among {0,8,...,min}
            q_grid = sorted(set([0] + [q for q in (4, 8, 16, 32, 64, 128) if q <= min(k, RANK)]))
            best_q, best_val = 0, float("inf")
            best_V = V0
            for q in q_grid:
                out = fixed_rank_swap(V0, x_tr, q)
                from adapt.subspace_swap import projector_nmse

                vnmse = float(np.mean(projector_nmse(out["V"], X_val))) if len(X_val) else 0
                if vnmse < best_val:
                    best_val, best_q, best_V = vnmse, q, out["V"]
            sw = eval_codec(
                root, H_test, S, s_fit, make_projector_codec(best_V),
                f"swap_q{best_q}", k_dct, panel, test_ep,
            )
            delta = paired_episode_delta_ci(sw["eps_ant"], a_stats["eps_ant"], test_ep, seed=ss)
            swap_rows.append(
                {
                    "k": k,
                    "subset_seed": ss,
                    "q_val": best_q,
                    "antenna": sw["antenna"],
                    "transform": sw["transform"],
                    "delta_ant_vs_A": delta,
                    "cost": cell_swap_cost(k, best_q, N=100),
                }
            )
            print(
                f"  swap k={k} seed={ss}: q_val={best_q} "
                f"ant={sw['antenna']['mean']:.4f} "
                f"CI=[{sw['antenna']['episode_ci']['lo']:.4f},"
                f"{sw['antenna']['episode_ci']['hi']:.4f}]",
                flush=True,
            )

            # LoRA-q for each q
            for q in q_lora:
                if q > k:
                    continue
                base, _ = load_checkpoint(base_ckpt, args.device)
                lora_model, meta = train_lora_q(
                    base, x_tr, X_val, q, device=args.device, max_epochs=120, seed=ss + q
                )
                codec = make_torch_codec(lora_model, args.device)
                st = eval_codec(
                    root, H_test, S, s_fit, codec, f"LoRA_q{q}", k_dct, panel, test_ep
                )
                lora_rows.append(
                    {
                        "k": k,
                        "subset_seed": ss,
                        "q": q,
                        "antenna": st["antenna"],
                        "transform": st["transform"],
                        "train_meta": {kk: meta[kk] for kk in ("best_val", "epochs_run", "n_trainable")},
                        "downlink_bits": q * (4096 + 128) * 16,
                    }
                )
                print(
                    f"  LoRA k={k} q={q} seed={ss}: ant={st['antenna']['mean']:.4f}",
                    flush=True,
                )

    report = {
        "eval_type": "baselines_extra",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "A": {"antenna": a_stats["antenna"], "transform": a_stats["transform"]},
        "target_PCA": {"antenna": tgt_stats["antenna"], "transform": tgt_stats["transform"]},
        "swap_rows": swap_rows,
        "lora_rows": lora_rows,
        "holdout_episodes": sorted(hold),
    }
    dest = root / "new_implementation/results/logs/baselines_extra_latest.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nwrote {dest.relative_to(root)}")


if __name__ == "__main__":
    main()
