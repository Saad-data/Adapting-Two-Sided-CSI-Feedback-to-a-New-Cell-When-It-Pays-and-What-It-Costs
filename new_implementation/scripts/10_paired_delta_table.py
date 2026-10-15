#!/usr/bin/env python
"""Paired episode-bootstrap Δ table (E4): completion − A / W / LoRA-q → paired_delta.md."""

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

from adapt.constants import E1, E4, Q_GRID, RANK, SUBSET_SEEDS  # noqa: E402
from adapt.lora import train_lora_q  # noqa: E402
from adapt.pools import (  # noqa: E402
    draw_collection,
    eligible_collect_pool,
    load_H_included_test,
    load_cfg,
    load_x_e1,
    repo_root,
)
from adapt.stats import episode_means, paired_episode_delta_ci  # noqa: E402
from adapt.constants import K_GRID  # noqa: E402
from adapt.subspace_swap import (  # noqa: E402
    fixed_rank_swap,
    make_projector_codec,
    orthonormal_basis_from_svd,
    projector_nmse,
    quantize_matrix,
)
from csixenv.baselines.pca import train_rms  # noqa: E402
from csixenv.datasets import CSIDataset  # noqa: E402
from csixenv.eval.deployment import evaluate, make_torch_codec  # noqa: E402
from csixenv.eval.factorial import discover_e1_checkpoints  # noqa: E402
from csixenv.eval.runner import load_checkpoint  # noqa: E402
from csixenv.fitted import resolve_fitted_dir  # noqa: E402
from csixenv.models.losses import nmse_loss  # noqa: E402


def fine_tune_w(model, x_tr, x_va, device, max_epochs, seed, patience=20):
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = model.to(device)
    model.eval()
    best_state = copy.deepcopy(model.state_dict())
    best_ep = 0
    with torch.no_grad():
        xb = torch.from_numpy(x_va.astype(np.float32)).to(device)
        best_val = float(nmse_loss(model(xb)[0], xb).item()) if len(x_va) else float("inf")
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    dl = DataLoader(
        TensorDataset(torch.from_numpy(x_tr.astype(np.float32))),
        batch_size=min(64, len(x_tr)),
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    bad = 0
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
        if val < best_val - 1e-8:
            best_val, best_ep, best_state = val, ep, copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return {"best_val": best_val, "best_epoch": best_ep, "epochs_run": ep}


def choose_q_val(V0, X, X_val) -> tuple[int, np.ndarray]:
    q_max = min(len(X), RANK)
    best_q, best_val, best_V = 0, float("inf"), V0
    for q in [0] + [q for q in Q_GRID if 0 < q <= q_max]:
        out = fixed_rank_swap(V0, X, q)
        v = float(np.mean(projector_nmse(out["V"], X_val))) if len(X_val) else 0.0
        if v < best_val - 1e-12:
            best_val, best_q, best_V = v, q, out["V"]
    return int(best_q), best_V


def pooled_paired_ci(eps_a_list, eps_b_list, test_ep, n_boot=2000, seed=0):
    """Average per-episode means across subset seeds, then bootstrap episodes."""
    mats = []
    for ea, eb in zip(eps_a_list, eps_b_list):
        ea_m = episode_means(ea, test_ep)
        eb_m = episode_means(eb, test_ep)
        eps = sorted(set(ea_m) & set(eb_m))
        mats.append(np.array([ea_m[e] - eb_m[e] for e in eps]))
        ep_ids = eps
    M = np.stack(mats, axis=0)  # (n_seeds, n_episodes)
    deltas = np.mean(M, axis=0)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(deltas), size=len(deltas))
        boots.append(float(np.mean(deltas[idx])))
    boots = np.sort(boots)
    lo_i = int(np.floor(0.025 * n_boot))
    hi_i = int(np.ceil(0.975 * n_boot)) - 1
    return {
        "mean": float(np.mean(deltas)),
        "lo": float(boots[lo_i]),
        "hi": float(boots[hi_i]),
        "n_episodes": int(len(deltas)),
        "n_seeds": int(M.shape[0]),
    }


def fmt_delta(d: dict) -> str:
    return f"{d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", nargs="*", type=int, default=list(K_GRID))
    ap.add_argument("--subset-seeds", nargs="*", type=int, default=list(SUBSET_SEEDS))
    ap.add_argument("--b-c", type=int, default=8, help="uplink bits for completion collection (W/LoRA stay unquantized)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-w", action="store_true")
    ap.add_argument("--skip-lora", action="store_true")
    args = ap.parse_args()

    root = repo_root()
    cfg = load_cfg(root)
    k_dct = int(cfg["transform"]["k_dct"])
    panel = tuple(cfg["system"]["panel"])
    S = np.load(resolve_fitted_dir(root, E1) / "beam_indices.npy")
    s_fit = float(train_rms(root, E1))
    collect, hold, val_users = eligible_collect_pool(root, E4)
    X_val = load_x_e1(root, val_users)
    H_test, _, test_ep = load_H_included_test(root, E4)
    rms = train_rms(root, E1)
    x_e1, _, _ = CSIDataset(root, E1, "train", fit_id=E1).numpy()
    V0 = orthonormal_basis_from_svd((x_e1 / rms).astype(np.float64), RANK)
    e1_ckpt = discover_e1_checkpoints(root, 128)[0]

    k_grid = [k for k in args.k if k <= len(collect)]
    seeds = list(args.subset_seeds)
    if args.quick:
        k_grid = [8, 32, 128]
        seeds = [100]

    # A once
    ev_a = evaluate(
        H_test, S, s_fit, make_projector_codec(V0),
        cell="A", env=E4, ns_prep=E1, ns_weights="A", seed=-1, k_dct=k_dct, panel=panel,
    )
    eps_A = ev_a["eps_ant"]
    print(
        f"A ant={float(np.mean(eps_A)):.4f} episodes={len(np.unique(test_ep))} "
        f"b_c={args.b_c} (completion uplink; W/LoRA unquantized)",
        flush=True,
    )

    table_rows = []
    detail = []
    for k in k_grid:
        print(f"\n=== k={k} ===", flush=True)
        eps_c_list, eps_full_list, eps_w_list, eps_l_list = [], [], [], []
        q_vals, w_meta, lora_qs = [], [], []
        seed_ants_qval, seed_ants_qfull = [], []
        for ss in seeds if k < len(collect) else seeds[:1]:
            users = draw_collection(root, collect, k, ss, hold)
            X_raw = load_x_e1(root, users)
            # Completion sees quantized uplink (review-style per-row); W/LoRA on raw.
            from adapt.subspace_swap import unit_normalize
            from review.methods import quantize_rows

            Xf = unit_normalize(X_raw.reshape(len(X_raw), -1))
            if args.b_c < 32:
                Xf = unit_normalize(quantize_rows(Xf, args.b_c))
            X_up = Xf.reshape(X_raw.shape)
            qv, Vq = choose_q_val(V0, X_up, X_val)
            q_vals.append(qv)
            ev_c = evaluate(
                H_test, S, s_fit, make_projector_codec(Vq),
                cell=f"swap_q{qv}", env=E4, ns_prep=E1, ns_weights="V",
                seed=ss, k_dct=k_dct, panel=panel,
            )
            eps_c_list.append(ev_c["eps_ant"])
            seed_ants_qval.append(float(np.mean(ev_c["eps_ant"])))

            q_full = min(k, RANK)
            V_full = fixed_rank_swap(V0, X_up, q_full)["V"]
            ev_f = evaluate(
                H_test, S, s_fit, make_projector_codec(V_full),
                cell="completion_qfull", env=E4, ns_prep=E1, ns_weights="V",
                seed=ss, k_dct=k_dct, panel=panel,
            )
            eps_full_list.append(ev_f["eps_ant"])
            seed_ants_qfull.append(float(np.mean(ev_f["eps_ant"])))

            if not args.skip_w:
                max_ep = 100 if k < 32 else (150 if k < 128 else 200)
                model, _ = load_checkpoint(e1_ckpt, args.device)
                meta = fine_tune_w(model, X_raw, X_val, args.device, max_ep, 10_000 + k * 100 + ss)
                w_meta.append(meta)
                ev_w = evaluate(
                    H_test, S, s_fit, make_torch_codec(model, args.device),
                    cell="W", env=E4, ns_prep=E1, ns_weights="W",
                    seed=ss, k_dct=k_dct, panel=panel,
                )
                eps_w_list.append(ev_w["eps_ant"])
            else:
                eps_w_list.append(None)

            if not args.skip_lora:
                q_lora = min(32, qv) if qv > 0 else min(8, k)
                q_lora = max(q_lora, 1) if k >= 1 else 0
                if q_lora > 0:
                    base, _ = load_checkpoint(e1_ckpt, args.device)
                    lora_model, _ = train_lora_q(
                        base, X_raw, X_val, q_lora, device=args.device, max_epochs=120, seed=ss + q_lora
                    )
                    ev_l = evaluate(
                        H_test, S, s_fit, make_torch_codec(lora_model, args.device),
                        cell=f"LoRA_q{q_lora}", env=E4, ns_prep=E1, ns_weights="LoRA",
                        seed=ss, k_dct=k_dct, panel=panel,
                    )
                    eps_l_list.append(ev_l["eps_ant"])
                    lora_qs.append(q_lora)
                else:
                    eps_l_list.append(eps_A.copy())
                    lora_qs.append(0)
            else:
                eps_l_list.append(None)

            print(
                f"  seed={ss}: q_val={qv} qval={seed_ants_qval[-1]:.4f} "
                f"qfull={seed_ants_qfull[-1]:.4f}"
                + (f" W={float(np.mean(eps_w_list[-1])):.4f}" if eps_w_list[-1] is not None else "")
                + (f" LoRA-q{lora_qs[-1]}={float(np.mean(eps_l_list[-1])):.4f}" if eps_l_list[-1] is not None else ""),
                flush=True,
            )

        d_a = pooled_paired_ci(eps_c_list, [eps_A] * len(eps_c_list), test_ep, seed=k)
        d_a_full = pooled_paired_ci(eps_full_list, [eps_A] * len(eps_full_list), test_ep, seed=k + 10)
        d_w = (
            pooled_paired_ci(eps_c_list, eps_w_list, test_ep, seed=k + 1)
            if not args.skip_w
            else None
        )
        d_w_full = (
            pooled_paired_ci(eps_full_list, eps_w_list, test_ep, seed=k + 11)
            if not args.skip_w
            else None
        )
        d_l = (
            pooled_paired_ci(eps_c_list, eps_l_list, test_ep, seed=k + 2)
            if not args.skip_lora
            else None
        )
        d_a_1 = paired_episode_delta_ci(eps_c_list[0], eps_A, test_ep, n_boot=2000, seed=0)
        for d in (d_a, d_a_full, d_w, d_w_full, d_l, d_a_1):
            if isinstance(d, dict):
                d["weighting"] = "episode_weighted"

        row = {
            "k": k,
            "b_c": args.b_c,
            "q_val_mode": int(max(set(q_vals), key=q_vals.count)),
            "q_val_mean": float(np.mean(q_vals)),
            "comp_qval_ant_mean": float(np.mean(seed_ants_qval)),
            "comp_qfull_ant_mean": float(np.mean(seed_ants_qfull)),
            "comp_qval_ant_per_seed": seed_ants_qval,
            "comp_qfull_ant_per_seed": seed_ants_qfull,
            "delta_qval_minus_A": d_a,
            "delta_qfull_minus_A": d_a_full,
            "delta_qval_minus_W": d_w,
            "delta_qfull_minus_W": d_w_full,
            "delta_comp_minus_LoRA": d_l,
            "delta_comp_minus_A_seed0": d_a_1,
            # back-compat aliases for old table consumers
            "comp_ant_mean": float(np.mean(seed_ants_qval)),
            "delta_comp_minus_A": d_a,
            "delta_comp_minus_W": d_w,
            "lora_q_mode": int(max(set(lora_qs), key=lora_qs.count)) if lora_qs else None,
            "w_best_epoch_mean": float(np.mean([m["best_epoch"] for m in w_meta])) if w_meta else None,
            "n_seeds": len(seed_ants_qval),
            "weighting": "episode_weighted",
        }
        table_rows.append(row)
        detail.append({"k": k, "q_vals": q_vals, "w_meta": w_meta, "lora_qs": lora_qs,
                       "qval_ants": seed_ants_qval, "qfull_ants": seed_ants_qfull})
        print(
            f"  pooled qval−A={fmt_delta(d_a)}  qfull−A={fmt_delta(d_a_full)}"
            + (f"  qval−W={fmt_delta(d_w)}  qfull−W={fmt_delta(d_w_full)}" if d_w else "")
            + (f"  LoRA={fmt_delta(d_l)}" if d_l else ""),
            flush=True,
        )

    # Markdown table
    lines = [
        "# Paired episode-bootstrap Δ (E4, antenna NMSE)",
        "",
        f"**Weighting: episode-weighted** (paper Table I). **b_c = {args.b_c}** for completion uplink; "
        "W/LoRA train on unquantized channels.",
        "",
        "Δ = completion − baseline (negative ⇒ completion better). "
        "Bootstrap: 2,000 resamples over the 16 test episodes; "
        "episode means averaged across subset seeds before resampling.",
        "",
        f"Seeds: {seeds}.",
        "",
        "| k | q_val | qval ant | qfull ant | Δ qval−A | Δ qfull−A | Δ qval−W | Δ qfull−W |",
        "|--:|------:|---------:|----------:|---------:|----------:|---------:|----------:|",
    ]
    for r in table_rows:
        lines.append(
            f"| {r['k']} | {r['q_val_mode']} | {r['comp_qval_ant_mean']:.4f} | "
            f"{r['comp_qfull_ant_mean']:.4f} | "
            f"{fmt_delta(r['delta_qval_minus_A'])} | {fmt_delta(r['delta_qfull_minus_A'])} | "
            f"{fmt_delta(r['delta_qval_minus_W']) if r['delta_qval_minus_W'] else '—'} | "
            f"{fmt_delta(r['delta_qfull_minus_W']) if r['delta_qfull_minus_W'] else '—'} |"
        )
    lines.append("")
    md = "\n".join(lines) + "\n"
    md_path = root / "new_implementation/results/tables/paired_delta.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(md)

    report = {
        "eval_type": "paired_delta_table",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "b_c": args.b_c,
        "weighting": "episode_weighted",
        "n_boot": 2000,
        "subset_seeds": seeds,
        "rows": table_rows,
        "detail": detail,
    }
    log = root / "new_implementation/results/logs/paired_delta_latest.json"
    log_bc = root / f"new_implementation/results/logs/paired_delta_bc{args.b_c}_latest.json"
    text = json.dumps(report, indent=2) + "\n"
    log.write_text(text)
    log_bc.write_text(text)
    print(f"\nwrote {md_path.relative_to(root)}")
    print(f"wrote {log_bc.relative_to(root)}")
    print(md)


if __name__ == "__main__":
    main()
