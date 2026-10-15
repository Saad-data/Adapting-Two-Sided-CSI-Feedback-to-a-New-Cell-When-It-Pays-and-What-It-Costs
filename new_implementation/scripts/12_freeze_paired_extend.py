#!/usr/bin/env python
"""Freeze fixes for paired Δ: matched LoRA-q at k≥128; add k=512,1024,2027."""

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
from adapt.stats import episode_means  # noqa: E402
from adapt.subspace_swap import (  # noqa: E402
    fixed_rank_swap,
    make_projector_codec,
    orthonormal_basis_from_svd,
    projector_nmse,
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
        batch_size=min(64, max(1, len(x_tr))),
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    bad = 0
    ep = 0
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
    mats = []
    for ea, eb in zip(eps_a_list, eps_b_list):
        ea_m = episode_means(ea, test_ep)
        eb_m = episode_means(eb, test_ep)
        eps = sorted(set(ea_m) & set(eb_m))
        mats.append(np.array([ea_m[e] - eb_m[e] for e in eps]))
    M = np.stack(mats, axis=0)
    deltas = np.mean(M, axis=0)
    rng = np.random.default_rng(seed)
    boots = sorted(float(np.mean(deltas[rng.integers(0, len(deltas), size=len(deltas))])) for _ in range(n_boot))
    return {
        "mean": float(np.mean(deltas)),
        "lo": float(boots[int(np.floor(0.025 * n_boot))]),
        "hi": float(boots[int(np.ceil(0.975 * n_boot)) - 1]),
        "n_episodes": int(len(deltas)),
        "n_seeds": int(M.shape[0]),
    }


def fmt_delta(d: dict | None) -> str:
    if d is None:
        return "—"
    return f"{d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]"


def epoch_budget(k: int) -> int:
    if k < 32:
        return 100
    if k < 128:
        return 150
    if k < 512:
        return 200
    return 250


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument(
        "--k-new",
        nargs="*",
        type=int,
        default=[128, 256, 512, 1024, 2027],
        help="k values to (re)compute with matched LoRA",
    )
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
    e1_ckpts = discover_e1_checkpoints(root, 128)

    prev_path = root / "new_implementation/results/logs/paired_delta_latest.json"
    prev = json.loads(prev_path.read_text()) if prev_path.exists() else {"rows": []}
    keep_ks = {8, 16, 32, 64}
    kept = [r for r in prev.get("rows", []) if r["k"] in keep_ks]
    # annotate kept LoRA as unmatched for k=64
    for r in kept:
        if r["k"] == 64 and r.get("lora_q_mode", 32) < r.get("q_val_mode", 64):
            r["lora_note"] = "LoRA-q capped at 32 in prior run (unmatched vs q_val=64)"

    ev_a = evaluate(
        H_test, S, s_fit, make_projector_codec(V0),
        cell="A", env=E4, ns_prep=E1, ns_weights="A", seed=-1, k_dct=k_dct, panel=panel,
    )
    eps_A = ev_a["eps_ant"]
    print(f"A ant={float(np.mean(eps_A)):.4f}", flush=True)

    subset_seeds = [100] if args.quick else list(SUBSET_SEEDS)
    k_new = list(args.k_new)
    if args.quick:
        k_new = [128, 2027]

    new_rows = []
    lora_sweep = []  # explicit q∈{64,128} at k∈{128,256}
    detail = []

    for k in k_new:
        print(f"\n=== k={k} ===", flush=True)
        if k > len(collect):
            print(f"  skip k={k} > collect {len(collect)}", flush=True)
            continue

        # k=2027: single subset (=full collect), vary optimizer / E1 seeds
        if k >= len(collect):
            draw_specs = [(len(collect), 0, "full_collect")]  # one subset
            opt_specs = [
                (ci, 20_000 + k * 10 + ci, e1_ckpts[ci % len(e1_ckpts)])
                for ci in range(min(5, len(e1_ckpts)))
            ]
            spread = "optimizer_seed"
            seeds_label = [s[1] for s in opt_specs]
        else:
            draw_specs = [(k, ss, "subset") for ss in subset_seeds]
            opt_specs = [(0, None, e1_ckpts[0])]  # one E1 ckpt; opt seed from subset
            spread = "subset_seed"
            seeds_label = subset_seeds

        eps_c_list, eps_w_list, eps_l_list = [], [], []
        q_vals, w_meta, lora_qs = [], [], []
        lora_by_q = {64: [], 128: []}

        for k_draw, ss, _ in draw_specs:
            users = (
                list(collect)
                if k_draw >= len(collect)
                else draw_collection(root, collect, k_draw, ss, hold)
            )
            X = load_x_e1(root, users)
            qv, Vq = choose_q_val(V0, X, X_val)
            # at full pool q_val should be 128
            q_vals.append(qv)
            ev_c = evaluate(
                H_test, S, s_fit, make_projector_codec(Vq),
                cell=f"swap_q{qv}", env=E4, ns_prep=E1, ns_weights="V",
                seed=ss, k_dct=k_dct, panel=panel,
            )

            for ci, opt_seed, ckpt in opt_specs:
                seed_i = ss if opt_seed is None else opt_seed
                eps_c_list.append(ev_c["eps_ant"])

                # W
                max_ep = epoch_budget(k)
                model, _ = load_checkpoint(ckpt, args.device)
                meta = fine_tune_w(
                    model, X, X_val, args.device, max_ep,
                    seed_i if opt_seed is not None else 10_000 + k * 100 + ss,
                )
                w_meta.append(meta)
                ev_w = evaluate(
                    H_test, S, s_fit, make_torch_codec(model, args.device),
                    cell="W", env=E4, ns_prep=E1, ns_weights="W",
                    seed=seed_i, k_dct=k_dct, panel=panel,
                )
                eps_w_list.append(ev_w["eps_ant"])

                # LoRA ranks to train this draw
                q_matched = int(min(max(qv, 0), RANK)) or min(8, k)
                q_train = {q_matched}
                if k in (128, 256) and spread == "subset_seed":
                    q_train.update({64, 128})

                ev_by_q = {}
                for q_sw in sorted(q_train):
                    base2, _ = load_checkpoint(ckpt, args.device)
                    lm2, _ = train_lora_q(
                        base2, X, X_val, q_sw, device=args.device, max_epochs=120,
                        seed=seed_i + 1000 + q_sw,
                    )
                    ev2 = evaluate(
                        H_test, S, s_fit, make_torch_codec(lm2, args.device),
                        cell=f"LoRA_q{q_sw}", env=E4, ns_prep=E1, ns_weights="LoRA",
                        seed=seed_i, k_dct=k_dct, panel=panel,
                    )
                    ev_by_q[q_sw] = ev2["eps_ant"]
                    if q_sw in (64, 128) and k in (128, 256):
                        lora_by_q[q_sw].append(ev2["eps_ant"])
                        lora_sweep.append(
                            {
                                "k": k,
                                "subset_seed": ss,
                                "q": q_sw,
                                "antenna_nmse": float(np.mean(ev2["eps_ant"])),
                            }
                        )

                eps_l_list.append(ev_by_q[q_matched])
                lora_qs.append(q_matched)
                print(
                    f"  draw={ss} opt={seed_i}: q_val={qv} comp={float(np.mean(ev_c['eps_ant'])):.4f} "
                    f"W={float(np.mean(ev_w['eps_ant'])):.4f} "
                    + " ".join(
                        f"LoRA-q{q}={float(np.mean(ev_by_q[q])):.4f}" for q in sorted(ev_by_q)
                    ),
                    flush=True,
                )
        d_a = pooled_paired_ci(eps_c_list, [eps_A] * len(eps_c_list), test_ep, seed=k)
        d_w = pooled_paired_ci(eps_c_list, eps_w_list, test_ep, seed=k + 1)
        d_l = pooled_paired_ci(eps_c_list, eps_l_list, test_ep, seed=k + 2)

        # paired vs LoRA-64/128 when available
        d_l64 = (
            pooled_paired_ci(eps_c_list[: len(lora_by_q[64])], lora_by_q[64], test_ep, seed=k + 3)
            if lora_by_q[64]
            else None
        )
        d_l128 = (
            pooled_paired_ci(eps_c_list[: len(lora_by_q[128])], lora_by_q[128], test_ep, seed=k + 4)
            if lora_by_q[128]
            else None
        )

        row = {
            "k": k,
            "q_val_mode": int(max(set(q_vals), key=q_vals.count)),
            "q_val_mean": float(np.mean(q_vals)),
            "comp_ant_mean": float(np.mean([np.mean(e) for e in eps_c_list])),
            "w_ant_mean": float(np.mean([np.mean(e) for e in eps_w_list])),
            "lora_ant_mean": float(np.mean([np.mean(e) for e in eps_l_list])),
            "delta_comp_minus_A": d_a,
            "delta_comp_minus_W": d_w,
            "delta_comp_minus_LoRA": d_l,
            "delta_comp_minus_LoRA64": d_l64,
            "delta_comp_minus_LoRA128": d_l128,
            "lora_q_mode": int(max(set(lora_qs), key=lora_qs.count)),
            "lora_matched": True,
            "w_best_epoch_mean": float(np.mean([m["best_epoch"] for m in w_meta])),
            "n_seeds": len(eps_c_list),
            "spread": spread,
            "seeds": seeds_label,
        }
        if d_l64 and k in (128, 256):
            row["lora64_ant_mean"] = float(np.mean([np.mean(e) for e in lora_by_q[64]]))
        if d_l128 and k in (128, 256):
            row["lora128_ant_mean"] = float(np.mean([np.mean(e) for e in lora_by_q[128]]))

        new_rows.append(row)
        detail.append({"k": k, "q_vals": q_vals, "w_meta": w_meta, "lora_qs": lora_qs, "spread": spread})
        print(
            f"  pooled Δ A={fmt_delta(d_a)}  W={fmt_delta(d_w)}  LoRA-q{row['lora_q_mode']}={fmt_delta(d_l)}"
            + (f"  LoRA64={fmt_delta(d_l64)}" if d_l64 else "")
            + (f"  LoRA128={fmt_delta(d_l128)}" if d_l128 else ""),
            flush=True,
        )

    # Merge: kept small-k + new
    by_k = {r["k"]: r for r in kept}
    for r in new_rows:
        by_k[r["k"]] = r
    table_rows = [by_k[k] for k in sorted(by_k)]

    lines = [
        "# Paired episode-bootstrap Δ (E4, antenna NMSE) — freeze",
        "",
        "Δ = completion − baseline (negative ⇒ completion better). "
        "Bootstrap: 2,000 resamples over the 16 test episodes; "
        "episode means averaged across seeds before resampling.",
        "",
        "LoRA-q is **rank-matched** to `q_val` for k ≥ 128 (and for new high-k rows). "
        "Rows k ∈ {8,16,32,64} retain the prior table; at k=64 LoRA was capped at 32 "
        "(see note). At k=2027 there is a single collection (full collect pool); "
        "spread is over optimizer / E1 seeds only.",
        "",
        "| k | q_val | completion | Δ vs A | Δ vs W | Δ vs LoRA-q (matched) | spread |",
        "|--:|------:|-----------:|-------:|-------:|----------------------:|:-------|",
    ]
    for r in table_rows:
        spread = r.get("spread", "subset_seed")
        note = ""
        if r.get("lora_note"):
            note = "†"
        lines.append(
            f"| {r['k']}{note} | {r['q_val_mode']} | {r['comp_ant_mean']:.4f} | "
            f"{fmt_delta(r['delta_comp_minus_A'])} | "
            f"{fmt_delta(r.get('delta_comp_minus_W'))} | "
            f"{fmt_delta(r.get('delta_comp_minus_LoRA'))} | {spread} |"
        )
    lines += [
        "",
        "† k=64 LoRA column from prior unmatched cap (q=32).",
        "",
        "## Matched LoRA sweep at k ∈ {128, 256}",
        "",
        "| k | LoRA-q64 ant | LoRA-q128 ant | completion | Δ vs LoRA-64 | Δ vs LoRA-128 |",
        "|--:|-------------:|--------------:|-----------:|-------------:|--------------:|",
    ]
    for r in new_rows:
        if r["k"] not in (128, 256):
            continue
        lines.append(
            f"| {r['k']} | {r.get('lora64_ant_mean', float('nan')):.4f} | "
            f"{r.get('lora128_ant_mean', float('nan')):.4f} | {r['comp_ant_mean']:.4f} | "
            f"{fmt_delta(r.get('delta_comp_minus_LoRA64'))} | "
            f"{fmt_delta(r.get('delta_comp_minus_LoRA128'))} |"
        )
    lines.append("")
    md_path = root / "new_implementation/results/tables/paired_delta.md"
    md_path.write_text("\n".join(lines) + "\n")

    report = {
        "eval_type": "paired_delta_freeze",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "n_boot": 2000,
        "kept_ks": sorted(keep_ks),
        "new_ks": k_new,
        "rows": table_rows,
        "lora_sweep": lora_sweep,
        "detail": detail,
    }
    log = root / "new_implementation/results/logs/paired_delta_latest.json"
    log.write_text(json.dumps(report, indent=2) + "\n")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (root / "new_implementation/results/logs" / f"paired_delta_freeze_{stamp}.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(f"\nwrote {md_path.relative_to(root)}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
