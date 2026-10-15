#!/usr/bin/env python
"""Step 4 — figures from geometry + cell_swap (+ optional W) logs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "new_implementation"))

from adapt.pools import repo_root  # noqa: E402


def _load(name: str) -> dict | None:
    p = repo_root() / "new_implementation/results/logs" / name
    if not p.exists():
        return None
    return json.loads(p.read_text())


def fig_oracle_swap(geo: dict, out: Path) -> None:
    curve = geo["oracle_swap_curve"]
    qs = [r["q"] for r in curve]
    ys = [r["mean_transform_nmse"] for r in curve]
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    ax.plot(qs, ys, "o-", color="#1f4e79", label="oracle completion")
    ax.axhline(geo["A_transform_nmse"], color="#888", ls="--", label="no adapt (A)")
    ax.axhline(geo["E4_PCA_transform_nmse"], color="#c45c26", ls="--", label="target PCA")
    ax.set_xlabel("completion rank $q$")
    ax.set_ylabel("included transform NMSE")
    ax.set_title("Oracle source-anchored rank completion")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_nmse_vs_k(swap: dict, w: dict | None, out: Path) -> None:
    agg = swap["q_val_aggregate"]
    ks = [a["k"] for a in agg]
    ys = [a["antenna_nmse_mean"] for a in agg]
    es = [a["antenna_nmse_std"] for a in agg]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.errorbar(ks, ys, yerr=es, fmt="o-", color="#1f4e79", label="completion ($q_{val}$)")
    a0 = swap["no_adapt"]["antenna_nmse"]
    ax.axhline(a0, color="#888", ls="--", label="no adaptation")
    if w is not None:
        wa = w["aggregate"]
        ax.errorbar(
            [r["k"] for r in wa],
            [r["antenna_nmse_mean"] for r in wa],
            yerr=[r["antenna_nmse_std"] for r in wa],
            fmt="s-",
            color="#c45c26",
            label="W (fair FT)",
        )
    ax.axvline(128, color="#aaa", ls=":", lw=1, label="$k=r$")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("collected users $k$")
    ax.set_ylabel("included antenna NMSE")
    ax.set_title("Cell-level completion vs baselines")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_qstar_vs_spikes(spectral: dict, out: Path, multi: dict | None = None) -> None:
    """Fig. 5: when to adapt — q* vs residual spike structure (clear story plot)."""
    pts = spectral.get("fig5_qstar_vs_spikes") or []
    if not pts:
        return

    # Optional outside-energy annotations from multi_target log
    outside = {}
    if multi:
        for env, block in (multi.get("by_env") or {}).items():
            sh = block.get("shift") or {}
            if "mean_outside_energy" in sh:
                outside[env] = float(sh["mean_outside_energy"])

    meta = {
        "e2_uma": {
            "label": "E2 (UMa)",
            "verdict": "don't adapt",
            "color": "#1b7a6e",
            "xytext": (12, 22),
        },
        "e3_rma": {
            "label": "E3 (RMa)",
            "verdict": "adapt",
            "color": "#b8860b",
            "xytext": (12, -18),
        },
        "e4_raymobtime": {
            "label": "E4 (Raymobtime)",
            "verdict": "adapt",
            "color": "#1f4e79",
            "xytext": (-118, -42),
        },
    }

    fig, ax = plt.subplots(figsize=(6.4, 4.15))

    # Soft regions: flat residual → no adapt; structured → adapt
    ax.axvspan(-5, 8, color="#e8f5f2", zorder=0)
    ax.axvspan(8, 150, color="#eef3f8", zorder=0)
    ax.text(1.5, 142, "flat residual\n→ no adapt", ha="left", va="top",
            fontsize=8, color="#1b7a6e", alpha=0.9)
    ax.text(40, 142, "structured residual → adapt", ha="left", va="top",
            fontsize=8, color="#1f4e79", alpha=0.9)

    # Diagonal guide: ideal q_rule ≈ spike count (capped later by r)
    xx = np.linspace(0, 128, 50)
    ax.plot(xx, xx, color="#b0b0b0", ls="--", lw=1.0, zorder=1, label=r"ideal $q = $ #spikes")
    ax.axhline(128, color="#cccccc", ls=":", lw=0.9, zorder=1)
    ax.text(130, 128, r"$r{=}128$", va="center", fontsize=7.5, color="#777")

    # Legend proxies
    ax.scatter([], [], s=110, c="#444", marker="o", label=r"$q^\star$ (validation)")
    ax.scatter([], [], s=90, facecolors="none", edgecolors="#444", linewidths=1.6,
               marker="o", label=r"$q_{\mathrm{site}}$ (pool diagnostic)")

    by_env = {p["env"]: p for p in pts}
    for env in ("e2_uma", "e3_rma", "e4_raymobtime"):
        if env not in by_env:
            continue
        p = by_env[env]
        m = meta[env]
        c = m["color"]
        # Accept post-cleanup keys and legacy spectral_rule_latest.json keys.
        x = float(p.get("n_spikes_pool", p.get("n_spikes")))
        y_star = float(p["q_star"])
        y_rule = float(p.get("q_site_cap_grid", p.get("q_rule_grid")))

        # Stem from site-cap diagnostic to q* when they differ
        if abs(y_star - y_rule) > 0.5:
            ax.annotate(
                "",
                xy=(x, y_star),
                xytext=(x, y_rule),
                arrowprops=dict(arrowstyle="->", color=c, lw=1.3, alpha=0.75,
                                shrinkA=3, shrinkB=3),
                zorder=2,
            )

        ax.scatter(x, y_rule, s=110, facecolors="white", edgecolors=c,
                   linewidths=1.9, zorder=4)
        ax.scatter(x, y_star, s=140, color=c, edgecolors="white",
                   linewidths=0.9, zorder=5)

        oe = outside.get(env)
        oe_txt = f"\noutside energy = {oe:.2f}" if oe is not None else ""
        if abs(y_star - y_rule) > 0.5:
            q_line = rf"$q^\star$={int(y_star)}, $q_{{\mathrm{{site}}}}$={int(y_rule)}"
        else:
            q_line = rf"$q^\star$={int(y_star)}"
        callout = (
            f"{m['label']}: {m['verdict']}\n"
            f"spikes = {int(round(x))}, {q_line}"
            f"{oe_txt}"
        )
        ax.annotate(
            callout,
            (x, y_star),
            textcoords="offset points",
            xytext=m["xytext"],
            fontsize=8,
            color=c,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white",
                      edgecolor=c, alpha=0.95, linewidth=0.9),
            zorder=6,
        )

    ax.set_xlabel("residual spike count at $k{=}128$\n"
                  "(how structured the energy outside the source span is)")
    ax.set_ylabel(r"completion rank $q$")
    ax.set_title("When to adapt: structured residual, not large shift")
    ax.set_xlim(-5, 152)
    ax.set_ylim(-10, 152)
    ax.set_xticks([0, 32, 64, 96, 128])
    ax.set_yticks([0, 32, 64, 96, 128])
    ax.grid(True, alpha=0.25, zorder=0)
    ax.legend(frameon=True, fancybox=False, edgecolor="#ddd",
              fontsize=8, loc="lower right", framealpha=0.95)
    fig.tight_layout()
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    plt.close(fig)


def fig_qstar_vs_shift(multi: dict, out: Path) -> None:
    """Legacy Fig. 5: q* against outside-energy shift (kept for comparison)."""
    pts = multi.get("fig5_qstar_vs_shift") or []
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    colors = {"e2_uma": "#2a9d8f", "e3_rma": "#e9c46a", "e4_raymobtime": "#1f4e79"}
    for p in pts:
        c = colors.get(p["env"], "#333")
        ax.scatter(
            p["shift_outside_energy"],
            p["q_star"],
            s=80,
            color=c,
            zorder=3,
            label=p["env"],
        )
        ax.annotate(
            f'{p["env"]}\n(k={p["k"]})',
            (p["shift_outside_energy"], p["q_star"]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=7,
        )
    ax.set_xlabel("shift size (mean energy outside source span)")
    ax.set_ylabel(r"$q^\star$ (mode of $q_{\mathrm{val}}$)")
    ax.set_title(r"$q^\star$ vs outside energy (legacy)")
    ax.set_ylim(-5, 135)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_bc_sweep(bc: dict, out: Path) -> None:
    agg = bc.get("aggregate") or []
    if not agg:
        return
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for b_c, marker, color in [(8, "o", "#1f4e79"), (16, "s", "#c45c26")]:
        rows = sorted([a for a in agg if a["b_c"] == b_c], key=lambda r: r["k"])
        if not rows:
            continue
        ax.plot(
            [r["k"] for r in rows],
            [r["antenna_nmse_mean"] for r in rows],
            marker=marker,
            color=color,
            label=f"$b_c={b_c}$",
        )
    ax.set_xscale("log", base=2)
    ax.set_xlabel("collected users $k$")
    ax.set_ylabel("included antenna NMSE")
    ax.set_title("Uplink quantization sweep")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_cost(swap: dict, out: Path) -> None:
    """NMSE vs per-UE bits at N=100 for q_val runs (seed-averaged)."""
    from collections import defaultdict

    by_k = defaultdict(list)
    for r in swap["rows"]:
        if r["is_q_val"]:
            by_k[r["k"]].append(r)
    ks, bits, nmses = [], [], []
    for k in sorted(by_k):
        rs = by_k[k]
        ks.append(k)
        nmses.append(float(np.mean([r["test_antenna_nmse"] for r in rs])))
        bits.append(float(np.mean([r["cost"]["cell_swap"]["100"]["per_ue_bits"] for r in rs])))
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.plot(bits, nmses, "o-", color="#1f4e79")
    for k, b, n in zip(ks, bits, nmses):
        ax.annotate(f"k={k}", (b, n), textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.set_xlabel("bits per UE (N=100)")
    ax.set_ylabel("included antenna NMSE")
    ax.set_title("Cost–distortion (cell swap, $q_{val}$)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--b-c",
        type=int,
        default=None,
        help="prefer cell_swap_bc{b_c}_latest.json for Figs. 4/6",
    )
    ap.add_argument("--swap-log", type=str, default=None, help="override cell_swap log filename")
    args = ap.parse_args()

    root = repo_root()
    figdir = root / "new_implementation/results/figures"
    figdir.mkdir(parents=True, exist_ok=True)
    geo = _load("geometry_latest.json")
    if args.swap_log:
        swap_name = args.swap_log
    elif args.b_c is not None:
        swap_name = f"cell_swap_bc{args.b_c}_latest.json"
    else:
        swap_name = "cell_swap_latest.json"
    swap = _load(swap_name)
    if swap is None and args.b_c is not None:
        swap = _load("cell_swap_latest.json")
    w = _load("baseline_w_latest.json")
    multi = _load("multi_target_latest.json")
    spectral = _load("spectral_rule_latest.json")
    bc = _load("bc_sweep_latest.json")
    print(f"figures from swap log: {swap_name} (b_c={None if swap is None else swap.get('b_c')})")
    if geo:
        fig_oracle_swap(geo, figdir / "fig3_oracle_swap.pdf")
        print("wrote fig3_oracle_swap.pdf")
    if swap:
        fig_nmse_vs_k(swap, w, figdir / "fig4_nmse_vs_k.pdf")
        fig_cost(swap, figdir / "fig6_cost_distortion.pdf")
        print("wrote fig4_nmse_vs_k.pdf, fig6_cost_distortion.pdf")
    if spectral:
        fig_qstar_vs_spikes(spectral, figdir / "fig5_qstar_vs_spikes.pdf", multi=multi)
        print("wrote fig5_qstar_vs_spikes.pdf")
    if multi:
        fig_qstar_vs_shift(multi, figdir / "fig5_qstar_vs_shift.pdf")
        print("wrote fig5_qstar_vs_shift.pdf (legacy outside-energy axis)")
    if bc:
        fig_bc_sweep(bc, figdir / "fig_bc_sweep.pdf")
        print("wrote fig_bc_sweep.pdf")
    if geo is None and swap is None and multi is None and spectral is None:
        raise SystemExit("no logs yet — run pipeline scripts first")


if __name__ == "__main__":
    main()
