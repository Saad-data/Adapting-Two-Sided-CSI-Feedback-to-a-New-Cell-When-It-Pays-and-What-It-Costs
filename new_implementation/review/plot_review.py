"""Figures and tables from the review_* logs (paper path).

  fig_review_noise.pdf  antenna NMSE vs k under noisy collection
  fig_review_quant.pdf  antenna NMSE vs broadcast bits per weight
  review_tables.md      main table; **user-weighted** paired deltas (paper Table I is episode-weighted)

Archived: fig_review_rule / fig_review_bits (shrinkage + trace rule) under archive/figures/.
Missing logs are skipped. Usage: python -m review.plot_review
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from review import context as C
from review import methods as M

LOGS = C.ROOT / "new_implementation/results/logs"
FIGS = C.ROOT / "new_implementation/results/figures"
TABS = C.ROOT / "new_implementation/results/tables"
TAG = os.environ.get("REVIEW_PLOT_TAG", "")  # e.g. _synthetic

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6,
                     "lines.linewidth": 1.1, "lines.markersize": 3.5,
                     "figure.dpi": 150, "savefig.bbox": "tight"})

STYLE = {  # label, colour, marker, which cost (with/without held-out users)
    "completion_qval": ("Completion, $q$ by held-out", "#7a1f2b", "o", "with_val"),
    "completion_qfull": (r"Completion, $q=\min(k,r)$", "#2d6a4f", "s", "no_val"),
    "target_pca": ("Target PCA, rank $\\min(k,r)$", "#2c3e50", "^", "no_val"),
    "ablation_random_drop": ("Ablation: random drop", "#7f8c8d", "D", "no_val"),
    "W": ("Fine-tuning (W)", "#1f4e79", "x", "with_val"),
}


def _load(name):
    p = LOGS / name
    return json.loads(p.read_text()) if p.exists() else None


def _w_curve(main, b_c, n_val):
    """Fine-tuning NMSE from baseline_w_latest.json, costed on the same law."""
    w = _load("baseline_w_latest.json")
    if not w:
        return None
    pts = []
    for a in w["aggregate"]:
        k = a["k"]
        c = M.cost("W", k=k, D=4096, r=128, b_c=b_c, b_w=16, n_val=n_val)
        c0 = M.cost("W", k=k, D=4096, r=128, b_c=b_c, b_w=16)
        pts.append((k, a["antenna_nmse_mean"], c["total_bits"], c0["total_bits"]))
    return pts


def fig_bits(main):
    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    b_c = main["b_c"] or 32
    for m, (lab, col, mk, which) in STYLE.items():
        if m == "W":
            pts = _w_curve(main, b_c, main["n_val"])
            if pts:
                ax.plot([p[2] for p in pts], [p[1] for p in pts], color=col, marker=mk,
                        label=lab)
            continue
        xs, ys = [], []
        for e in main["summary"]:
            if m in e:
                xs.append(e[m][f"total_bits_{which}"])
                ys.append(e[m]["ant_mean"])
        if xs:
            ax.plot(xs, ys, color=col, marker=mk, label=lab)
    ax.axhline(main["A"]["ant"], color="0.5", ls=":", lw=0.8, label="No adaptation")
    ax.set_xscale("log")
    ax.set_xlabel("Total cell signaling (bits)")
    ax.set_ylabel("Antenna-domain NMSE")
    ax.legend(fontsize=6, frameon=False)
    ax.grid(alpha=0.25, lw=0.4)
    fig.savefig(FIGS / "fig_review_bits.pdf")
    plt.close(fig)


def fig_rule(rule):
    envs = list(rule["envs"])
    fig, axes = plt.subplots(1, len(envs), figsize=(2.3 * len(envs), 2.2), squeeze=False)
    grid = [0, 2, 4, 8, 16, 32, 64, 128]
    pos = {q: i for i, q in enumerate(grid)}
    rng = np.random.default_rng(0)
    for ax, env in zip(axes[0], envs):
        rows = rule["envs"][env]["rows"]
        key = next(k for k in rows[0] if k.startswith("deff="))
        ref = "q_val" if "q_val" in rows[0] else "q_test_oracle"
        x = np.array([pos[r[ref]] for r in rows]) + rng.uniform(-.15, .15, len(rows))
        y = np.array([pos[r[key]["q_rule"]] for r in rows]) + rng.uniform(-.15, .15, len(rows))
        ax.plot([0, 7], [0, 7], color="0.6", lw=0.6)
        ax.fill_between([0, 7], [-1, 6], [1, 8], color="0.9", lw=0)
        ax.scatter(x, y, s=6, color="#7a1f2b")
        ax.set_xticks(range(8), grid, fontsize=6)
        ax.set_yticks(range(8), grid, fontsize=6)
        ax.set_xlabel("$q$ by held-out" if ref == "q_val" else "$q$ best on test")
        ax.set_title(env, fontsize=7)
    axes[0][0].set_ylabel("$q_{\\mathrm{rule}}$")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_review_rule.pdf")
    plt.close(fig)


def fig_noise(noise):
    snrs = sorted({r["snr_db"] for r in noise["rows"]}, key=lambda s: 1e9 if s is None else s)
    fig, ax = plt.subplots(figsize=(3.45, 2.4))
    cols = ["#d9a5a5", "#b85c5c", "#7a1f2b", "0.2"]
    for s, col in zip(snrs, cols):
        rows = [r for r in noise["rows"] if r["snr_db"] == s]
        ks = sorted({r["k"] for r in rows})
        for meth, ls in (("completion_qrule", "-"), ("completion_qval", "--")):
            y = [np.mean([r[meth]["ant"] for r in rows if r["k"] == k and meth in r]) for k in ks]
            if not any(np.isnan(y)):
                ax.plot(ks, y, ls=ls, marker="o", color=col,
                        label=f"{'clean' if s is None else f'{s:g} dB'}, "
                              f"{'rule' if meth.endswith('rule') else 'held-out'}")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Collected users $k$")
    ax.set_ylabel("Antenna-domain NMSE")
    ax.legend(fontsize=5.5, frameon=False, ncol=2)
    ax.grid(alpha=0.25, lw=0.4)
    fig.savefig(FIGS / "fig_review_noise.pdf")
    plt.close(fig)


def fig_quant(quant):
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    ks = sorted({r["k"] for r in quant["rows"]})
    bws = sorted({r["b_w"] for r in quant["rows"] if r["b_w"]}) + [None]
    xt = list(range(len(bws)))
    for k, col in zip(ks, ["#d9a5a5", "#b85c5c", "#7a1f2b"]):
        for dec, ls in (("reorth", "-"), ("transpose", "--")):
            y = [np.mean([r["ant"] for r in quant["rows"]
                          if r["k"] == k and r["b_w"] == b and r["decoder"] == dec]) for b in bws]
            ax.plot(xt, y, ls=ls, marker="o", color=col, label=f"$k$={k}, {dec}")
    ax.set_xticks(xt, [str(b) if b else "float" for b in bws])
    ax.set_xlabel("Broadcast bits per weight $b_w$")
    ax.set_ylabel("Antenna-domain NMSE")
    ax.legend(fontsize=5.5, frameon=False, ncol=2)
    ax.grid(alpha=0.25, lw=0.4)
    fig.savefig(FIGS / "fig_review_quant.pdf")
    plt.close(fig)


def tables(main, rule, noise, quant):
    L = []
    if main:
        meths = ["completion_qval", "completion_qrule", "completion_qfull", "target_pca",
                 "ablation_random_drop", "shrinkage_val", "shrinkage_oracle",
                 "grassmann_val", "grassmann_oracle"]
        L += [f"# Review experiments ({main['env']}, b_c={main['b_c']}, b_w={main['b_w']})",
              "", f"No adaptation: antenna NMSE {main['A']['ant']:.4f}", "",
              "## Antenna NMSE (seed-averaged per user)", "",
              "| k | " + " | ".join(meths) + " |", "|--:|" + "--:|" * len(meths)]
        for e in main["summary"]:
            L.append(f"| {e['k']} | " + " | ".join(
                f"{e[m]['ant_mean']:.4f}" if m in e else "–" for m in meths) + " |")
        L += ["", "## Paired delta vs no adaptation (user-weighted, episode bootstrap 95% CI)",
              "", "| k | method | Δ user-wt [CI] | Δ episode-wt [CI] |", "|--:|---|---|---|"]
        for e in main["summary"]:
            for m in meths:
                if m in e:
                    d = e[m]["delta_vs_A"]
                    L.append(f"| {e['k']} | {m} | {d['user_weighted']:+.4f} "
                             f"[{d['user_weighted_ci'][0]:+.4f}, {d['user_weighted_ci'][1]:+.4f}] | "
                             f"{d['episode_weighted']:+.4f} [{d['episode_weighted_ci'][0]:+.4f}, "
                             f"{d['episode_weighted_ci'][1]:+.4f}] |")
        L += ["", "## Paired delta vs completion (q by held-out), user-weighted", "",
              "| k | method | Δ [CI] |", "|--:|---|---|"]
        for e in main["summary"]:
            for m in meths:
                dv = e.get(m, {}).get("delta_vs", {}).get("completion_qval")
                if dv:
                    L.append(f"| {e['k']} | {m} | {dv['user_weighted']:+.4f} "
                             f"[{dv['user_weighted_ci'][0]:+.4f}, {dv['user_weighted_ci'][1]:+.4f}] |")
        L += ["", "## Cost ratio vs fine-tuning (cost law, b_w = 16)", "",
              "| k | b_c | q | completion+val / W+val | rule (no val) / W+val | rule (no val) / W (no val) |",
              "|--:|--:|--:|--:|--:|--:|"]
        n_val = main["n_val"]
        for e in main["summary"]:
            if "completion_qrule" not in e:
                continue
            k = e["k"]
            q_rule = int(round(np.mean(e["completion_qrule"]["q_values"])))
            q_val = int(round(np.mean(e.get("completion_qval", {}).get("q_values", [q_rule]))))
            for b_c in (8, 16):
                cw = lambda nv: M.cost("W", k=k, D=4096, r=128, b_c=b_c, b_w=16, n_val=nv)["total_bits"]
                cs = lambda q, nv: M.cost("completion", k=k, D=4096, r=128, b_c=b_c, b_w=16,
                                          q=q, n_val=nv)["total_bits"]
                L.append(f"| {k} | {b_c} | {q_rule} | {cs(q_val, n_val) / cw(n_val):.3f} | "
                         f"{cs(q_rule, 0) / cw(n_val):.3f} | {cs(q_rule, 0) / cw(0):.3f} |")
    if rule:
        L += ["", "## Spike rule agreement", ""]
        for env, er in rule["envs"].items():
            ag = {k: v for k, v in er.items() if k.startswith("agree")}
            L.append(f"- {env}: outside energy {er['test_outside_energy']:.3f} "
                     f"(logged {er['logged_outside']}), agreement {ag}")
            for r in er["rows"]:
                key = next(k for k in r if k.startswith("deff="))
                L.append(f"  - k={r['k']} seed={r['subset_seed']}: q_rule={r[key]['q_rule']} "
                         f"q_val={r.get('q_val')} q_test_best={r['q_test_oracle']} "
                         f"spikes={r[key]['n_spikes']} sigma2={r[key]['sigma2']:.3e}")
    if noise:
        L += ["", "## Noisy collection (mean over subsets)", "",
              "| SNR | k | rule | held-out | q_full | target PCA | spikes |", "|--|--:|--:|--:|--:|--:|--:|"]
        for s in sorted({r["snr_db"] for r in noise["rows"]}, key=lambda s: 1e9 if s is None else s):
            for k in sorted({r["k"] for r in noise["rows"]}):
                rs = [r for r in noise["rows"] if r["snr_db"] == s and r["k"] == k]
                f = lambda m: (f"{np.mean([r[m]['ant'] for r in rs]):.4f}" if m in rs[0] else "–")
                L.append(f"| {'clean' if s is None else s} | {k} | {f('completion_qrule')} | "
                         f"{f('completion_qval')} | {f('completion_qfull')} | {f('target_pca')} | "
                         f"{np.mean([r['rule']['n_spikes'] for r in rs]):.1f} |")
    if quant:
        L += ["", "## Basis quantization", "", "| k | b_w | decoder | NMSE | orth err | broadcast bits |",
              "|--:|--:|---|--:|--:|--:|"]
        for k in sorted({r["k"] for r in quant["rows"]}):
            for b in sorted({r["b_w"] or 99 for r in quant["rows"]}):
                for dec in ("reorth", "transpose"):
                    rs = [r for r in quant["rows"] if r["k"] == k and (r["b_w"] or 99) == b
                          and r["decoder"] == dec]
                    if rs:
                        L.append(f"| {k} | {'float' if b == 99 else b} | {dec} | "
                                 f"{np.mean([r['ant'] for r in rs]):.4f} | "
                                 f"{np.mean([r['orth_err'] for r in rs]):.2e} | "
                                 f"{np.mean([r['broadcast_bits'] for r in rs]):.0f} |")
    (TABS / "review_tables.md").write_text("\n".join(L) + "\n")


def main():
    for d in (FIGS, TABS):
        d.mkdir(parents=True, exist_ok=True)
    main_, rule = _load(f"review_main{TAG}_latest.json"), _load("review_rule_latest.json")
    noise, quant = _load(f"review_noise{TAG}_latest.json"), _load(f"review_quant{TAG}_latest.json")
    if main_:
        fig_bits(main_)
    if rule:
        fig_rule(rule)
    if noise:
        fig_noise(noise)
    if quant:
        fig_quant(quant)
    tables(main_, rule, noise, quant)
    print("figures ->", FIGS, " tables ->", TABS / "review_tables.md")


if __name__ == "__main__":
    main()
