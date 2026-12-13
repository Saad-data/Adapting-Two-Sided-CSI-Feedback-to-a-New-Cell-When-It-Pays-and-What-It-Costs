"""Task 2: antenna NMSE versus total cell bits, one curve per method across k.

Reads review_tlpca_latest.json (task 1) and the fine-tuning log (Table I's W
column). W bits use the paper ledger: (k + n_val) uplink at b_c plus the
encoder broadcast P_enc * b_w; W NMSE is the mean antenna_nmse per k over all
rows of the W log (subsets x source checkpoints), as in Table I.

Usage (repo root):
  python -m review.plot_cost_accuracy
  python -m review.plot_cost_accuracy --w-json celladapt/results/logs/baseline_w_latest.json
Outputs: results/figures/fig_cost_accuracy.pdf, results/tables/cost_accuracy.md
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np

from review import context as C
from review import subspace_baselines as SB

STYLE = {  # method: (label, colour, marker, filled). Filled = needs no held-out channels.
    "comp_qfull": ("Completion, $q=\\min(k,r)$", "#7a1f2b", "o", True),
    "tlpca_p_cv": ("TL-PCA-P, CV", "#1f5a7a", "^", True),
    "tlpca_d_cv": ("TL-PCA-D, CV", "#1f5a7a", "v", True),
    "comp_qval": ("Completion, held-out $q$", "#7a1f2b", "o", False),
    "tlpca_p_val": ("TL-PCA-P, held-out", "#1f5a7a", "^", False),
    "tlpca_d_val": ("TL-PCA-D, held-out", "#1f5a7a", "v", False),
    "target_pca": ("Target PCA", "#7f8c8d", "s", False),
    "W": ("Fine-tuning (W)", "#a67c52", "D", True),
}


def load_w(path, ks, D, r, b_c, b_w, n_val):
    rows = json.loads(open(path).read())["rows"]
    by_k = defaultdict(list)
    for row in rows:
        if "antenna_nmse" in row:
            by_k[int(row["k"])].append(float(row["antenna_nmse"]))
    out = []
    for k in ks:
        if by_k.get(k):
            out.append(dict(k=k, method="W", ant=float(np.mean(by_k[k])),
                            bits=float(SB.bits("W", k=k, D=D, r=r, b_c=b_c, b_w=b_w, n_val=n_val))))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tlpca-json", default=None)
    p.add_argument("--w-json", default=None)
    p.add_argument("--D", type=int, default=4096)
    p.add_argument("--r", type=int, default=128)
    p.add_argument("--n-val", type=int, default=88)
    a = p.parse_args()
    logs = C.ROOT / "celladapt/results/logs"
    tj = json.loads(open(a.tlpca_json or logs / "review_tlpca_latest.json").read())
    rows = [r for r in tj["rows"] if r["method"] in STYLE]
    ks = sorted({r["k"] for r in rows})
    wpath = a.w_json or logs / "baseline_w_latest.json"
    try:
        rows += load_w(wpath, ks, a.D, a.r, tj["b_c"], tj["b_w"], a.n_val)
    except FileNotFoundError:
        print("W log not found at", wpath, "- plotting without W")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from review.paper_style import apply
    apply()
    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    # y range set by the methods that start from the source codec; target PCA at
    # small k lies far above it and is left off the plot (say so in the caption)
    lo = min(r["ant"] for r in rows)
    ytop = max(tj["A_ant"], max(r["ant"] for r in rows if r["method"] != "target_pca")) * 1.04
    for m, (lab, col, mk, filled) in STYLE.items():
        pts = sorted((r["bits"] / 1e6, r["ant"], r["k"]) for r in rows
                     if r["method"] == m and r["ant"] <= ytop)
        if not pts:
            continue
        x, y, kk = zip(*pts)
        ax.plot(x, y, "-", color=col, lw=0.7, alpha=0.6)
        ax.plot(x, y, mk, color=col, ms=4, mfc=col if filled else "white", mew=0.9, label=lab, ls="none")
        if m == "comp_qfull":
            for xi, yi, ki in pts:
                ax.annotate(f"$k$={ki}", (xi, yi), fontsize=5.5, textcoords="offset points",
                            xytext=(0, 5), ha="center", annotation_clip=True)
    ax.axhline(tj["A_ant"], color="#2c3e50", ls="--", lw=0.8, label="Unadapted")
    ax.set_ylim(lo * 0.78, ytop)
    ax.set_xlim(0.55, None)
    ax.set_xscale("log")
    ax.set_xlabel("Total cell signaling (Mbit)")
    ax.set_ylabel("Antenna NMSE")
    ax.grid(True, which="major", lw=0.3, color="0.85")
    ax.legend(ncol=1, loc="lower left", frameon=False, handletextpad=0.3, borderaxespad=0.2,
              labelspacing=0.2, fontsize=5.5)
    figs = C.ROOT / "celladapt/results/figures"
    figs.mkdir(parents=True, exist_ok=True)
    fig.savefig(figs / "fig_cost_accuracy.pdf", bbox_inches="tight")

    L = ["# Antenna NMSE and total bits per method and k", "",
         "| k | " + " | ".join(STYLE) + " |", "|--:|" + "---|" * len(STYLE)]
    for k in ks:
        cells = []
        for m in STYLE:
            r = next((r for r in rows if r["method"] == m and r["k"] == k), None)
            cells.append(f"{r['ant']:.4f} @ {r['bits'] / 1e6:.2f}" if r else "–")
        L.append(f"| {k} | " + " | ".join(cells) + " |")
    tabs = C.ROOT / "celladapt/results/tables"
    tabs.mkdir(parents=True, exist_ok=True)
    (tabs / "cost_accuracy.md").write_text("\n".join(L) + "\n")
    print("wrote", figs / "fig_cost_accuracy.pdf", tabs / "cost_accuracy.md")


if __name__ == "__main__":
    main()
