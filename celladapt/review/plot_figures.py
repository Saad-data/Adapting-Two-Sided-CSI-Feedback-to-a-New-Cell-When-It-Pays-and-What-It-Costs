"""Fig. 1-3 for the camera-ready, from the frozen numbers (Table I, cv_decide.md PR/k ranges,
cost_accuracy.md). Larger fonts than the submitted version: 9 pt labels, 8 pt ticks, >=7 pt legends.

Usage (repo root):
  python celladapt/review/plot_figures.py \\
      celladapt/results/figures \\
      celladapt/results/tables/cost_accuracy.md
"""
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
OUT = sys.argv[1]
BUR, BLU, GRY, BRN, NAV = "#7a1f2b", "#1f5a7a", "#7f8c8d", "#a67c52", "#2c3e50"

# ---------------- Fig. 1
A = 0.5587
comp = {8: .5347, 16: .5017, 32: .4625, 64: .3987, 128: .3198, 256: .2435, 512: .2091, 1024: .1826, 2027: .1685}
W = {8: .559, 32: .539, 128: .438, 256: .291, 1024: .187, 2027: .171}
lora = {128: .424, 256: .303}
fig, ax = plt.subplots(figsize=(3.45, 2.05))
ax.axhline(A, color=NAV, ls="--", lw=0.9, label="Unadapted (A)")
ax.plot(list(W), list(W.values()), "D-", color=BRN, ms=4, lw=1.1, label="Fine-tuning (W)")
ax.plot(list(lora), list(lora.values()), "s", color=GRY, ms=5, mfc="white", mew=1.0, label="LoRA")
ax.plot(list(comp), list(comp.values()), "o-", color=BUR, ms=4, lw=1.3, label="Completion (ours)")
ax.set_xscale("log", base=2)
ax.xaxis.set_major_locator(FixedLocator([8, 32, 128, 512, 2027]))
ax.xaxis.set_major_formatter(FixedFormatter(["8", "32", "128", "512", "2027"]))
ax.xaxis.set_minor_locator(NullLocator())
ax.set_xlabel("Collected users $k$"); ax.set_ylabel("Antenna NMSE")
ax.set_ylim(0.14, 0.60); ax.grid(True, lw=0.3, color="0.85")
ax.legend(loc="lower left", frameon=False, labelspacing=0.3, handletextpad=0.4)
fig.savefig(f"{OUT}/fig1_nmse_vs_k.pdf"); fig.savefig(f"{OUT}/fig1_nmse_vs_k.png", dpi=200); plt.close(fig)

# ---------------- Fig. 2
ks = [8, 16, 32, 64, 128, 256]
pr = {"E2 (UMa, no gain)": [(.849, .925), (.887, .925), (.857, .890), (.807, .862), (.765, .781), (.670, .681)],
      "E3 (RMa)":          [(.744, .907), (.658, .757), (.673, .732), (.523, .561), (.406, .438), (.276, .281)],
      "E4 (ray-traced)":   [(.746, .866), (.504, .842), (.551, .706), (.353, .547), (.249, .343), (.178, .224)]}
sty = {"E2 (UMa, no gain)": (NAV, "s"), "E3 (RMa)": (BLU, "^"), "E4 (ray-traced)": (BUR, "o")}
fig, ax = plt.subplots(figsize=(3.45, 2.05))
for site, rng in pr.items():
    col, mk = sty[site]; lo = [a for a, b in rng]; hi = [b for a, b in rng]
    ax.fill_between(ks, lo, hi, color=col, alpha=0.18, lw=0)
    ax.plot(ks, lo, "-", color=col, lw=0.8); ax.plot(ks, hi, "-", color=col, lw=0.8)
    ax.plot(ks, [(a + b) / 2 for a, b in rng], mk, color=col, ms=4.5, ls="none", label=site)
ax.set_xscale("log", base=2)
ax.xaxis.set_major_locator(FixedLocator(ks)); ax.xaxis.set_major_formatter(FixedFormatter([str(k) for k in ks]))
ax.xaxis.set_minor_locator(NullLocator())
ax.set_xlabel("Collected users $k$"); ax.set_ylabel("Normalized effective rank")
ax.set_ylim(0.15, 0.95); ax.grid(True, lw=0.3, color="0.85")
ax.legend(loc="lower left", frameon=False, labelspacing=0.3, handletextpad=0.4)
fig.savefig(f"{OUT}/fig2_effr_norm_vs_k.pdf"); fig.savefig(f"{OUT}/fig2_effr_norm_vs_k.png", dpi=200); plt.close(fig)

# ---------------- Fig. 3
# Read names from the header row of cost_accuracy.md.
rows = []
header = None
for line in open(sys.argv[2]):
    stripped = line.strip()
    if not stripped.startswith("|"):
        continue
    cells = [c.strip() for c in stripped.strip("|").split("|")]
    if not cells:
        continue
    if cells[0] == "k":
        header = cells[1:]
        continue
    if header is None or not re.fullmatch(r"\d+", cells[0]):
        continue
    k = int(cells[0])
    for n, c in zip(header, cells[1:]):
        if c not in ("–", "-", ""):
            a, b = c.split(" @ ")
            rows.append((n, k, float(a), float(b)))
STYLE = {"comp_qfull": ("Completion, $q=\\min(k,r)$", BUR, "o", True),
         "tlpca_p_cv": ("TL-PCA-P, CV", BLU, "^", True),
         "tlpca_d_cv": ("TL-PCA-D, CV", BLU, "v", True),
         "comp_qval": ("Completion, held-out $q$", BUR, "o", False),
         "tlpca_p_val": ("TL-PCA-P, held-out", BLU, "^", False),
         "tlpca_d_val": ("TL-PCA-D, held-out", BLU, "v", False),
         "target_pca": ("Target PCA", GRY, "s", False),
         "W": ("Fine-tuning (W)", BRN, "D", True)}
ytop = 0.575
fig, ax = plt.subplots(figsize=(3.45, 2.6))
for m, (lab, col, mk, filled) in STYLE.items():
    pts = sorted((b, a, k) for n, k, a, b in rows if n == m and a <= ytop)
    if not pts:
        continue
    x, y, kk = zip(*pts)
    ax.plot(x, y, "-", color=col, lw=0.8, alpha=0.6)
    ax.plot(x, y, mk, color=col, ms=5, mfc=col if filled else "white", mew=1.0, label=lab, ls="none")
    if m == "comp_qfull":
        for xi, yi, ki in pts:
            off, ha = ((-6, 2), "right") if ki == 128 else ((0, 6), "center")
            ax.annotate(f"$k$={ki}", (xi, yi), fontsize=7.5, textcoords="offset points", xytext=off, ha=ha)
ax.axhline(A, color=NAV, ls="--", lw=0.9)
ax.text(1.9, A - 0.005, "Unadapted", fontsize=7.5, color=NAV, va="top")
ax.set_xscale("log")
xt = [0.5, 1, 2, 5, 10]
ax.xaxis.set_major_locator(FixedLocator(xt)); ax.xaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in xt]))
ax.xaxis.set_minor_locator(NullLocator())
ax.set_xlim(0.5, 18); ax.set_ylim(0.205, ytop)
ax.set_xlabel("Total cell signaling (Mbit)"); ax.set_ylabel("Antenna NMSE")
ax.grid(True, lw=0.3, color="0.85")
ax.legend(ncol=1, loc="lower left", frameon=False, handletextpad=0.3, borderaxespad=0.2, labelspacing=0.25)
fig.savefig(f"{OUT}/fig_cost_accuracy.pdf"); fig.savefig(f"{OUT}/fig_cost_accuracy.png", dpi=200); plt.close(fig)
print("ok")
