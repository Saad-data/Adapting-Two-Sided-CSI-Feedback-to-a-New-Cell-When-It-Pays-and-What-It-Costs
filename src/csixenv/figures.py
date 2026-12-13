"""Figure and table generation from evaluation JSON logs."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from csixenv.eval.factorial import CELL_ORDER

ENV_ORDER = ("e1_umi", "e2_uma", "e3_rma", "e4_raymobtime")

ENV_LABELS = {
    "e1_umi": "E1 UMi",
    "e2_uma": "E2 UMa",
    "e3_rma": "E3 RMa",
    "e4_raymobtime": "E4 Raymobtime",
    "e4_deepmimo": "E4 DeepMIMO",
}

FIG_DPI = 300
# IEEE conference column width ≈ 3.5 in; use for single-column figures.
FIG_W = 3.5
FIG_H = 2.6
FIG_W_WIDE = 7.16  # full two-column span if needed
LEGEND_FONTSIZE = 7.0
ANNOT_FONTSIZE = 7.0

FEWSHOT_STYLES = {
    "frozen": {"color": "#2166ac", "marker": "o", "label": "Frozen"},
    "refit": {"color": "#b2182b", "marker": "s", "label": "Refit"},
    "beams_only": {"color": "#4d9221", "marker": "^", "label": "Beams-only"},
    "scale_only": {"color": "#c51b7d", "marker": "D", "label": "Scale-only"},
}

FEWSHOT_REF_DEFAULTS = {
    "A": 1.1448,
    "D": 0.9231,
    "E": 0.1370,
    "nmse1": 1.0,
}

CELL_LABELS_PAPER = {
    "A": "zero-shot",
    "B": "E4 beams, E1 scale",
    "F": "scale-only",
    "C": "target preproc. + src. weights",
    "D": "weight-only",
    "E": "target-matched reference",
}


def _configure_matplotlib() -> None:
    """IEEE-like typography: Times/serif, ~8 pt (matches IEEEtran body when column-width)."""
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [
                "Times New Roman",
                "Times",
                "Nimbus Roman",
                "TeX Gyre Termes",
                "DejaVu Serif",
            ],
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "axes.titleweight": "normal",
            "axes.titlepad": 4,
            "legend.fontsize": LEGEND_FONTSIZE,
            "legend.handlelength": 1.4,
            "legend.handletextpad": 0.4,
            "legend.columnspacing": 0.8,
            "legend.labelspacing": 0.25,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#222222",
            "axes.labelcolor": "#000000",
            "xtick.color": "#222222",
            "ytick.color": "#222222",
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.pad": 2,
            "ytick.major.pad": 2,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "grid.color": "#CCCCCC",
            "grid.linewidth": 0.5,
            "grid.alpha": 0.4,
            "lines.linewidth": 1.4,
            "lines.markersize": 4.5,
            "errorbar.capsize": 2,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.edgecolor": "white",
            "savefig.dpi": FIG_DPI,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "mathtext.fontset": "stix",
            "text.usetex": False,
        }
    )


def _style_axes(ax, *, grid_axis: str = "y") -> None:
    ax.grid(axis=grid_axis, alpha=0.35, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


def _legend_left(ax, **kwargs) -> None:
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.32), **kwargs)


def _legend_upper_left(ax, **kwargs) -> None:
    ax.legend(frameon=False, loc="upper left", **kwargs)


def _legend_upper_right(ax, **kwargs) -> None:
    ax.legend(frameon=False, loc="upper right", **kwargs)


def _legend_below(ax, *, ncol: int, y: float = -0.18, **kwargs) -> None:
    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        ncol=ncol,
        **kwargs,
    )


def _finalize_figure(
    fig,
    *,
    bottom: float | None = None,
    right: float | None = None,
    left: float | None = None,
    top: float | None = None,
    tight: bool = True,
) -> None:
    if tight:
        fig.tight_layout()
    kwargs: dict[str, float] = {}
    if bottom is not None:
        kwargs["bottom"] = bottom
    if right is not None:
        kwargs["right"] = right
    if left is not None:
        kwargs["left"] = left
    if top is not None:
        kwargs["top"] = top
    if kwargs:
        fig.subplots_adjust(**kwargs)


def _set_log2_xticks(
    ax,
    values: list[int] | tuple[int, ...],
    *,
    xmin_factor: float = 0.82,
    xmax_factor: float = 1.08,
) -> None:
    budgets = [int(v) for v in values]
    ax.set_xscale("log", base=2)
    ax.set_xticks(budgets)
    ax.set_xticklabels([str(k) for k in budgets])
    if budgets:
        ax.set_xlim(budgets[0] * xmin_factor, budgets[-1] * xmax_factor)


def _shade_palette(n: int, *, lo: float = 0.32, hi: float = 0.92) -> list[str]:
    """Single-hue blue ramp (light → dark)."""
    import matplotlib
    import matplotlib.colors as mcolors

    _configure_matplotlib()
    cmap = matplotlib.colormaps["Blues"]
    if n <= 0:
        return []
    if n == 1:
        return [mcolors.to_hex(cmap(hi))]
    return [mcolors.to_hex(cmap(t)) for t in np.linspace(lo, hi, n)]


def _loss_style(loss: str) -> dict[str, str]:
    dark, light = _shade_palette(2, lo=0.50, hi=0.88)
    styles = {
        "nmse": {"color": dark, "label": "NMSE-trained", "marker": "o"},
        "precoding": {"color": light, "label": "Precoding-aware", "marker": "s"},
    }
    return styles[loss]


def _factorial_color(cell: str) -> str:
    shades = _shade_palette(len(CELL_ORDER), lo=0.32, hi=0.94)
    cell_key = "D_transplant" if cell == "D" else cell
    idx = CELL_ORDER.index(cell_key) if cell_key in CELL_ORDER else 0
    return shades[min(idx, len(shades) - 1)]



def _bar_style() -> dict[str, Any]:
    return {"edgecolor": "white", "linewidth": 0.6, "zorder": 3, "capsize": 3}


def _save_fig(
    fig,
    out_path: Path,
    *,
    dpi: int = FIG_DPI,
    pad_inches: float = 0.05,
    tight: bool = True,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs: dict[str, Any] = {
        "dpi": dpi,
        "facecolor": "white",
    }
    if tight:
        save_kwargs["bbox_inches"] = "tight"
        save_kwargs["pad_inches"] = pad_inches
    fig.savefig(out_path, **save_kwargs)
    import matplotlib.pyplot as plt

    plt.close(fig)
    return out_path


def _bar_yerr(mean: float, row: dict) -> tuple[float, float] | None:
    ci = row.get("nmse", {}).get("bootstrap_95ci")
    if ci and ci.get("lo") is not None:
        return (max(0.0, mean - ci["lo"]), max(0.0, ci["hi"] - mean))
    std = row.get("nmse", {}).get("std")
    if std is not None:
        return (std, std)
    return None


def load_eval_report(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def latest_eval_log(log_dir: Path, mode: str) -> Path | None:
    candidates = sorted(log_dir.glob(f"eval_{mode}_*.json"))
    return candidates[-1] if candidates else None


def _parse_env_mode(key: str) -> tuple[str, str]:
    if "/" in key:
        env_id, mode_key = key.split("/", 1)
        return env_id, mode_key
    return key, "zero_shot"


def series_from_report(
    report: dict[str, Any],
    metric: str,
    *,
    mode_suffix: str = "zero_shot",
    losses: tuple[str, ...] = ("nmse", "precoding"),
) -> dict[str, dict[str, tuple[float, float]]]:
    """Return {loss: {env_id: (mean, std)}} for a metric."""
    out: dict[str, dict[str, tuple[float, float]]] = {l: {} for l in losses}
    for loss_name, env_modes in report.get("by_loss_env", {}).items():
        if loss_name not in losses:
            continue
        for key, stats in env_modes.items():
            env_id, mode_key = _parse_env_mode(key)
            if mode_key != mode_suffix:
                continue
            if metric not in stats:
                continue
            out[loss_name][env_id] = (stats[metric]["mean"], stats[metric]["std"])
    return out


def few_shot_series(
    report: dict[str, Any],
    metric: str,
    *,
    losses: tuple[str, ...] = ("nmse", "precoding"),
) -> dict[str, dict[str, dict[int, tuple[float, float]]]]:
    """{loss: {env_id: {k: (mean, std)}}} parsed from few_shot_K keys."""
    out: dict[str, dict[str, dict[int, tuple[float, float]]]] = {l: {} for l in losses}
    for loss_name, env_modes in report.get("by_loss_env", {}).items():
        if loss_name not in losses:
            continue
        for key, stats in env_modes.items():
            env_id, mode_key = _parse_env_mode(key)
            m = re.match(r"few_shot_(\d+)", mode_key)
            if not m:
                continue
            k = int(m.group(1))
            out[loss_name].setdefault(env_id, {})[k] = (
                stats[metric]["mean"],
                stats[metric]["std"],
            )
    return out


def git_head(root: Path) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def reproducibility_block(root: Path, report: dict[str, Any] | None = None) -> dict[str, str]:
    root = Path(root)
    manifest_hash = None
    if report:
        manifest_hash = report.get("manifest_file_sha256")
    if not manifest_hash:
        mf = root / "data/manifests/e1_umi_manifest.json"
        if mf.exists():
            from csixenv.manifest import sha256_file

            manifest_hash = sha256_file(mf)
    return {
        "git_commit": git_head(root) or "unknown",
        "manifest_sha256": manifest_hash or "unknown",
    }


def write_macros_tex(path: Path, repro: dict[str, str], seeds: str = "42--46") -> None:
    lines = [
        "% Auto-generated by scripts/make_figures.py — do not edit by hand",
        f"\\newcommand{{\\ManifestHash}}{{{repro['manifest_sha256']}}}",
        f"\\newcommand{{\\GitCommit}}{{{repro['git_commit'][:12]}}}",
        f"\\newcommand{{\\TrainSeeds}}{{{seeds}}}",
    ]
    path.write_text("\n".join(lines) + "\n")


def to_latex_zero_shot_table(
    report: dict[str, Any],
    *,
    caption: str = "Zero-shot antenna-domain NMSE and ZF SE loss (\\%).",
    label: str = "tab:zeroshot",
) -> str:
    """Paper-ready table comparing both training objectives across environments."""
    nmse = series_from_report(report, "nmse_mean")
    zf = series_from_report(report, "zf_se_loss_pct")
    envs = [e for e in ENV_ORDER if any(e in nmse[l] for l in nmse)]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Env & \multicolumn{2}{c}{NMSE $\downarrow$} & \multicolumn{2}{c}{ZF SE loss (\%) $\downarrow$} \\",
        r" & NMSE & Prec. & NMSE & Prec. \\",
        r"\midrule",
    ]
    for env_id in envs:
        label = ENV_LABELS.get(env_id, env_id)
        cells = []
        for loss in ("nmse", "precoding"):
            if env_id in nmse[loss]:
                m, s = nmse[loss][env_id]
                cells.append(f"{m:.3f}$\\pm${s:.3f}")
            else:
                cells.append("--")
        for loss in ("nmse", "precoding"):
            if env_id in zf[loss]:
                m, s = zf[loss][env_id]
                cells.append(f"{m:.1f}$\\pm${s:.1f}")
            else:
                cells.append("--")
        lines.append(f"{label} & {' & '.join(cells)} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def to_latex_few_shot_table(
    report: dict[str, Any],
    metric: str = "nmse_mean",
    *,
    caption: str = "Few-shot NMSE after adaptation on held-out environments.",
    label: str = "tab:fewshot",
) -> str:
    fs = few_shot_series(report, metric)
    envs = [e for e in ENV_ORDER if any(e in fs[l] for l in fs)]
    shots = sorted({k for loss in fs.values() for em in loss.values() for k in em})
    if not envs or not shots:
        return "% few-shot table: no data"
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{l" + "c" * len(shots) + "}",
        r"\toprule",
        "Env & " + " & ".join(str(k) for k in shots) + r" \\",
        r"\midrule",
    ]
    for env_id in envs:
        row = [ENV_LABELS.get(env_id, env_id)]
        for k in shots:
            val = "--"
            for loss in ("nmse", "precoding"):
                if env_id in fs[loss] and k in fs[loss][env_id]:
                    m, s = fs[loss][env_id][k]
                    val = f"{m:.3f}$\\pm${s:.3f}"
                    break
            row.append(val)
        lines.append(" & ".join(row) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def plot_nmse_transfer(
    report: dict[str, Any],
    out_path: Path,
    *,
    dpi: int = FIG_DPI,
) -> Path:
    import matplotlib.pyplot as plt

    _configure_matplotlib()
    data = series_from_report(report, "nmse_mean")
    envs = [e for e in ENV_ORDER if any(e in data[l] for l in data)]
    if not envs:
        raise ValueError("no zero-shot NMSE data in report")

    x = np.arange(len(envs))
    width = 0.36
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    for i, loss in enumerate(("nmse", "precoding")):
        style = _loss_style(loss)
        means, errs = [], []
        for env_id in envs:
            if env_id in data[loss]:
                m, s = data[loss][env_id]
                means.append(m)
                errs.append(s)
            else:
                means.append(np.nan)
                errs.append(0.0)
        ax.bar(
            x + (i - 0.5) * width,
            means,
            width,
            yerr=errs,
            color=style["color"],
            label=style["label"],
            **_bar_style(),
        )
    ax.set_xticks(x)
    ax.set_xticklabels([ENV_LABELS[e] for e in envs])
    ax.set_ylabel("Antenna-domain NMSE")
    ax.set_title("Zero-shot transfer (diagnostic)")
    _legend_upper_left(ax)
    _style_axes(ax)
    _finalize_figure(fig)
    return _save_fig(fig, out_path, dpi=dpi)


def plot_se_loss(
    report: dict[str, Any],
    out_path: Path,
    *,
    precoder: str = "zf",
    dpi: int = FIG_DPI,
) -> Path:
    import matplotlib.pyplot as plt

    _configure_matplotlib()
    metric = f"{precoder}_se_loss_pct"
    data = series_from_report(report, metric)
    envs = [e for e in ENV_ORDER if any(e in data[l] for l in data)]
    if not envs:
        raise ValueError(f"no {metric} data in report")

    x = np.arange(len(envs))
    width = 0.36
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    for i, loss in enumerate(("nmse", "precoding")):
        style = _loss_style(loss)
        means, errs = [], []
        for env_id in envs:
            if env_id in data[loss]:
                m, s = data[loss][env_id]
                means.append(m)
                errs.append(s)
            else:
                means.append(np.nan)
                errs.append(0.0)
        ax.bar(
            x + (i - 0.5) * width,
            means,
            width,
            yerr=errs,
            color=style["color"],
            label=style["label"],
            **_bar_style(),
        )
    ax.set_xticks(x)
    ax.set_xticklabels([ENV_LABELS[e] for e in envs])
    ax.set_ylabel(f"{precoder.upper()} SE loss (%)")
    ax.set_title(f"Mismatched {precoder.upper()} spectral-efficiency loss")
    _legend_upper_left(ax)
    _style_axes(ax)
    _finalize_figure(fig)
    return _save_fig(fig, out_path, dpi=dpi)


def plot_few_shot_curves(
    report: dict[str, Any],
    out_path: Path,
    *,
    metric: str = "nmse_mean",
    dpi: int = FIG_DPI,
) -> Path:
    import matplotlib.pyplot as plt

    _configure_matplotlib()
    fs = few_shot_series(report, metric)
    envs = [e for e in ENV_ORDER if any(e in fs[l] for l in fs)]
    if not envs:
        raise ValueError("no few-shot data in report")

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    env_shades = _shade_palette(len(envs), lo=0.45, hi=0.92)
    linestyles = {"nmse": "-", "precoding": "--"}
    for j, env_id in enumerate(envs):
        for loss in ("nmse", "precoding"):
            if env_id not in fs[loss]:
                continue
            shots = sorted(fs[loss][env_id])
            means = [fs[loss][env_id][k][0] for k in shots]
            errs = [fs[loss][env_id][k][1] for k in shots]
            ax.errorbar(
                shots,
                means,
                yerr=errs,
                marker=_loss_style(loss)["marker"],
                linestyle=linestyles[loss],
                color=env_shades[j],
                label=f"{ENV_LABELS[env_id]} ({_loss_style(loss)['label']})",
                capsize=3,
                markeredgecolor="white",
                markeredgewidth=0.6,
                zorder=3,
            )
    ax.set_xlabel("Adaptation shots $k$")
    ax.set_ylabel("NMSE" if "nmse" in metric else metric)
    ax.set_title("Few-shot adaptation on held-out environments")
    _legend_upper_right(ax, ncol=2)
    _style_axes(ax, grid_axis="both")
    _finalize_figure(fig)
    return _save_fig(fig, out_path, dpi=dpi)


def _fewshot_adaptation_stats(report: dict[str, Any]) -> dict[str, dict[int, tuple[float, float]]]:
    stats: dict[str, dict[int, tuple[float, float]]] = {}
    rows = report.get("results", [])
    for condition in ("frozen", "refit"):
        by_k: dict[int, list[float]] = {}
        for r in rows:
            if r.get("condition") != condition:
                continue
            k = int(r["k"])
            by_k.setdefault(k, []).append(float(r["nmse"]))
        stats[condition] = {
            k: (float(np.mean(v)), float(np.std(v))) for k, v in sorted(by_k.items())
        }
    return stats


def _factorial_refs(factorial_report: dict[str, Any]) -> dict[str, float]:
    refs = {}
    res = factorial_report.get("results", {})
    for c in ("A", "D", "E"):
        m = res.get(c, {}).get("nmse", {}).get("mean")
        if m is not None:
            refs[c] = float(m)
    return refs


def _fewshot_rows_summary(
    report: dict[str, Any],
) -> tuple[list[int], dict[tuple[str, int], list[float]]]:
    rows = report.get("results", [])
    budgets = sorted({int(r["k"]) for r in rows})
    summary: dict[tuple[str, int], list[float]] = {}
    for row in rows:
        summary.setdefault((row["condition"], int(row["k"])), []).append(float(row["nmse"]))
    return budgets, summary


def _fewshot_reference_lines(factorial_report: dict[str, Any] | None = None) -> dict[str, float]:
    refs = dict(FEWSHOT_REF_DEFAULTS)
    if factorial_report:
        for cell, value in _factorial_refs(factorial_report).items():
            refs[cell] = value
    return refs


def _fewshot_paired_deltas(
    paired_report: dict[str, Any] | None = None,
    aligned_report: dict[str, Any] | None = None,
) -> dict[int, dict[str, float]]:
    """Return {k: {delta, lo, hi}} for refit − frozen."""
    out: dict[int, dict[str, float]] = {}
    if aligned_report and aligned_report.get("rows"):
        for row in aligned_report["rows"]:
            ci = row.get("paired_ci") or {}
            out[int(row["k"])] = {
                "delta": float(row["paired_delta"]),
                "lo": float(ci.get("lo", row["paired_delta"])),
                "hi": float(ci.get("hi", row["paired_delta"])),
            }
        return out
    if paired_report and paired_report.get("results"):
        for row in paired_report["results"]:
            ci = row.get("bootstrap_95ci") or {}
            out[int(row["k"])] = {
                "delta": float(row["point_estimate_mean_a_minus_b"]),
                "lo": float(ci.get("lo", 0.0)),
                "hi": float(ci.get("hi", 0.0)),
            }
    return out


def _condition_mean_err(
    summary: dict[tuple[str, int], list[float]],
    condition: str,
    k: int,
) -> tuple[float, float] | None:
    vals = summary.get((condition, k), [])
    if not vals:
        return None
    mean = float(np.mean(vals))
    err = 1.96 * float(np.std(vals)) / np.sqrt(len(vals))
    return mean, err


def _draw_fewshot_adaptation_curves(
    ax,
    *,
    summary: dict[tuple[str, int], list[float]],
    budgets: list[int],
    refs: dict[str, float],
    hybrid_summary: dict[tuple[str, int], list[float]] | None = None,
) -> None:
    """Legacy single-axis line plot (kept for callers/tests)."""
    y_lows: list[float] = []
    y_highs: list[float] = []
    for condition in ("frozen", "refit"):
        style = FEWSHOT_STYLES[condition]
        xs, ys, yerr = [], [], []
        for k in budgets:
            me = _condition_mean_err(summary, condition, k)
            if me is None:
                continue
            mean, err = me
            xs.append(k)
            ys.append(mean)
            yerr.append(err)
            y_lows.append(mean - err)
            y_highs.append(mean + err)
        ax.errorbar(
            xs,
            ys,
            yerr=yerr,
            color=style["color"],
            marker=style["marker"],
            label=style["label"],
            capsize=3,
            linewidth=1.8,
            markersize=6,
            markeredgecolor="white",
            markeredgewidth=0.6,
            zorder=3,
        )

    if hybrid_summary:
        for condition in ("beams_only", "scale_only"):
            style = FEWSHOT_STYLES[condition]
            xs, ys, yerr = [], [], []
            for k in (8, 32):
                me = _condition_mean_err(hybrid_summary, condition, k)
                if me is None:
                    continue
                mean, err = me
                xs.append(k)
                ys.append(mean)
                yerr.append(err)
                y_lows.append(mean - err)
                y_highs.append(mean + err)
            if not xs:
                continue
            ax.errorbar(
                xs,
                ys,
                yerr=yerr,
                color=style["color"],
                marker=style["marker"],
                label=style["label"],
                capsize=3,
                linewidth=0,
                elinewidth=1.2,
                markersize=7,
                markeredgecolor="white",
                markeredgewidth=0.6,
                linestyle="none",
                zorder=4,
            )

    ref_vals: list[float] = []
    for key, ls, color in (("A", ":", "#666666"), ("E", ":", "#666666"), ("nmse1", "--", "#888888")):
        value = refs.get(key)
        if value is None:
            continue
        ref_vals.append(float(value))
        ax.axhline(value, linestyle=ls, linewidth=0.9, color=color, zorder=1)

    _set_log2_xticks(ax, budgets, xmax_factor=1.30)
    ax.set_xlabel("Number of E4 adaptation users, $k$")
    ax.set_ylabel("E4 test transform-domain NMSE")
    ax.set_title("Few-shot E4 adaptation ($r$=128; budgets to $k$=1372)")
    _legend_left(ax)
    _style_axes(ax, grid_axis="both")

    ymin = min(y_lows + ref_vals)
    ymax = max(y_highs + ref_vals)
    pad = 0.10 * (ymax - ymin)
    ax.set_ylim(max(0.0, ymin - pad), ymax + pad)


def _draw_fewshot_grouped_panel(
    ax,
    *,
    summary: dict[tuple[str, int], list[float]],
    budgets: list[int],
    refs: dict[str, float],
    hybrid_summary: dict[tuple[str, int], list[float]] | None = None,
) -> list:
    """Grouped bars; returns legend handles (no in-axes legend — avoids overlap)."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    x = np.arange(len(budgets), dtype=float)
    width = 0.36
    frozen_y, frozen_e, refit_y, refit_e = [], [], [], []
    for k in budgets:
        fm = _condition_mean_err(summary, "frozen", k)
        rm = _condition_mean_err(summary, "refit", k)
        frozen_y.append(fm[0] if fm else np.nan)
        frozen_e.append(fm[1] if fm else 0.0)
        refit_y.append(rm[0] if rm else np.nan)
        refit_e.append(rm[1] if rm else 0.0)

    ax.bar(
        x - width / 2,
        frozen_y,
        width,
        yerr=frozen_e,
        color=FEWSHOT_STYLES["frozen"]["color"],
        edgecolor="white",
        linewidth=0.5,
        capsize=2.0,
        error_kw={"elinewidth": 0.8, "ecolor": "#333333"},
        zorder=3,
    )
    ax.bar(
        x + width / 2,
        refit_y,
        width,
        yerr=refit_e,
        color=FEWSHOT_STYLES["refit"]["color"],
        edgecolor="white",
        linewidth=0.5,
        capsize=2.0,
        error_kw={"elinewidth": 0.8, "ecolor": "#333333"},
        zorder=3,
    )

    handles: list = [
        Patch(facecolor=FEWSHOT_STYLES["frozen"]["color"], edgecolor="white", label="Frozen"),
        Patch(facecolor=FEWSHOT_STYLES["refit"]["color"], edgecolor="white", label="Refit"),
    ]

    if hybrid_summary:
        for condition, x_off in (("beams_only", -0.18), ("scale_only", 0.18)):
            style = FEWSHOT_STYLES[condition]
            xs, ys = [], []
            for k in (8, 32):
                if k not in budgets:
                    continue
                me = _condition_mean_err(hybrid_summary, condition, k)
                if me is None:
                    continue
                xs.append(budgets.index(k) + x_off)
                ys.append(me[0])
            if not xs:
                continue
            ax.scatter(
                xs,
                ys,
                s=28,
                marker=style["marker"],
                color=style["color"],
                edgecolors="white",
                linewidths=0.5,
                zorder=5,
            )
            handles.append(
                Line2D(
                    [0],
                    [0],
                    linestyle="none",
                    marker=style["marker"],
                    color=style["color"],
                    markersize=5,
                    label=style["label"],
                )
            )

    for key, label in (("A", "Cell A"), ("E", "Cell E")):
        value = refs.get(key)
        if value is None:
            continue
        ax.axhline(value, linestyle=":", linewidth=0.9, color="#666666", zorder=1)
        handles.append(
            Line2D([0], [0], linestyle=":", color="#666666", linewidth=0.9, label=label)
        )

    ax.set_xticks(x)
    ax.set_xticklabels([str(k) for k in budgets])
    ax.set_ylabel("Transform NMSE")
    ax.set_title("(a) Absolute NMSE", loc="center")
    ymax = max(y for y in (frozen_y + refit_y) if y == y)
    ax.set_ylim(0.0, ymax * 1.08)
    ax.yaxis.set_label_coords(-0.14, 0.5)
    _style_axes(ax, grid_axis="y")
    return handles


def _draw_fewshot_delta_panel(
    ax,
    *,
    budgets: list[int],
    paired: dict[int, dict[str, float]],
) -> None:
    """Paired episode-blocked Δ (refit − frozen) with 95% CI."""
    xs, deltas, yerr_lo, yerr_hi = [], [], [], []
    for i, k in enumerate(budgets):
        row = paired.get(k)
        if not row:
            continue
        d = row["delta"]
        xs.append(i)
        deltas.append(d)
        yerr_lo.append(d - row["lo"])
        yerr_hi.append(row["hi"] - d)

    if not xs:
        ax.text(0.5, 0.5, "no paired CI", transform=ax.transAxes, ha="center")
        return

    ax.axhline(0.0, color="#444444", linewidth=0.8, zorder=1)
    ax.bar(
        xs,
        deltas,
        width=0.62,
        color="#f4a582",
        edgecolor="#b2182b",
        linewidth=0.6,
        zorder=3,
    )
    ax.errorbar(
        xs,
        deltas,
        yerr=[yerr_lo, yerr_hi],
        fmt="none",
        ecolor="#333333",
        elinewidth=0.9,
        capsize=2.5,
        zorder=4,
    )
    ax.set_xticks(range(len(budgets)))
    ax.set_xticklabels([str(k) for k in budgets])
    ax.set_xlabel("Adaptation users $k$")
    ax.set_ylabel(r"$\Delta$ (refit$-$frozen)")
    ax.set_title(r"(b) Paired gain (95% episode CI)", loc="center")
    ax.tick_params(axis="y", pad=1)
    ax.yaxis.set_label_coords(-0.14, 0.5)
    _style_axes(ax, grid_axis="y")


def plot_fewshot_adaptation_e4(
    report: dict[str, Any],
    out_path: Path,
    *,
    factorial_report: dict[str, Any] | None = None,
    hybrid_report: dict[str, Any] | None = None,
    paired_report: dict[str, Any] | None = None,
    aligned_report: dict[str, Any] | None = None,
    dpi: int = FIG_DPI,
) -> Path:
    """Column-width two-panel few-shot figure (IEEE single-column)."""
    import matplotlib.pyplot as plt

    _configure_matplotlib()
    budgets, summary = _fewshot_rows_summary(report)
    if not any(k[0] == "frozen" for k in summary) or not any(k[0] == "refit" for k in summary):
        raise ValueError("fewshot adaptation report missing frozen/refit data")
    hybrid_summary = None
    if hybrid_report is not None:
        _, hybrid_summary = _fewshot_rows_summary(hybrid_report)
    refs = _fewshot_reference_lines(factorial_report)
    paired = _fewshot_paired_deltas(paired_report, aligned_report)

    fig, (ax0, ax1) = plt.subplots(
        2,
        1,
        figsize=(FIG_W, 4.6),
        gridspec_kw={"height_ratios": [1.25, 1.0], "hspace": 0.32},
    )
    handles = _draw_fewshot_grouped_panel(
        ax0,
        summary=summary,
        budgets=budgets,
        refs=refs,
        hybrid_summary=hybrid_summary,
    )
    _draw_fewshot_delta_panel(ax1, budgets=budgets, paired=paired)
    # Deduplicate legend labels (Cell A/E lines added once each).
    seen: set[str] = set()
    uniq = []
    for h in handles:
        lab = h.get_label()
        if lab in seen or lab.startswith("_"):
            continue
        seen.add(lab)
        uniq.append(h)
    fig.legend(
        uniq,
        [h.get_label() for h in uniq],
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=LEGEND_FONTSIZE,
        bbox_to_anchor=(0.55, -0.02),
        columnspacing=1.2,
        handletextpad=0.35,
    )
    fig.suptitle(
        r"Few-shot E4 adaptation ($r$=128)",
        fontsize=8,
        y=0.995,
    )
    _finalize_figure(fig, left=0.18, right=0.90, top=0.93, bottom=0.16, tight=False)
    return _save_fig(fig, out_path, dpi=dpi, pad_inches=0.03)


def to_latex_fewshot_adaptation_table(
    report: dict[str, Any],
    *,
    label: str = "tab:fewshot",
) -> str:
    stats = _fewshot_adaptation_stats(report)
    ks = sorted(set(stats.get("frozen", {}).keys()) | set(stats.get("refit", {}).keys()))
    if not ks:
        return "% fewshot adaptation table: no data"
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Few-shot adaptation on E4 ($r=128$): transform-domain NMSE over seeds.}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"$k$ & Frozen preprocessing & Refit preprocessing \\",
        r"\midrule",
    ]
    for k in ks:
        f = stats.get("frozen", {}).get(k)
        r = stats.get("refit", {}).get(k)
        fs = f"{f[0]:.4f}$\\pm${f[1]:.4f}" if f else "--"
        rs = f"{r[0]:.4f}$\\pm${r[1]:.4f}" if r else "--"
        lines.append(f"{k} & {fs} & {rs} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


E1_E3 = ("e1_umi", "e2_uma", "e3_rma")


def _rows_by(
    report: dict[str, Any],
    *,
    env: str,
    subset: str = "test",
    loss: str | None = None,
) -> list[dict]:
    rows = [r for r in report.get("rows", []) if r["env"] == env and r["subset"] == subset]
    if loss:
        rows = [r for r in rows if r["loss"] == loss]
    return rows


def _mean_std(rows: list[dict], key: str) -> tuple[float, float]:
    vals = [r[key] for r in rows]
    return float(np.mean(vals)), float(np.std(vals))


def plot_e1_compressibility(
    report: dict[str, Any],
    out_path: Path,
    *,
    dpi: int = FIG_DPI,
) -> Path:
    """E1 test transform NMSE vs rank: PCA, NMSE AE, precoding AE."""
    import matplotlib.pyplot as plt

    _configure_matplotlib()
    rep = report.get("reporting", {})
    pca_block = rep.get("mse_pca_reference_transform_nmse", rep.get("e1_pca_transform_nmse", {}))
    pca = pca_block.get("test", {})
    nmse = rep.get("e1_test_transform_nmse", {}).get("nmse", {})
    prec = rep.get("e1_test_transform_nmse", {}).get("precoding", {})
    ranks = sorted({int(k) for k in pca})
    x = np.array(ranks)
    shades = _shade_palette(3, lo=0.40, hi=0.90)

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.plot(
        x,
        [pca[str(r)] for r in ranks],
        linestyle="--",
        marker="D",
        color=shades[0],
        markersize=5,
        label="MSE-PCA (ref.)",
        zorder=2,
    )
    if nmse:
        ax.errorbar(
            x,
            [nmse[str(r)]["mean"] for r in ranks if str(r) in nmse],
            yerr=[nmse[str(r)]["std"] for r in ranks if str(r) in nmse],
            fmt="o-",
            color=shades[2],
            capsize=3,
            markeredgecolor="white",
            markeredgewidth=0.6,
            label=_loss_style("nmse")["label"],
            zorder=3,
        )
    if prec:
        pr = [r for r in ranks if str(r) in prec]
        ax.errorbar(
            pr,
            [prec[str(r)]["mean"] for r in pr],
            yerr=[prec[str(r)]["std"] for r in pr],
            fmt="s--",
            color=shades[1],
            capsize=3,
            markeredgecolor="white",
            markeredgewidth=0.6,
            label=_loss_style("precoding")["label"],
            zorder=3,
        )
    ax.set_xlabel("Latent rank $r$")
    ax.set_ylabel("Transform-domain NMSE (E1 test)")
    ax.set_title("E1 compressibility (held-out test)")
    ax.set_xticks(ranks)
    _legend_upper_right(ax)
    _style_axes(ax, grid_axis="both")
    _finalize_figure(fig)
    return _save_fig(fig, out_path, dpi=dpi)


def plot_transform_transfer(
    report: dict[str, Any],
    out_path: Path,
    *,
    r: int = 128,
    loss: str = "nmse",
    dpi: int = FIG_DPI,
) -> Path:
    import matplotlib.pyplot as plt

    _configure_matplotlib()
    envs = [e for e in ENV_ORDER if e != "e4_deepmimo"]
    means, errs = [], []
    for env in envs:
        sub = [x for x in _rows_by(report, env=env) if x["loss"] == loss and x["r"] == r]
        if sub:
            m, s = _mean_std(sub, "transform_nmse")
            means.append(m)
            errs.append(s)
        else:
            means.append(np.nan)
            errs.append(0.0)
    x = np.arange(len(envs))
    shades = _shade_palette(len(envs), lo=0.42, hi=0.94)
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.bar(
        x,
        means,
        yerr=errs,
        color=shades,
        edgecolor="white",
        linewidth=0.7,
        capsize=3,
        zorder=3,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([ENV_LABELS[e] for e in envs], rotation=12, ha="right")
    ax.set_ylabel("Transform-domain NMSE")
    ax.set_title(f"Zero-shot transfer ($r$={r})")
    _style_axes(ax)
    _finalize_figure(fig)
    return _save_fig(fig, out_path, dpi=dpi)


def plot_se_from_full_grid(
    report: dict[str, Any],
    out_path: Path,
    *,
    r: int = 128,
    precoder: str = "zf",
    dpi: int = FIG_DPI,
) -> Path:
    import matplotlib.pyplot as plt

    _configure_matplotlib()
    key = f"{precoder}_loss_pct"
    envs = E1_E3
    x = np.arange(len(envs))
    width = 0.36
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    for i, loss in enumerate(("nmse", "precoding")):
        style = _loss_style(loss)
        means, errs = [], []
        for env in envs:
            sub = [row for row in _rows_by(report, env=env) if row["loss"] == loss and row["r"] == r]
            if sub:
                m, s = _mean_std(sub, key)
                means.append(m)
                errs.append(s)
            else:
                means.append(np.nan)
                errs.append(0.0)
        ax.bar(
            x + (i - 0.5) * width,
            means,
            width,
            yerr=errs,
            color=style["color"],
            label=style["label"],
            **_bar_style(),
        )
    ax.set_xticks(x)
    ax.set_xticklabels([ENV_LABELS[e] for e in envs])
    ax.set_ylabel(f"{precoder.upper()} SE loss (%)")
    ax.set_title(f"Grouped SE loss ($r$={r})")
    _legend_upper_right(ax)
    _style_axes(ax)
    _finalize_figure(fig)
    return _save_fig(fig, out_path, dpi=dpi)


def to_latex_compressibility_table(report: dict[str, Any]) -> str:
    rep = report.get("reporting", {})
    pca_block = rep.get("mse_pca_reference_transform_nmse", rep.get("e1_pca_transform_nmse", {}))
    pca = pca_block.get("test", {})
    nmse = rep.get("e1_test_transform_nmse", {}).get("nmse", {})
    prec = rep.get("e1_test_transform_nmse", {}).get("precoding", {})
    ranks = sorted({int(k) for k in pca})
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{E1 held-out test transform-domain NMSE vs.\ rank (MSE-PCA reference vs.\ autoencoder).}",
        r"\label{tab:compressibility}",
        r"\begin{tabular}{rccc}",
        r"\toprule",
        r"$r$ & MSE-PCA ref.\ & NMSE AE & Prec.\ AE \\",
        r"\midrule",
    ]
    for r in ranks:
        rs = str(r)
        nm = nmse.get(rs, {})
        pr = prec.get(rs, {})
        nm_s = f"{nm['mean']:.4f}$\\pm${nm['std']:.4f}" if nm else "--"
        pr_s = f"{pr['mean']:.4f}$\\pm${pr['std']:.4f}" if pr else "--"
        lines.append(f"{r} & {pca[rs]:.4f} & {nm_s} & {pr_s} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def to_latex_zero_shot_transform_table(
    report: dict[str, Any],
    *,
    factorial_report: dict[str, Any] | None = None,
    r: int = 128,
    loss: str = "nmse",
) -> str:
    """Zero-shot transform NMSE per environment at fixed rank (full-grid source)."""
    envs = [e for e in ENV_ORDER if e != "e4_deepmimo"]
    e4_ci = None
    if factorial_report:
        e4_ci = (
            factorial_report.get("results", {})
            .get("A", {})
            .get("nmse", {})
            .get("bootstrap_95ci")
        )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{Zero-shot transform-domain NMSE ($r$={r}, E1-trained NMSE checkpoints, "
        r"E1 preprocessing namespace). Mean $\pm$ seed std over seeds 42--46; "
        r"E4 bracketed interval: 95\% episode-blocked bootstrap CI over the test set.}",
        r"\label{tab:zero_shot_transform}",
        r"\begin{tabular}{ll}",
        r"\toprule",
        r"Environment & Transform NMSE \\",
        r"\midrule",
    ]
    for env_id in envs:
        sub = [
            row
            for row in _rows_by(report, env=env_id)
            if row["loss"] == loss and row["r"] == r
        ]
        label = ENV_LABELS.get(env_id, env_id)
        if not sub:
            lines.append(f"{label} & -- \\\\")
            continue
        m, s = _mean_std(sub, "transform_nmse")
        nm_s = f"{m:.4f}$\\pm${s:.4f}"
        if env_id == "e4_raymobtime" and e4_ci and e4_ci.get("lo") is not None:
            nm_s = f"{nm_s} [{e4_ci['lo']:.4f}, {e4_ci['hi']:.4f}]"
        lines.append(f"{label} & {nm_s} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def latest_relative_metrics_log(log_dir: Path) -> Path | None:
    candidates = sorted(log_dir.glob("relative_metrics_*.json"))
    return candidates[-1] if candidates else None


def to_latex_negative_controls_table(rel: dict[str, Any]) -> str:
    """Compact negative-control summary at r=128 from relative_metrics JSON."""
    rho_e4 = rel.get("rho_nmse_e4_oracle_test", {}).get("128", {})
    e1 = rel.get("rho_mse_ref_e1_test", {}).get("128", {})
    prec = rel.get("precoding_mechanistic_null", {}).get("128", {})
    gamma = rel.get("gamma_e4_antenna_over_transform", {}).get("r128_nmse", {})

    rho_nmse = rho_e4.get("rho_nmse")
    rho_s = f"{rho_nmse:.3f}" if rho_nmse is not None else "--"
    pi_se = prec.get("pi_se_zf_e1_pp")
    pi_s = f"{pi_se:+.2f} pp" if pi_se is not None else "--"
    nmse_ae = e1.get("nmse_ae")
    prec_ae = e1.get("precoding_ae")
    nmse_s = f"{nmse_ae:.4f}" if nmse_ae is not None else "--"
    prec_s = f"{prec_ae:.4f}" if prec_ae is not None else "--"
    g = gamma.get("gamma")
    g_s = f"{g:.2f}" if g is not None else "--"

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Negative controls at $r\!=\!128$ (E1 test unless noted). "
        r"$\rho_{\mathrm{NMSE}}$: conv.\ AE / linear-NMSE-AE on E4 oracle test; "
        r"$\pi_{\mathrm{SE}}$: ZF SE gain of precoding-trained vs.\ NMSE-trained AE on E1; "
        r"$\gamma$: antenna NMSE / transform NMSE on E4 zero-shot.}",
        r"\label{tab:negative_controls}",
        r"\small",
        r"\begin{tabular}{lll}",
        r"\toprule",
        r"Control & Evidence & Conclusion \\",
        r"\midrule",
        rf"Conv.\ vs.\ linear (E4) & $\rho_{{\mathrm{{NMSE}}}}\approx {rho_s}$ & "
        r"Deep residual inert \\",
        rf"Precoding-aware loss (E1) & NMSE {nmse_s} vs.\ {prec_s}; "
        rf"$\pi_{{\mathrm{{SE}}}}\approx {pi_s}$ & Null / negative \\",
        rf"Antenna vs.\ transform (E4) & $\gamma\approx {g_s}$ & Diagnostic only \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def latest_factorial_log(log_dir: Path, r: int = 128) -> Path | None:
    latest = log_dir / f"e4_v2_factorial_transfer_r{r}_latest.json"
    if latest.exists():
        return latest
    candidates = sorted(log_dir.glob(f"e4_v2_factorial_transfer_r{r}_*.json"))
    return candidates[-1] if candidates else None


def _fit_short(fit_id: str) -> str:
    return {
        "e1_umi": "E1",
        "e4_raymobtime": "E4",
        "e4_beams_e1_scale": "E4b/E1s",
    }.get(fit_id, fit_id)


def plot_factorial_transfer(
    report: dict[str, Any],
    out_path: Path,
    *,
    r: int = 128,
    dpi: int = FIG_DPI,
) -> Path:
    import matplotlib.pyplot as plt

    _configure_matplotlib()
    results = report.get("results", {})
    keys = [k for k in CELL_ORDER if k in results]
    means = [results[k]["nmse"]["mean"] for k in keys]
    yerr_lo, yerr_hi = [], []
    for k, m in zip(keys, means):
        err = _bar_yerr(m, results[k])
        if err:
            yerr_lo.append(err[0])
            yerr_hi.append(err[1])
        else:
            yerr_lo.append(0.0)
            yerr_hi.append(0.0)

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H + 0.3))
    x = np.arange(len(keys))
    colors = [_factorial_color(k) for k in keys]
    ax.bar(
        x,
        means,
        yerr=[yerr_lo, yerr_hi],
        color=colors,
        edgecolor="white",
        linewidth=0.8,
        width=0.62,
        capsize=3,
        zorder=3,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([f"Cell {k}" for k in keys])
    ax.set_ylabel("Transform-domain NMSE")
    ax.set_title(f"E4 factorial transfer ($r$={r}, test)")
    ymax = max(means) + max(yerr_hi) + 0.06
    ax.set_ylim(0, ymax)
    for i, (m, k) in enumerate(zip(means, keys)):
        ax.text(
            i,
            m + yerr_hi[i] + 0.015,
            f"{m:.3f}",
            ha="center",
            va="bottom",
            fontsize=ANNOT_FONTSIZE,
            color="#333333",
        )
    legend_labels = [f"{k}: {CELL_LABELS_PAPER.get(k, k)}" for k in keys]
    ax.legend(
        [plt.Rectangle((0, 0), 1, 1, fc=c) for c in colors],
        legend_labels,
        frameon=False,
        loc="upper right",
        ncol=1,
    )
    _style_axes(ax)
    _finalize_figure(fig)
    return _save_fig(fig, out_path, dpi=dpi)


def to_latex_factorial_table(report: dict[str, Any]) -> str:
    results = report.get("results", {})
    defs = report.get("cell_definitions", {})
    r = report.get("protocol", {}).get("r", 128)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{E4 factorial transfer (transform NMSE, $r$={r}, manifest test pool). "
        r"Cell C: target preprocessing + source weights. "
        r"Bracketed intervals: 95\% episode-blocked bootstrap CI when available.}",
        r"\label{tab:factorial_transfer}",
        r"\begin{tabular}{clllll}",
        r"\toprule",
        r"Cell & Setting & Beam & Scale & Weights & NMSE \\",
        r"\midrule",
    ]
    for key in CELL_ORDER:
        if key not in results:
            continue
        d = defs.get(key, results[key])
        row = results[key]
        nm = row["nmse"]["mean"]
        std = row["nmse"].get("std", 0.0)
        n = row["nmse"].get("n", 1)
        nm_s = f"{nm:.4f}$\\pm${std:.4f}" if n > 1 else f"{nm:.4f}"
        ci = row.get("nmse", {}).get("bootstrap_95ci")
        if ci and ci.get("lo") is not None:
            nm_s = f"{nm:.4f} [{ci['lo']:.4f}, {ci['hi']:.4f}]"
        setting = CELL_LABELS_PAPER.get(key, d.get("label", ""))
        lines.append(
            f"{key} & {setting} & {_fit_short(d['beam_fit'])} & {_fit_short(d['scale_fit'])} & "
            f"{_fit_short(d['weight_fit'])} & {nm_s} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def _gap_closed_pct(gap_analysis: dict[str, Any] | None, cell: str) -> float:
    if not gap_analysis:
        return float("nan")
    frac = gap_analysis.get("cells", {}).get(cell, {}).get("fraction_of_total_gap")
    return float(100.0 * frac) if frac is not None else float("nan")


def plot_factorial_nmse_by_rank(
    multi: dict[str, Any],
    out_path: Path,
    *,
    dpi: int = FIG_DPI,
) -> Path:
    import matplotlib.pyplot as plt

    _configure_matplotlib()
    ranks = multi.get("ranks", [])
    by_rank = multi.get("by_rank", {})
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    markers = {"A": "o", "B": "s", "C": "^", "D": "D", "E": "P"}
    for cell in CELL_ORDER:
        means = []
        for r in ranks:
            res = by_rank.get(str(r), {}).get("results", {}).get(cell)
            means.append(res["nmse"]["mean"] if res else np.nan)
        ax.plot(
            ranks,
            means,
            marker=markers.get(cell, "o"),
            color=_factorial_color(cell),
            label=f"Cell {cell}",
            markeredgecolor="white",
            markeredgewidth=0.7,
            zorder=3,
        )
    ax.set_xlabel("Latent rank $r$")
    ax.set_ylabel("Transform-domain NMSE (E4 test)")
    ax.set_title("Factorial NMSE across ranks")
    ax.set_xticks(ranks)
    _legend_below(ax, ncol=5, y=-0.18)
    _style_axes(ax, grid_axis="both")
    _finalize_figure(fig, bottom=0.22)
    return _save_fig(fig, out_path, dpi=dpi)


def plot_factorial_gap_closed_by_rank(
    multi: dict[str, Any],
    out_path: Path,
    *,
    dpi: int = FIG_DPI,
) -> Path:
    import matplotlib.pyplot as plt

    _configure_matplotlib()
    ranks = multi.get("ranks", [])
    by_rank = multi.get("by_rank", {})
    cells = ("B", "C", "D", "E")
    shades = _shade_palette(4, lo=0.45, hi=0.94)
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    x = np.arange(len(ranks))
    width = 0.18
    for i, cell in enumerate(cells):
        vals = [
            _gap_closed_pct(by_rank.get(str(r), {}).get("gap_analysis"), cell) for r in ranks
        ]
        ax.bar(
            x + (i - 1.5) * width,
            vals,
            width,
            color=shades[i],
            edgecolor="white",
            linewidth=0.6,
            label=f"Cell {cell}",
            zorder=3,
        )
    ax.axhline(0.0, color="#555555", linewidth=0.9, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels([str(r) for r in ranks])
    ax.set_xlabel("Latent rank $r$")
    ax.set_ylabel("% of A$\\rightarrow$E gap closed")
    ax.set_title("Gap closed by factorial cell")
    _legend_below(ax, ncol=4, y=-0.16)
    _style_axes(ax)
    _finalize_figure(fig, bottom=0.20)
    return _save_fig(fig, out_path, dpi=dpi)


def plot_factorial_per_user_cdf(
    report: dict[str, Any],
    out_path: Path,
    *,
    cells: tuple[str, ...] = ("A", "F", "C", "D", "E"),
    dpi: int = FIG_DPI,
) -> Path | None:
    import matplotlib.pyplot as plt

    _configure_matplotlib()
    results = report.get("results", {})
    if not any("per_user_nmse" in results.get(c, {}) for c in cells):
        return None
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H + 0.35))
    linestyles = {"A": "-", "F": (0, (3, 1, 1, 1)), "C": "--", "D": "-.", "E": ":"}
    short = {
        "A": "zero-shot",
        "F": "scale-only",
        "C": "target prep.",
        "D": "weight-only",
        "E": "matched ref.",
    }
    n_plotted = 0
    xmax_candidates: list[float] = []
    for cell in cells:
        row = results.get(cell, {})
        pu = row.get("per_user_nmse")
        if not pu:
            continue
        vals = np.sort(np.asarray(pu, dtype=np.float64))
        cdf = np.arange(1, len(vals) + 1) / len(vals)
        ax.plot(
            vals,
            cdf,
            color=_factorial_color(cell),
            linestyle=linestyles.get(cell, "-"),
            linewidth=1.5,
            label=f"{cell}: {short.get(cell, CELL_LABELS_PAPER.get(cell, cell))}",
            zorder=3,
        )
        n_plotted = len(vals)
        xmax_candidates.append(float(np.quantile(vals, 0.99)))
    ax.set_xlabel("Per-user transform NMSE")
    ax.set_ylabel("CDF")
    r = report.get("protocol", {}).get("r", 128)
    n_users = report.get("protocol", {}).get("num_test_users", n_plotted or "?")
    ax.set_title(f"Per-user NMSE CDF ($r$={r}; {n_users} users / 8 ep.)", loc="center")
    if xmax_candidates:
        ax.set_xlim(0.0, max(xmax_candidates) * 1.05)
    # Inside-axes legend in empty upper-right region (avoids column overlap).
    ax.legend(
        frameon=True,
        fancybox=False,
        edgecolor="#cccccc",
        framealpha=0.92,
        loc="lower right",
        fontsize=LEGEND_FONTSIZE,
        borderpad=0.35,
        labelspacing=0.25,
        handlelength=1.6,
    )
    _style_axes(ax, grid_axis="both")
    _finalize_figure(fig, bottom=0.14, left=0.16, right=0.90, top=0.90, tight=False)
    return _save_fig(fig, out_path, dpi=dpi, pad_inches=0.03)


def to_latex_factorial_gap_table(multi: dict[str, Any]) -> str:
    ranks = multi.get("ranks", [])
    by_rank = multi.get("by_rank", {})
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Fraction of zero-shot-to-oracle gap closed by factorial cell (\%).}",
        r"\label{tab:factorial_gap_closed}",
        r"\begin{tabular}{rcccc}",
        r"\toprule",
        r"Rank & B & C & D & E \\",
        r"\midrule",
    ]
    for r in ranks:
        gap = by_rank.get(str(r), {}).get("gap_analysis")
        cols = []
        for cell in "BCDE":
            pct = _gap_closed_pct(gap, cell)
            cols.append(f"{pct:+.1f}\\%" if not np.isnan(pct) else "--")
        lines.append(f"{r} & {' & '.join(cols)} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def to_latex_factorial_nmse_by_rank(multi: dict[str, Any]) -> str:
    ranks = multi.get("ranks", [])
    by_rank = multi.get("by_rank", {})
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Factorial transform NMSE across ranks (E4 test, mean over seeds).}",
        r"\label{tab:factorial_by_rank}",
        r"\begin{tabular}{rccccc}",
        r"\toprule",
        r"Rank & A & B & C & D & E \\",
        r"\midrule",
    ]
    for r in ranks:
        res = by_rank.get(str(r), {}).get("results", {})
        cols = []
        for cell in CELL_ORDER:
            row = res.get(cell, {})
            m = row.get("nmse", {}).get("mean")
            cols.append(f"{m:.4f}" if m is not None else "--")
        lines.append(f"{r} & {' & '.join(cols)} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def to_latex_scale_diagnostic(rows: list[dict[str, Any]]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Post-scale RMS of normalized transform tensors on E4 test (cells A--C). "
        r"Cell B has nearly the same global RMS as Cell A, so its degradation is not "
        r"explained by gross amplitude inflation; the remaining mismatch is distributional "
        r"rather than a scalar RMS effect.}",
        r"\label{tab:scale_diagnostic}",
        r"\begin{tabular}{clllr}",
        r"\toprule",
        r"Cell & Beam & Scale & train\_rms & post-scale RMS (mean) \\",
        r"\midrule",
    ]
    for row in rows:
        fit_short = _fit_short(row["beam_fit"])
        scale_short = _fit_short(row["scale_fit"])
        pr = row["post_scale_rms"]["mean"]
        lines.append(
            f"{row['cell']} & {fit_short} & {scale_short} & {row['train_rms']:.4f} & {pr:.4f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def build_paper_artifacts(
    root: Path,
    *,
    zero_shot_report: Path | None = None,
    few_shot_report: Path | None = None,
    full_grid_report: Path | None = None,
    factorial_report: Path | None = None,
    fig_dir: Path | None = None,
    paper_dir: Path | None = None,
) -> dict[str, Path]:
    """Generate figures, LaTeX tables, and macros under paper/ and results/figures/."""
    root = Path(root)
    log_dir = root / "results/logs"
    fig_dir = fig_dir or root / "results/figures"
    paper_dir = paper_dir or root / "paper/generated"
    legacy_dir = paper_dir / "legacy"
    paper_dir.mkdir(parents=True, exist_ok=True)
    legacy_dir.mkdir(parents=True, exist_ok=True)

    zs_path = zero_shot_report or latest_eval_log(log_dir, "zero-shot")
    fs_path = few_shot_report
    if fs_path is None:
        fs_candidates = sorted(log_dir.glob("fewshot_adaptation_e4_*.json"))
        fs_path = fs_candidates[-1] if fs_candidates else latest_eval_log(log_dir, "few-shot")
    outputs: dict[str, Path] = {}

    repro = reproducibility_block(root)
    macros = paper_dir / "macros.tex"
    write_macros_tex(macros, repro)
    outputs["macros"] = macros

    if zs_path and zs_path.exists():
        zs = load_eval_report(zs_path)
        repro = reproducibility_block(root, zs)
        write_macros_tex(macros, repro)
        outputs["fig_nmse"] = plot_nmse_transfer(zs, fig_dir / "fig_nmse_transfer.pdf")
        outputs["fig_zf"] = plot_se_loss(zs, fig_dir / "fig_zf_se_loss.pdf", precoder="zf")
        outputs["fig_mrt"] = plot_se_loss(zs, fig_dir / "fig_mrt_se_loss.pdf", precoder="mrt")
        tbl = legacy_dir / "table_zero_shot_antenna_legacy.tex"
        tbl.write_text(to_latex_zero_shot_table(zs))
        outputs["table_zero_shot_legacy"] = tbl

    if fs_path and fs_path.exists():
        fs = load_eval_report(fs_path)
        if fs.get("experiment") == "e4_fewshot_adaptation":
            fac_ref = None
            fac_latest = latest_factorial_log(log_dir, r=128)
            if fac_latest and fac_latest.exists():
                fac_ref = load_eval_report(fac_latest)
            outputs["fig_fewshot_adaptation"] = plot_fewshot_adaptation_e4(
                fs,
                fig_dir / "fig_fewshot_adaptation_e4.pdf",
                factorial_report=fac_ref,
            )
            tbl_fs = paper_dir / "table_fewshot_adaptation.tex"
            tbl_fs.write_text(to_latex_fewshot_adaptation_table(fs))
            outputs["table_fewshot"] = tbl_fs
        else:
            outputs["fig_few_shot"] = plot_few_shot_curves(fs, fig_dir / "fig_few_shot_nmse.pdf")
            tbl = legacy_dir / "table_few_shot_smoke_legacy.tex"
            tbl.write_text(to_latex_few_shot_table(fs))
            outputs["table_few_shot_legacy"] = tbl

    fg_path = full_grid_report
    if fg_path is None:
        candidates = sorted(log_dir.glob("full_grid_eval_*_augmented.json"))
        fg_path = candidates[-1] if candidates else None

    fac_path = factorial_report
    if fac_path is None:
        fac_path = latest_factorial_log(log_dir, r=128)
    fac_data = load_eval_report(fac_path) if fac_path and Path(fac_path).exists() else None

    if fg_path and Path(fg_path).exists():
        fg = load_eval_report(fg_path)
        outputs["fig_compressibility"] = plot_e1_compressibility(
            fg, fig_dir / "fig_e1_compressibility.pdf"
        )
        outputs["fig_transfer_r128"] = plot_transform_transfer(
            fg, fig_dir / "fig_transform_transfer_r128.pdf", r=128, loss="nmse"
        )
        outputs["fig_se_zf_r128"] = plot_se_from_full_grid(
            fg, fig_dir / "fig_se_zf_r128.pdf", r=128, precoder="zf"
        )
        outputs["fig_se_mrt_r128"] = plot_se_from_full_grid(
            fg, fig_dir / "fig_se_mrt_r128.pdf", r=128, precoder="mrt"
        )
        tbl = paper_dir / "table_compressibility.tex"
        tbl.write_text(to_latex_compressibility_table(fg))
        outputs["table_compressibility"] = tbl
        tbl_zs = paper_dir / "table_zero_shot_transform_r128.tex"
        tbl_zs.write_text(
            to_latex_zero_shot_transform_table(fg, factorial_report=fac_data, r=128)
        )
        outputs["table_zero_shot_transform"] = tbl_zs

    if fac_path and Path(fac_path).exists():
        fac = fac_data if fac_data is not None else load_eval_report(fac_path)
        r = int(fac.get("protocol", {}).get("r", 128))
        outputs["fig_factorial_r128"] = plot_factorial_transfer(
            fac, fig_dir / f"fig_factorial_transfer_r{r}.pdf", r=r
        )
        tbl = paper_dir / f"table_factorial_transfer_r{r}.tex"
        tbl.write_text(to_latex_factorial_table(fac))
        outputs["table_factorial"] = tbl
        if fac.get("scale_diagnostic"):
            tbl_sd = paper_dir / "table_factorial_scale_diagnostic.tex"
            tbl_sd.write_text(to_latex_scale_diagnostic(fac["scale_diagnostic"]))
            outputs["table_scale_diagnostic"] = tbl_sd
        cdf = plot_factorial_per_user_cdf(
            fac, fig_dir / f"fig_factorial_per_user_cdf_r{r}.pdf"
        )
        if cdf:
            outputs["fig_factorial_cdf"] = cdf

    multi_path = log_dir / "e4_v2_factorial_transfer_multi_rank_latest.json"
    if multi_path.exists():
        multi = load_eval_report(multi_path)
        outputs["fig_factorial_by_rank"] = plot_factorial_nmse_by_rank(
            multi, fig_dir / "fig_factorial_transfer_by_rank.pdf"
        )
        outputs["fig_factorial_gap_closed"] = plot_factorial_gap_closed_by_rank(
            multi, fig_dir / "fig_factorial_gap_closed_by_rank.pdf"
        )
        tbl = paper_dir / "table_factorial_gap_closed.tex"
        tbl.write_text(to_latex_factorial_gap_table(multi))
        outputs["table_factorial_gap"] = tbl
        tbl2 = paper_dir / "table_factorial_by_rank.tex"
        tbl2.write_text(to_latex_factorial_nmse_by_rank(multi))
        outputs["table_factorial_by_rank"] = tbl2

    rel_path = latest_relative_metrics_log(log_dir)
    if rel_path and rel_path.exists():
        rel = load_eval_report(rel_path)
        tbl_nc = paper_dir / "table_negative_controls.tex"
        tbl_nc.write_text(to_latex_negative_controls_table(rel))
        outputs["table_negative_controls"] = tbl_nc

    return outputs
