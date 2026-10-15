#!/usr/bin/env python
"""Site-cap diagnostic robustness: median σ² vs trimmed-mean; E2/E3/E4 class stable?"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "new_implementation"))

from adapt.constants import E1, RANK  # noqa: E402
from adapt.crossover_rule import predict_q_site_cap, residual_eigenvalues  # noqa: E402
from adapt.pools import eligible_collect_pool, load_x_e1, repo_root  # noqa: E402
from adapt.subspace_swap import orthonormal_basis_from_svd  # noqa: E402
from csixenv.baselines.pca import train_rms  # noqa: E402
from csixenv.datasets import CSIDataset  # noqa: E402

TARGETS = ("e2_uma", "e3_rma", "e4_raymobtime")
K_REF = (8, 32, 64, 128, 256)
BULKS = ("median", "trimmed_mean_lower_half")


def classify(q_rule_grid: int, env: str) -> str:
    """Paper-level class: don't-adapt (E2) vs adapt (E3/E4).

    Near-zero q_rule (≤4, one small grid step) counts as don't-adapt;
    q_rule ≥ 64 counts as adapt. Used only for the robustness claim.
    """
    del env  # class is spectrum-driven, not env-labelled
    if q_rule_grid <= 4:
        return "dont_adapt"
    if q_rule_grid >= 64:
        return "adapt"
    return "partial"


def main() -> None:
    root = repo_root()
    rms = train_rms(root, E1)
    x_e1, _, _ = CSIDataset(root, E1, "train", fit_id=E1).numpy()
    V0 = orthonormal_basis_from_svd((x_e1 / rms).astype(np.float64), RANK)

    by_env = {}
    for env in TARGETS:
        collect, _, _ = eligible_collect_pool(root, env)
        X_pool = load_x_e1(root, collect, env=env)
        lam = residual_eigenvalues(V0, X_pool)
        rows = []
        for bulk in BULKS:
            for k in K_REF:
                if k > len(collect):
                    continue
                rule = predict_q_site_cap(V0, X_pool[:k], k=k, lam_ref=lam, bulk=bulk)
                rows.append(
                    {
                        "bulk": bulk,
                        "k": k,
                        "sigma2": rule["sigma2"],
                        "threshold": rule["threshold"],
                        "n_spikes_pool": rule["n_spikes_pool"],
                        "n_spikes_capped": rule["n_spikes_capped"],
                        "q_site_cap": rule["q_site_cap"],
                        "q_site_cap_grid": rule["q_site_cap_grid"],
                        "spectrum": rule["spectrum"],
                        "n_spectrum": rule["n_spectrum"],
                        "class": classify(rule["q_site_cap_grid"], env),
                    }
                )
                print(
                    f"{env} bulk={bulk:28s} k={k:4d}: σ²={rule['sigma2']:.3e} "
                    f"spikes_pool={rule['n_spikes_pool']:4d} capped={rule['n_spikes_capped']:3d} "
                    f"q_site_cap_grid={rule['q_site_cap_grid']}",
                    flush=True,
                )
        # classification at k=128
        classes = {}
        for bulk in BULKS:
            r128 = next(r for r in rows if r["bulk"] == bulk and r["k"] == 128)
            classes[bulk] = classify(r128["q_site_cap_grid"], env)
        by_env[env] = {
            "rows": rows,
            "class_at_k128": classes,
            "class_unchanged": len(set(classes.values())) == 1,
        }

    unchanged = all(by_env[e]["class_unchanged"] for e in TARGETS)
    report = {
        "eval_type": "sigma_robustness",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "bulks": list(BULKS),
        "by_env": by_env,
        "classification_unchanged": unchanged,
        "note": (
            "Primary σ² = median(λ). Robustness σ² = 10%-trimmed mean of the "
            "lower half of the residual spectrum. Pass if E2/E3/E4 class at "
            "k=128 is identical under both estimators."
        ),
    }
    dest = root / "new_implementation/results/logs/sigma_robustness_latest.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2) + "\n")

    md_lines = [
        "# Rule robustness to σ²",
        "",
        report["note"],
        "",
        f"**Classification unchanged:** {unchanged}",
        "",
        "| env | median class (k=128) | trimmed-mean class (k=128) | spikes med→trim @128 |",
        "|-----|---------------------:|---------------------------:|---------------------:|",
    ]
    for env in TARGETS:
        c = by_env[env]["class_at_k128"]
        sm = next(r for r in by_env[env]["rows"] if r["bulk"] == "median" and r["k"] == 128)
        st = next(
            r
            for r in by_env[env]["rows"]
            if r["bulk"] == "trimmed_mean_lower_half" and r["k"] == 128
        )
        md_lines.append(
            f"| {env} | {c['median']} | {c['trimmed_mean_lower_half']} | "
            f"{sm['n_spikes_capped']} → {st['n_spikes_capped']} |"
        )
    md_lines.append("")
    md_path = root / "new_implementation/results/tables/sigma_robustness.md"
    md_path.write_text("\n".join(md_lines) + "\n")
    print(json.dumps({"classification_unchanged": unchanged, "classes": {
        e: by_env[e]["class_at_k128"] for e in TARGETS
    }}, indent=2))
    print(f"wrote {dest.relative_to(root)}")
    print(f"wrote {md_path.relative_to(root)}")


if __name__ == "__main__":
    main()
