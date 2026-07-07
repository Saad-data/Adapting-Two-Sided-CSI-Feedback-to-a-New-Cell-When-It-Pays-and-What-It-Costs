"""Grouped SE-loss-% comparison: NMSE vs precoding-aware across r (E1–E3)."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from csixenv.eval.runner import load_checkpoint  # noqa: E402
from csixenv.eval.spectral_efficiency import evaluate_se_grouped  # noqa: E402


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "configs/default.yaml").read_text())
    ev = cfg["eval"]
    nsc = int(cfg["system"]["nsc"])
    sigma2 = float(ev["se_sigma2"])
    G = int(ev["se_group_size"])
    seed = int(ev["se_group_seed"])
    envs = ("e1_umi", "e2_uma", "e3_rma")
    rs = tuple(cfg["model"]["sweep_r"])
    losses = ("nmse", "precoding")

    rows = []
    for loss in losses:
        for r in rs:
            for ckpt in sorted((root / "results/checkpoints").glob(f"{loss}_r{r}_seed*.pt")):
                s = int(ckpt.stem.split("seed")[-1])
                model, _ = load_checkpoint(ckpt, "cpu")
                for env in envs:
                    se = evaluate_se_grouped(
                        root, env, "test", model, nsc, sigma2, G, seed
                    )
                    rows.append(
                        {
                            "loss": loss,
                            "r": r,
                            "seed": s,
                            "env": env,
                            "zf_loss_pct": se["zf"]["se_loss_pct_mean"],
                            "mrt_loss_pct": se["mrt"]["se_loss_pct_mean"],
                            "num_groups": se["num_groups"],
                        }
                    )
                print(f"done {loss} r={r} seed={s}", flush=True)

    out_dir = root / "results/logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = out_dir / f"se_loss_comparison_{stamp}.json"
    out_path.write_text(
        json.dumps(
            {
                "sigma2": sigma2,
                "group_size": G,
                "group_seed": seed,
                "envs": list(envs),
                "rows": rows,
            },
            indent=2,
        )
    )
    print(f"wrote {out_path}")

    print("\n=== SE loss % (mean ± std over seeds) — G=8, sigma2=0.015 ===")
    hdr = f"{'loss':<10} {'r':>4} {'env':<14} {'ZF loss%':>16} {'MRT loss%':>16}"
    print(hdr)
    print("-" * len(hdr))
    for loss in losses:
        for r in rs:
            for env in envs:
                sub = [x for x in rows if x["loss"] == loss and x["r"] == r and x["env"] == env]
                zf = [x["zf_loss_pct"] for x in sub]
                mrt = [x["mrt_loss_pct"] for x in sub]
                print(
                    f"{loss:<10} {r:4d} {env:<14} "
                    f"{np.mean(zf):6.2f} ± {np.std(zf):4.2f}   "
                    f"{np.mean(mrt):6.2f} ± {np.std(mrt):4.2f}"
                )


if __name__ == "__main__":
    main()
