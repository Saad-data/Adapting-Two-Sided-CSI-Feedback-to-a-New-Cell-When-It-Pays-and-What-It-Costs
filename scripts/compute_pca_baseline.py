"""Compute and log PCA baseline NMSE (E1 fit, zero-shot transfer)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from csixenv.baselines.pca import eval_pca_all_r  # noqa: E402


def manifest_sha256(root: Path) -> str:
    path = root / "data/manifests/e1_umi_manifest.json"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--r", nargs="+", type=int, default=None, help="rank values (default: config sweep_r)")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    import yaml

    cfg = yaml.safe_load((root / "configs/default.yaml").read_text())
    r_values = tuple(args.r if args.r else cfg["model"]["sweep_r"])

    report = eval_pca_all_r(root, r_values=r_values)
    report["manifest_sha256"] = manifest_sha256(root)
    report["timestamp"] = datetime.now(timezone.utc).isoformat()

    out_dir = root / "results/logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "pca_baseline.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"wrote {out_path}")

    print("\n=== PCA val NMSE (E1) ===")
    for r in r_values:
        val = report["by_r"][str(r)]["envs"]["e1_umi"]["val"]["nmse_mean"]
        print(f"r={r:3d}: {val:.4f}")

    print("\n=== PCA test NMSE (zero-shot) ===")
    for env in ("e2_uma", "e3_rma", "e4_raymobtime"):
        if env not in report["by_r"][str(r_values[0])]["envs"]:
            continue
        print(env)
        for r in r_values:
            nmse = report["by_r"][str(r)]["envs"][env]["test"]["nmse_mean"]
            print(f"  r={r:3d}: {nmse:.4f}")


if __name__ == "__main__":
    main()
