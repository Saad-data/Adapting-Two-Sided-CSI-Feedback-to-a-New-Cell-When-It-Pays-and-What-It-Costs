"""Compute literature-aligned relative metrics from augmented full_grid_eval JSON.

Metrics:
  - rho_NMSE = AE / linear-NMSE-AE  (does conv help? primary for deep-vs-linear)
  - rho_MSE_ref = AE / MSE_PCA_NMSE  (vs Frobenius-optimal PCA scored with NMSE; not NMSE floor)
  - TDR = NMSE_env / NMSE_E1       (cross-env transfer degradation)
  - gamma = antenna_NMSE / transform_NMSE  (E4 metric trap)
  - pi_transform, pi_SE            (precoding mechanistic null)
  - user_power_cv                  (predicts rho_MSE_ref vs rho_NMSE divergence)
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from csixenv.eval.compressibility import (  # noqa: E402
    METRIC_DEFINITIONS,
    linear_nmse_baseline_by_r,
    user_power_cv_table,
)

FLAT_DIM = 2 * 32 * 64  # 4096
RS = (32, 64, 128, 256)
E1 = "e1_umi"
E4 = "e4_raymobtime"
ENVS = ("e1_umi", "e2_uma", "e3_rma", "e4_raymobtime")
ENV_SHORT = {"e1_umi": "E1", "e2_uma": "E2", "e3_rma": "E3", "e4_raymobtime": "E4"}


def latest_augmented(root: Path) -> Path:
    cands = sorted(root.glob("full_grid_eval_*_augmented.json"))
    if not cands:
        raise FileNotFoundError("no full_grid_eval_*_augmented.json in results/logs")
    return cands[-1]


def agg(rows: list[dict], key: str) -> dict:
    v = [r[key] for r in rows if r.get(key) is not None]
    return {"mean": float(np.mean(v)), "std": float(np.std(v)), "n": len(v)}


def mean_metric(rows: list[dict], key: str) -> float | None:
    v = [r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(v)) if v else None


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    in_path = Path(sys.argv[1]) if len(sys.argv) > 1 else latest_augmented(root / "results/logs")
    payload = json.loads(in_path.read_text())
    rows = payload["rows"]
    rep = payload.get("reporting", {})
    pca_test = rep.get("mse_pca_reference_transform_nmse", {}).get("test", {})
    if not pca_test:
        pca_test = rep.get("e1_pca_transform_nmse", {}).get("test", {})
    e4_cell = payload.get("e4_four_cell_r128", {})

    out: dict = {
        "source": str(in_path.name),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "subset": "test",
        "flat_dim": FLAT_DIM,
        "compression_ratio": {str(r): FLAT_DIM / r for r in RS},
        "metric_definitions": METRIC_DEFINITIONS,
        "user_power_cv": user_power_cv_table(
            root,
            ENVS,
            "test",
            extra=(("e4_raymobtime", E4),),
        ),
    }

    # --- 1. E1 test: rho_MSE_ref (AE vs MSE-PCA reference) ---
    rho_mse_ref_e1 = {}
    rate_distortion = []
    for r in RS:
        cr = FLAT_DIM / r
        mse_pca = float(pca_test[str(r)])
        nmse_rows = [x for x in rows if x["loss"] == "nmse" and x["r"] == r and x["env"] == E1]
        prec_rows = [x for x in rows if x["loss"] == "precoding" and x["r"] == r and x["env"] == E1]
        nm_m = mean_metric(nmse_rows, "transform_nmse")
        pr_m = mean_metric(prec_rows, "transform_nmse")
        rho_nm_mse = nm_m / mse_pca if nm_m is not None else None
        rho_pr_mse = pr_m / mse_pca if pr_m is not None else None
        rho_mse_ref_e1[str(r)] = {
            "mse_pca_reference_nmse": mse_pca,
            "nmse_ae": nm_m,
            "precoding_ae": pr_m,
            "rho_mse_ref_nmse": rho_nm_mse,
            "rho_mse_ref_precoding": rho_pr_mse,
            "note": "On E1, rho_MSE_ref ≈ rho_NMSE (user-power CV ≈ 0.17); conv is inert.",
        }
        rate_distortion.append(
            {
                "r": r,
                "CR": cr,
                "mse_pca_reference_nmse": mse_pca,
                "nmse_ae": nm_m,
                "precoding_ae": pr_m,
            }
        )
    out["rho_mse_ref_e1_test"] = rho_mse_ref_e1
    out["rho_pca_e1_test"] = rho_mse_ref_e1  # deprecated alias
    out["rate_distortion_e1_test"] = rate_distortion

    # --- 1b. E4 oracle: rho_NMSE (conv / linear-NMSE-AE) ---
    e4_linear = linear_nmse_baseline_by_r(root, E4, "test", E4, RS)
    e4_oracle_logs = sorted((root / "results/logs").glob("e4_v2_full_oracle_*.json"))
    rho_nmse_e4 = {}
    if e4_oracle_logs:
        e4_rep = json.loads(e4_oracle_logs[-1].read_text())
        for r in RS:
            block = e4_rep.get("ae_vs_baselines", {}).get(str(r), {})
            if not block:
                block = e4_rep.get("ae_vs_pca_floor", {}).get(str(r), {})
            conv_m = block.get("conv_ae_test_nmse", block.get("ae_test_nmse", {})).get("mean")
            lin_m = block.get("linear_nmse_ae", e4_linear[r]).get("mean")
            mse_ref = block.get(
                "mse_pca_reference_nmse",
                block.get("pca_test_nmse"),
            )
            rho_nmse_e4[str(r)] = {
                "conv_ae": conv_m,
                "linear_nmse_ae": lin_m,
                "mse_pca_reference_nmse": mse_ref,
                "rho_nmse": conv_m / lin_m if conv_m and lin_m else None,
                "rho_mse_ref": conv_m / mse_ref if conv_m and mse_ref else None,
            }
    else:
        for r in RS:
            lin_m = e4_linear[r]["mean"]
            rho_nmse_e4[str(r)] = {
                "linear_nmse_ae": lin_m,
                "note": "run run_e4_v2_full_oracle_eval.py for conv AE rho_NMSE",
            }
    out["rho_nmse_e4_oracle_test"] = rho_nmse_e4

    # --- 2. TDR vs E1 ---
    tdr = {}
    for loss in ("nmse", "precoding"):
        tdr[loss] = {}
        for r in RS:
            e1_m = mean_metric(
                [x for x in rows if x["loss"] == loss and x["r"] == r and x["env"] == E1],
                "transform_nmse",
            )
            if e1_m is None:
                continue
            tdr[loss][str(r)] = {"e1_nmse": e1_m, "envs": {}}
            for env in ENVS:
                m = mean_metric(
                    [x for x in rows if x["loss"] == loss and x["r"] == r and x["env"] == env],
                    "transform_nmse",
                )
                if m is None:
                    continue
                tdr[loss][str(r)]["envs"][env] = {
                    "nmse": m,
                    "TDR": m / e1_m,
                    "retention_e1_over_env": e1_m / m,
                }
    out["transfer_degradation_ratio"] = tdr

    # --- 3. gamma E4 (antenna / transform) ---
    gamma_e4 = {}
    # r=128 four-cell
    for key, cell in e4_cell.items():
        if key == "pca":
            t, a = cell["transform_nmse"], cell["antenna_nmse"]
        else:
            t = cell["transform_nmse"]["mean"]
            a = cell["antenna_nmse"]["mean"]
        gamma_e4[f"r128_{key}"] = {
            "transform_nmse": t,
            "antenna_nmse": a,
            "gamma": a / t,
            "antenna_minus_transform": a - t,
        }
    # all r from rows (nmse + precoding)
    for loss in ("nmse", "precoding"):
        for r in RS:
            sub = [x for x in rows if x["loss"] == loss and x["r"] == r and x["env"] == E4]
            t_m = mean_metric(sub, "transform_nmse")
            a_m = mean_metric(sub, "antenna_nmse")
            if t_m is not None and a_m is not None:
                gamma_e4[f"r{r}_{loss}"] = {
                    "transform_nmse": t_m,
                    "antenna_nmse": a_m,
                    "gamma": a_m / t_m,
                    "antenna_minus_transform": a_m - t_m,
                }
    out["gamma_e4_antenna_over_transform"] = gamma_e4

    # --- 4. pi_transform vs pi_SE ---
    pi = {}
    for r in RS:
        nm_e1 = mean_metric(
            [x for x in rows if x["loss"] == "nmse" and x["r"] == r and x["env"] == E1],
            "transform_nmse",
        )
        pr_e1 = mean_metric(
            [x for x in rows if x["loss"] == "precoding" and x["r"] == r and x["env"] == E1],
            "transform_nmse",
        )
        pi_tr = 100.0 * (pr_e1 - nm_e1) / nm_e1 if nm_e1 and pr_e1 else None
        se_block = {}
        for env in ("e1_umi", "e2_uma", "e3_rma"):
            zf_n = mean_metric(
                [x for x in rows if x["loss"] == "nmse" and x["r"] == r and x["env"] == env],
                "zf_loss_pct",
            )
            zf_p = mean_metric(
                [x for x in rows if x["loss"] == "precoding" and x["r"] == r and x["env"] == env],
                "zf_loss_pct",
            )
            mrt_n = mean_metric(
                [x for x in rows if x["loss"] == "nmse" and x["r"] == r and x["env"] == env],
                "mrt_loss_pct",
            )
            mrt_p = mean_metric(
                [x for x in rows if x["loss"] == "precoding" and x["r"] == r and x["env"] == env],
                "mrt_loss_pct",
            )
            if zf_n is not None and zf_p is not None:
                se_block[env] = {
                    "zf_nmse": zf_n,
                    "zf_precoding": zf_p,
                    "pi_se_zf_pp": zf_p - zf_n,
                    "mrt_nmse": mrt_n,
                    "mrt_precoding": mrt_p,
                    "pi_se_mrt_pp": (mrt_p - mrt_n) if mrt_n is not None and mrt_p is not None else None,
                }
        pi[str(r)] = {
            "pi_transform_pct": pi_tr,
            "nmse_ae_e1": nm_e1,
            "precoding_ae_e1": pr_e1,
            "se_by_env": se_block,
            "pi_se_zf_e1_pp": se_block.get(E1, {}).get("pi_se_zf_pp"),
        }
    out["precoding_mechanistic_null"] = pi

    out_path = root / "results/logs" / f"relative_metrics_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"wrote {out_path}\n")

    # --- printed tables ---
    print("=" * 72)
    print("0. User-power CV on normalized transform rows (test)")
    print("   High CV -> rho_MSE_ref diverges from rho_NMSE (NMSE vs MSE-PCA trap)")
    print("=" * 72)
    print(f"{'env':<16} {'fit_id':<16} {'CV':>8} {'mean||x||^2':>12}")
    print("-" * 56)
    for row in out["user_power_cv"]["rows"]:
        print(
            f"{row['env_id']:<16} {row['fit_id']:<16} {row['cv']:8.3f} "
            f"{row['mean_sq_norm']:12.1f}"
        )

    print("\n" + "=" * 72)
    print("1. E1 test: rho_MSE_ref = AE / MSE-PCA reference (not NMSE floor)")
    print("   On E1, rho_MSE_ref ≈ 1 ≈ rho_NMSE (low CV; conv inert)")
    print("=" * 72)
    print(f"{'r':>4} {'CR':>6} {'MSE-PCA':>8} {'NMSE AE':>8} {'rho':>8} {'Prec AE':>8} {'rho':>8}")
    print("-" * 72)
    for r in RS:
        cr = FLAT_DIM / r
        e = rho_mse_ref_e1[str(r)]
        print(
            f"{r:4d} {cr:6.0f} {e['mse_pca_reference_nmse']:8.4f} {e['nmse_ae']:8.4f} "
            f"{e['rho_mse_ref_nmse']:8.4f} {e['precoding_ae'] or 0:8.4f} "
            f"{e['rho_mse_ref_precoding'] or 0:8.4f}"
        )

    if rho_nmse_e4:
        print("\n" + "=" * 72)
        print("1b. E4 oracle test: rho_NMSE = conv AE / linear-NMSE-AE (does deep help?)")
        print("=" * 72)
        print(f"{'r':>4} {'conv':>8} {'linear':>8} {'rho_NMSE':>9} {'MSE-PCA':>8} {'rho_MSE':>8}")
        print("-" * 56)
        for r in RS:
            e = rho_nmse_e4.get(str(r), {})
            conv = e.get("conv_ae")
            lin = e.get("linear_nmse_ae")
            mse = e.get("mse_pca_reference_nmse")
            if conv is None:
                continue
            print(
                f"{r:4d} {conv:8.4f} {lin:8.4f} {e.get('rho_nmse') or 0:9.4f} "
                f"{mse or 0:8.4f} {e.get('rho_mse_ref') or 0:8.4f}"
            )

    print("\n" + "=" * 72)
    print("2. TDR = NMSE_env / NMSE_E1  (transform NMSE, test; >1 = worse than E1)")
    print("=" * 72)
    for loss in ("nmse", "precoding"):
        print(f"\n  [{loss}]")
        hdr = f"  {'r':>4}  " + "  ".join(f"{ENV_SHORT[e]:>6}" for e in ENVS)
        print(hdr)
        for r in RS:
            if str(r) not in tdr.get(loss, {}):
                continue
            cells = []
            for env in ENVS:
                v = tdr[loss][str(r)]["envs"].get(env, {}).get("TDR")
                cells.append(f"{v:6.2f}" if v is not None else "     —")
            print(f"  {r:4d}  " + "  ".join(cells))

    print("\n" + "=" * 72)
    print("3. gamma = antenna_NMSE / transform_NMSE  (E4; <<1 = metric trap)")
    print("=" * 72)
    print(f"{'config':<22} {'transform':>10} {'antenna':>10} {'gamma':>8}")
    print("-" * 52)
    for key in sorted(gamma_e4.keys()):
        g = gamma_e4[key]
        print(f"{key:<22} {g['transform_nmse']:10.4f} {g['antenna_nmse']:10.4f} {g['gamma']:8.4f}")

    print("\n" + "=" * 72)
    print("4. pi_transform vs pi_SE  (E1; precoding vs NMSE)")
    print("=" * 72)
    print(f"{'r':>4} {'pi_transform%':>14} {'pi_SE_ZF pp':>12} {'pi_SE_MRT pp':>13}")
    print("-" * 48)
    for r in RS:
        p = pi[str(r)]
        se = p["se_by_env"].get(E1, {})
        print(
            f"{r:4d} {p['pi_transform_pct']:14.2f} "
            f"{se.get('pi_se_zf_pp', 0):12.2f} {se.get('pi_se_mrt_pp', 0):13.2f}"
        )

    print("\n" + "=" * 72)
    print("5. Rate–distortion (E1 test): NMSE vs compression ratio")
    print("=" * 72)
    print(f"{'CR':>6} {'r':>4} {'MSE-PCA':>8} {'NMSE':>8} {'Prec':>8}")
    print("-" * 40)
    for row in rate_distortion:
        print(
            f"{row['CR']:6.0f} {row['r']:4d} {row['mse_pca_reference_nmse']:8.4f} "
            f"{row['nmse_ae']:8.4f} {row['precoding_ae'] or 0:8.4f}"
        )


if __name__ == "__main__":
    main()
