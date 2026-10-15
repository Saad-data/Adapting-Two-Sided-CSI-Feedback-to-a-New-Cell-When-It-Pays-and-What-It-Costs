"""Reviewer experiments. Run review.gate first; this refuses to run on E4
until review_gate_latest.json says PASS (override with --skip-gate).

  --exp main   Paper path: completion_qval, completion_qfull (=min(k,r)),
               target PCA, random-drop ablation; costs with/without n_val;
               user- and episode-weighted paired bootstrap.
  --exp rule   Archived trace spike_rule (not in paper) — writes under archive/.
  --exp noise  Noisy collected channels, SNR in {0, 10, 20} dB (+ clean).
  --exp quant  Broadcast basis quantized at b_w in {4, 6, 8, 12, 16}.

Usage (repo root):
  export PYTHONPATH=src:new_implementation
  python -m review.run_review --exp main --bc 8
  python -m review.run_review --exp noise --bc 8
  python -m review.run_review --exp quant --bc 8
  python -m review.plot_review
Smoke test without data: add --env synthetic --skip-gate --quick
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from review import context as C
from review import methods as M

Q_GRID = [0, 2, 4, 8, 16, 32, 64, 128]
SEEDS = [100, 101, 102, 103, 104]
K_MAIN = [8, 16, 32, 64, 128, 256, 512, 1024, 2027]
B_W = 16
OUT_DIR = C.ROOT / "new_implementation/results/logs"
ARCHIVE_LOG = C.ROOT / "new_implementation/archive/logs"


def _extras():
    """Lazy import of archived off-paper methods (trace spike_rule, etc.)."""
    from archive.review_extensions import extras as E
    return E


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _check_gate(args):
    if args.skip_gate or args.env == "synthetic":
        return
    g = OUT_DIR / "review_gate_latest.json"
    if not g.exists() or not json.loads(g.read_text()).get("PASS"):
        raise SystemExit("Gate has not passed. Run: python -m review.gate")


def _seeds_for(k, n_pool, seeds):
    return seeds[:1] if k >= n_pool else seeds        # full pool: one subset


def _eval(ctx, V=None, E=None, G=None):
    tr = M.eps_tr_basis(ctx.X_test, V) if V is not None else M.eps_tr_codec(ctx.X_test, E, G)
    return tr, M.eps_ant(tr, ctx.rho_test)


def _collect(ctx, pos, b_c):
    Xc = M.quantize_rows(ctx.X_pool[pos], b_c)
    Xv = M.quantize_rows(ctx.X_val, b_c) if len(ctx.X_val) else ctx.X_val
    return M.unit_rows(Xc), (M.unit_rows(Xv) if len(Xv) else Xv)


# =================================================================== main


def run_main(ctx, args):
    """Paper methods only: q_val, qfull=min(k,r), target PCA, random-drop ablation."""
    D, r, nval = ctx.D, ctx.r, len(ctx.X_val)
    b_c = args.bc
    trA, antA = _eval(ctx, V=ctx.Vs)
    per_user = {"A": antA.astype(np.float32)}
    rows = []
    for k in [k for k in args.k if k <= len(ctx.X_pool)]:
        for seed in _seeds_for(k, len(ctx.X_pool), args.seeds):
            t0 = time.time()
            pos = C.draw_subset(ctx, k, seed)
            Xc, Xv = _collect(ctx, pos, b_c)
            kk = len(pos)
            res = {}

            def put(name, ant, tr, cost_kw, extra=None, n_val_charge=None):
                per_user[f"{name}|k{k}|s{seed}"] = ant.astype(np.float32)
                nv = nval if n_val_charge is None else n_val_charge
                c = M.cost(**cost_kw, k=kk, D=D, r=r, b_c=b_c or 32, b_w=B_W, n_val=nv)
                res[name] = dict(
                    ant=float(ant.mean()), tr=float(tr.mean()),
                    cost=c, n_val_charged=int(nv), **(extra or {}),
                )

            q_val, curve = M.select_q_val(ctx.Vs, Xc, Xv, Q_GRID) if nval else (None, {})
            q_full = min(kk, r)
            # snap q_full to grid only for fair grid comparison when needed
            q_full_grid = max((q for q in Q_GRID if q <= q_full), default=0)

            if q_val is not None:
                V, _, _ = M.completion_basis(ctx.Vs, Xc, q_val)
                tr, ant = _eval(ctx, V=V)
                put("completion_qval", ant, tr, dict(protocol="completion", q=q_val),
                    dict(q=q_val, val_curve=curve), n_val_charge=nval)

            V, _, _ = M.completion_basis(ctx.Vs, Xc, q_full)
            tr, ant = _eval(ctx, V=V)
            put("completion_qfull", ant, tr, dict(protocol="completion", q=q_full),
                dict(q=q_full, q_grid_snap=q_full_grid), n_val_charge=0)

            V, _, _ = M.completion_basis(ctx.Vs, Xc, q_full, drop="random",
                                         rng=np.random.default_rng(seed))
            tr, ant = _eval(ctx, V=V)
            put("ablation_random_drop", ant, tr, dict(protocol="completion", q=q_full),
                dict(q=q_full), n_val_charge=0)

            V = M.target_pca(Xc, r)
            tr, ant = _eval(ctx, V=V)
            put("target_pca", ant, tr, dict(protocol="target_pca", q=V.shape[1]),
                dict(rank=V.shape[1]), n_val_charge=0)

            rows.append(dict(k=k, k_drawn=kk, subset_seed=seed, methods=res,
                             secs=round(time.time() - t0, 1)))
            print(f"k={k:5d} seed={seed} q_val={q_val} q_full={q_full} "
                  + " ".join(f"{n}={v['ant']:.4f}" for n, v in res.items())
                  + f"  ({rows[-1]['secs']}s)", flush=True)

    summary = _summarize(rows, per_user, ctx)
    return dict(
        eval_type="review_main", created_at=_now(), env=ctx.env, b_c=b_c, b_w=B_W,
        n_val=nval,
        n_val_policy=dict(completion_qval=nval, completion_qfull=0, fine_tuning=nval),
        A=dict(ant=float(antA.mean()), tr=float(trA.mean())),
        weighting_note=(
            "summary deltas report both user_weighted and episode_weighted; "
            "paper Table I uses episode_weighted"
        ),
        rows=rows, summary=summary,
    ), per_user


def _summarize(rows, per_user, ctx):
    """Seed-averaged per-user errors, then paired cluster bootstrap (both weightings)."""
    out = []
    ks = sorted({r["k"] for r in rows})
    methods = sorted({m for r in rows for m in r["methods"]})
    A = per_user["A"].astype(np.float64)
    for k in ks:
        krows = [r for r in rows if r["k"] == k]
        seeds = [r["subset_seed"] for r in krows]
        avg = {}
        for m in methods:
            arr = [per_user.get(f"{m}|k{k}|s{s}") for s in seeds]
            if all(a is not None for a in arr):
                avg[m] = np.mean(arr, 0).astype(np.float64)
        entry = dict(k=k, n_subsets=len(seeds), weighting="both")
        for m, v in avg.items():
            ms = [r["methods"][m] for r in krows]
            bits = []
            for x in ms:
                if "cost" in x:
                    bits.append(x["cost"]["total_bits"])
                elif "cost_no_val" in x:
                    bits.append(x["cost_no_val"]["total_bits"])
            entry[m] = dict(
                ant_mean=float(v.mean()),
                ant_std_over_subsets=float(np.std([x["ant"] for x in ms])),
                mean_total_bits=float(np.mean(bits)) if bits else None,
                n_val_charged=ms[0].get("n_val_charged"),
                delta_vs_A=M.paired_cluster_bootstrap(v - A, ctx.ep_test),
            )
            for key in ("q", "rank"):
                vals = [x[key] for x in ms if x.get(key) is not None]
                if vals:
                    entry[m][f"{key}_values"] = vals
        for base in ("completion_qval", "completion_qfull"):
            if base in avg:
                for m in avg:
                    if m != base:
                        entry[m].setdefault("delta_vs", {})[base] = \
                            M.paired_cluster_bootstrap(avg[m] - avg[base], ctx.ep_test)
        out.append(entry)
    return out


# =================================================================== rule


def run_rule(args):
    """Archived trace-based spike_rule experiment (not in the submitted paper)."""
    E = _extras()
    out = dict(
        eval_type="review_rule_archived",
        created_at=_now(),
        note="Trace spike_rule archived; not a paper selector. See q_site_cap in adapt/.",
        envs={},
    )
    for env in args.envs:
        ctx = C.load(env)
        trA, antA = _eval(ctx, V=ctx.Vs)
        outside = float(trA.mean())
        envres = dict(test_outside_energy=outside,
                      logged_outside=C.LOGGED_OUTSIDE.get(ctx.env), A_ant=float(antA.mean()),
                      rows=[])
        n = len(ctx.X_pool)
        for k in [k for k in args.k if k <= n] + ([n] if n not in args.k else []):
            for seed in _seeds_for(k, n, args.seeds):
                pos = C.draw_subset(ctx, k, seed)
                Xc, Xv = _collect(ctx, pos, args.bc)
                row = dict(k=k, subset_seed=seed)
                for deff in args.deff:
                    q_rule, diag = E.spike_rule(Xc, ctx.Vs, Q_GRID, deff=deff)
                    V, _, _ = M.completion_basis(ctx.Vs, Xc, q_rule)
                    row[f"deff={deff}"] = dict(q_rule=q_rule, ant=float(_eval(ctx, V=V)[1].mean()),
                                               **diag)
                if len(Xv):
                    q_val, _ = M.select_q_val(ctx.Vs, Xc, Xv, Q_GRID)
                    V, _, _ = M.completion_basis(ctx.Vs, Xc, q_val)
                    row["q_val"], row["ant_q_val"] = q_val, float(_eval(ctx, V=V)[1].mean())
                best = {q: float(_eval(ctx, V=M.completion_basis(ctx.Vs, Xc, q)[0])[1].mean())
                        for q in M.q_grid_for(len(pos), ctx.r, Q_GRID)}
                row["q_test_oracle"] = min(best, key=lambda q: (best[q], q))
                row["ant_by_q"] = best
                envres["rows"].append(row)
                print(env, k, seed, {d: row[f"deff={d}"]["q_rule"] for d in args.deff},
                      "q_val", row.get("q_val"), "q_oracle", row["q_test_oracle"],
                      "spikes", row[f"deff={args.deff[0]}"]["n_spikes"], flush=True)
        for d in args.deff:
            def step(a, b):
                return abs(Q_GRID.index(a) - Q_GRID.index(b))
            ref = [(r[f"deff={d}"]["q_rule"], r.get("q_val", r["q_test_oracle"]))
                   for r in envres["rows"]]
            envres[f"agree_within_one_step_deff={d}"] = float(np.mean([step(a, b) <= 1
                                                                      for a, b in ref]))
        out["envs"][ctx.env] = envres
    return out


# ================================================================== noise


def run_noise(ctx, args):
    """Noisy collection: H_hat = H + N, ||N||^2 = ||H||^2 / SNR per user.

    Collected and held-out channels are noisy; test channels stay clean
    (the evaluated codec is what the cell deploys).
    """
    out = dict(eval_type="review_noise", created_at=_now(), env=ctx.env, rows=[])
    Hval = ctx.H_val()

    def noisy(H, snr_db, rng):
        if snr_db is None:
            return H
        H = np.asarray(H)
        p = (np.abs(H) ** 2).sum(tuple(range(1, H.ndim)), keepdims=True)
        n_el = np.prod(H.shape[1:])
        sd = np.sqrt(p / n_el / 10 ** (snr_db / 10))
        if np.iscomplexobj(H):
            N = (rng.standard_normal(H.shape) + 1j * rng.standard_normal(H.shape)) * sd / np.sqrt(2)
        else:
            N = rng.standard_normal(H.shape) * sd
        return H + N.astype(H.dtype)

    for snr in args.snr:
        for k in [k for k in args.k if k <= len(ctx.X_pool)]:
            for seed in _seeds_for(k, len(ctx.X_pool), args.seeds):
                rng = np.random.default_rng([seed, k, 999 if snr is None else int(snr)])
                pos = C.draw_subset(ctx, k, seed)
                Xc = M.unit_rows(M.quantize_rows(ctx.represent(noisy(ctx.H_pool(pos), snr, rng)), args.bc))
                Xv = M.unit_rows(M.quantize_rows(ctx.represent(noisy(Hval, snr, rng)), args.bc)) \
                    if Hval is not None else np.zeros((0, ctx.D))
                row = dict(snr_db=snr, k=k, subset_seed=seed)
                q_full = min(len(pos), ctx.r)
                qs = dict(qfull=q_full)
                if len(Xv):
                    qs["qval"], _ = M.select_q_val(ctx.Vs, Xc, Xv, Q_GRID)
                for name, q in qs.items():
                    V, _, _ = M.completion_basis(ctx.Vs, Xc, q)
                    row[f"completion_{name}"] = dict(q=q, ant=float(_eval(ctx, V=V)[1].mean()))
                row["target_pca"] = dict(ant=float(_eval(ctx, V=M.target_pca(Xc, ctx.r))[1].mean()))
                out["rows"].append(row)
                print("snr", snr, "k", k, seed,
                      {n: v["ant"] for n, v in row.items() if isinstance(v, dict) and "ant" in v},
                      flush=True)
    return out


# ================================================================== quant


def run_quant(ctx, args):
    out = dict(eval_type="review_quant", created_at=_now(), env=ctx.env, rows=[])
    for k in [k for k in args.k if k <= len(ctx.X_pool)]:
        for seed in _seeds_for(k, len(ctx.X_pool), args.seeds):
            pos = C.draw_subset(ctx, k, seed)
            Xc, Xv = _collect(ctx, pos, args.bc)
            if len(Xv):
                q, _ = M.select_q_val(ctx.Vs, Xc, Xv, Q_GRID)
            else:
                q = max(q for q in Q_GRID if q <= min(len(pos), ctx.r))
            for b_w in args.bw:
                for dec in ("transpose", "reorth"):
                    E, G, oe = M.quantized_codec(ctx.Vs, Xc, q, b_w, dec)
                    ant = _eval(ctx, E=E, G=G)[1]
                    out["rows"].append(dict(
                        k=k, subset_seed=seed, q=q, b_w=b_w, decoder=dec, orth_err=oe,
                        ant=float(ant.mean()),
                        broadcast_bits=M.bits_broadcast(q, ctx.D, b_w or 32, ctx.r)))
            print("quant k", k, seed, "q", q, flush=True)
    return out


# ================================================================== CLI


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", required=True, choices=["main", "rule", "noise", "quant"])
    p.add_argument("--env", default="e4")
    p.add_argument("--envs", nargs="+", default=["e4", "e2", "e3"])
    p.add_argument("--k", nargs="+", type=int, default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--bc", type=int, default=16, help="uplink bits per coefficient; 0 = float")
    p.add_argument("--bw", nargs="+", type=int, default=[4, 6, 8, 12, 16, 0])
    p.add_argument("--snr", nargs="+", default=["0", "10", "20", "clean"])
    p.add_argument("--deff", nargs="+", type=float, default=[1.0])
    p.add_argument("--skip-gate", action="store_true")
    p.add_argument("--quick", action="store_true", help="2 seeds, small k grid")
    a = p.parse_args()
    a.bc = None if a.bc == 0 else a.bc
    a.bw = [None if b == 0 else b for b in a.bw]
    a.snr = [None if s == "clean" else float(s) for s in a.snr]
    defaults = dict(main=K_MAIN, rule=[8, 16, 32, 64, 128, 256, 350, 512],
                    noise=[8, 32, 128, 256], quant=[8, 32, 128])
    a.k = a.k or defaults[a.exp]
    if a.quick:
        a.seeds, a.k = a.seeds[:2], [k for k in a.k if k <= 128][:3]
    _check_gate(a)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ARCHIVE_LOG.mkdir(parents=True, exist_ok=True)
    tag = "" if a.env in ("e4",) or a.exp == "rule" else f"_{a.env}"
    bc_tag = f"_bc{a.bc}" if a.bc is not None else "_bcfloat"

    if a.exp == "rule":
        if a.env == "synthetic":
            a.envs = ["synthetic"]
        res = run_rule(a)
        path = ARCHIVE_LOG / f"review_rule{tag}_latest.json"
    else:
        ctx = C.load(a.env)
        if a.exp == "main":
            res, per_user = run_main(ctx, a)
            np.savez_compressed(OUT_DIR / f"review_main{tag}{bc_tag}_per_user.npz", **per_user,
                                ep_test=ctx.ep_test)
        elif a.exp == "noise":
            res = run_noise(ctx, a)
        else:
            res = run_quant(ctx, a)
        path = OUT_DIR / f"review_{a.exp}{tag}{bc_tag}_latest.json"
        # also refresh unversioned latest for tooling that expects it
        (OUT_DIR / f"review_{a.exp}{tag}_latest.json").write_text(
            json.dumps(res, indent=1, default=float)
        )
    res["args"] = {k: v for k, v in vars(a).items()}
    path.write_text(json.dumps(res, indent=1, default=float))
    print("wrote", path)


if __name__ == "__main__":
    main()
