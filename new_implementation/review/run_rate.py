"""Downlink spectral efficiency (ZF) and the random-drop ablation, b_c = 8.

Two additions for the paper:

1. Rate. Table I reports NMSE only. Here each codec's reconstruction feeds a
   multi-user zero-forcing precoder and we report the per-user sum-rate share
   (bit/s/Hz) on the 1,007 E4 test users:
     - users are grouped K_u at a time inside the same test episode (same scene,
       so co-scheduling them is plausible); the grouping is drawn once and is
       identical for every method, so all differences are paired;
     - each user's true channel is scaled to ||H_u||_F^2 = N_t * N_f (path loss
       removed; ZF directions do not depend on the reconstructed gain, so the
       codec's gain feedback does not matter);
     - per subcarrier f: W = pinv(H_hat_f), columns normalized, equal power
       SNR / K_u, unit noise;  SINR_u = p|h_u^T w_u|^2 / (p sum_{j!=u} |h_u^T w_j|^2 + 1);
     - SE_u = mean over subcarriers (stride --sc-stride) of log2(1 + SINR_u).
   Methods: perfect CSI, unadapted codec A, completion q = min(k, r) at each k,
   and optionally fine-tuning W from exported reconstructions (--recon).

2. Random-drop ablation. Completion that drops q random source directions
   instead of the q weakest, NMSE at b_c = 8, n_perm permutations per subset.

Reconstruction to the antenna domain. The representation x = forward(H) is
linear in H up to the per-user scalar s_u:  A vec(H) = s_u * x.  We build A
once by applying forward() to unit inputs (real and imaginary parts), cache it,
and reconstruct H_hat = s_u ||x|| A^T x_hat_unit. Two gates guard this:
  G1  A A^T = I to 1e-4 (the rows are orthonormal; this is what makes the
      paper's identity eps_ant = (1 - rho) + rho eps_tr exact);
  G2  per-user ||H - H_hat||^2 / ||H||^2 from the reconstruction equals the
      identity value for codec A on every test user to 1e-5.
If either fails, the script stops; supply your own inverse with
--inverse module:function, signature f(x_raw [n, D], s_u [n], S) -> H [n, Nt, Nf].

Usage (repo root, PYTHONPATH=src:new_implementation):
  python -m review.run_rate                      # E4, k = 8 32 128 256 1024 2027, SNR 10 20 dB
  python -m review.run_rate --Ku 1                # single-user MRT (ZF with one user), files *_ku1
  python -m review.run_rate --recon w_recon.npz  # keys W_k{k}_s{seed} or W_k{k}_s{seed}_e{init}
Outputs: results/logs/review_rate_latest.json, results/tables/rate.md,
         results/figures/fig_rate_vs_k.pdf, fig_rate_peruser_k8.pdf
"""
from __future__ import annotations

import argparse
import importlib
import json
import time

import numpy as np

from review import context as C
from review import methods as M

K_GRID = [8, 32, 128, 256, 1024, 2027]
SEEDS = [100, 101, 102, 103, 104]


# ------------------------------------------------ antenna-domain synthesis


def build_synthesis(S, shape, cache, chunk=512):
    """Matrix A [D, 2N] with A [Re vec H; Im vec H] = s_u * x. Cached as float32."""
    from csixenv.transforms import forward
    if cache.exists():
        A = np.load(cache)
        print(f"loaded synthesis operator {A.shape} from {cache}", flush=True)
        return A
    Nt, Nf = shape
    N = Nt * Nf
    cols = []
    t0 = time.time()
    for i0 in range(0, 2 * N, chunk):
        idx = np.arange(i0, min(i0 + chunk, 2 * N))
        E = np.zeros((len(idx), N), complex)
        re = idx < N
        E[np.flatnonzero(re), idx[re]] = 1.0
        E[np.flatnonzero(~re), idx[~re] - N] = 1j
        x, s = forward(E.reshape(-1, Nt, Nf), S, C.K_DCT)
        x = np.asarray(x, np.float64).reshape(len(idx), -1)
        cols.append((x * np.asarray(s, np.float64).reshape(-1, 1)).T.astype(np.float32))
        if i0 // chunk % 16 == 0:
            print(f"  synthesis columns {i0 + len(idx)}/{2 * N} ({time.time() - t0:.0f}s)", flush=True)
    A = np.hstack(cols)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, A)
    return A


def make_reconstructor(args, S, shape, cache):
    if args.inverse:
        mod, fn = args.inverse.split(":")
        f = getattr(importlib.import_module(mod), fn)
        return lambda x_raw, s: np.asarray(f(x_raw, s, S))
    A = build_synthesis(S, shape, cache)
    G = A.astype(np.float64) @ A.T.astype(np.float64)
    err = float(np.abs(G - np.eye(len(G))).max())
    print(f"G1  max|A A^T - I| = {err:.2e}", flush=True)
    if err > 1e-4:
        raise SystemExit("G1 failed: forward() is not an orthonormal analysis up to s_u. "
                         "Pass --inverse module:function.")
    Nt, Nf = shape
    N = Nt * Nf

    def rec(x_raw, s, chunk=128):
        out = np.empty((len(x_raw), Nt, Nf), complex)
        for i in range(0, len(x_raw), chunk):
            v = (x_raw[i:i + chunk].astype(np.float32) @ A).astype(np.float64)
            v *= np.asarray(s[i:i + chunk], np.float64).reshape(-1, 1)
            out[i:i + chunk] = (v[:, :N] + 1j * v[:, N:]).reshape(-1, Nt, Nf)
        return out
    return rec


# ----------------------------------------------------------------- ZF rate


def make_groups(ep, Ku, n_draws, seed):
    """List of draws; each draw is an int array [n_groups, Ku] of user indices."""
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_draws):
        gs = []
        for e in np.unique(ep):
            u = rng.permutation(np.flatnonzero(ep == e))
            n = len(u) // Ku * Ku
            gs.append(u[:n].reshape(-1, Ku))
        draws.append(np.vstack(gs))
    return draws


def zf_se(Ht, Hh, snr_db):
    """Ht, Hh: [G, Ku, Nt, F] (true, reconstructed). Returns SE [G, Ku]."""
    G, Ku, Nt, F = Ht.shape
    Hf = np.moveaxis(Ht, 3, 1)                     # [G, F, Ku, Nt]
    Hhf = np.moveaxis(Hh, 3, 1)
    W = np.linalg.pinv(Hhf)                        # [G, F, Nt, Ku]
    W = W / np.maximum(np.linalg.norm(W, axis=2, keepdims=True), 1e-300)
    gains = np.abs(Hf @ W) ** 2                    # [G, F, Ku(rx), Ku(stream)]
    p = 10 ** (snr_db / 10) / Ku
    sig = np.diagonal(gains, axis1=2, axis2=3)
    intf = gains.sum(3) - sig
    sinr = p * sig / (p * intf + 1.0)
    return np.log2(1 + sinr).mean(1)               # [G, Ku]


def se_per_user(H_true, H_hat, draws, snr_db, n_users, batch=64):
    acc = np.zeros(n_users); cnt = np.zeros(n_users)
    for grp in draws:
        for i in range(0, len(grp), batch):
            g = grp[i:i + batch]
            se = zf_se(H_true[g], H_hat[g], snr_db)
            np.add.at(acc, g.ravel(), se.ravel())
            np.add.at(cnt, g.ravel(), 1)
    out = np.full(n_users, np.nan)
    m = cnt > 0
    out[m] = acc[m] / cnt[m]
    return out


# -------------------------------------------------------------------- main


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--k", nargs="+", type=int, default=K_GRID)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--bc", type=int, default=8)
    p.add_argument("--snr", nargs="+", type=float, default=[10.0, 20.0])
    p.add_argument("--Ku", type=int, default=4)
    p.add_argument("--draws", type=int, default=4, help="grouping draws averaged per user")
    p.add_argument("--sc-stride", type=int, default=4)
    p.add_argument("--ant-axis", type=int, default=1, choices=[1, 2],
                   help="axis of H [n, ., .] that holds the BS antennas")
    p.add_argument("--n-perm", type=int, default=10, help="random-drop permutations per subset")
    p.add_argument("--B", type=int, default=2000)
    p.add_argument("--recon", default=None)
    p.add_argument("--inverse", default=None)
    p.add_argument("--skip-gate", action="store_true")
    a = p.parse_args()
    if not a.skip_gate:
        g = C.ROOT / "new_implementation/results/logs/review_gate_latest.json"
        if not g.exists() or not json.loads(g.read_text()).get("PASS"):
            raise SystemExit("Gate has not passed. Run: python -m review.gate")

    from csixenv.transforms import forward
    ctx = C.load("e4")
    S = ctx.meta["S"]
    Hm = np.load(C.ROOT / f"data/raw/{ctx.env}/H.npy", mmap_mode="r")
    H = np.asarray(Hm[ctx.meta["test_ids"]])
    x_raw, s_u = forward(H, S, C.K_DCT)
    x_raw = np.asarray(x_raw, np.float64).reshape(len(H), -1)
    s_u = np.asarray(s_u, np.float64).reshape(-1)
    xn = np.linalg.norm(x_raw, axis=1)
    assert np.allclose(M.unit_rows(x_raw), ctx.X_test, atol=1e-8), "test rows differ from ctx.X_test"
    shape = H.shape[1:]
    rec = make_reconstructor(a, S, shape, C.ROOT / "new_implementation/results/cache/synthesis_e4.npy")

    def antenna(Xhat_unit):
        Hh = rec(Xhat_unit * xn[:, None], s_u)
        return Hh

    h2 = (np.abs(H) ** 2).sum((1, 2))
    antA_id = M.eps_ant(M.eps_tr_basis(ctx.X_test, ctx.Vs), ctx.rho_test)
    proj = lambda V: (ctx.X_test @ V) @ V.T
    HA = antenna(proj(ctx.Vs))
    antA_rec = (np.abs(H - HA) ** 2).sum((1, 2)) / h2
    g2 = float(np.abs(antA_rec - antA_id).max())
    print(f"G2  max per-user |eps_ant(recon) - eps_ant(identity)| = {g2:.2e}  "
          f"(mean A = {antA_rec.mean():.5f}, logged 0.55872)", flush=True)
    if g2 > 1e-5:
        raise SystemExit("G2 failed: reconstruction does not reproduce the identity.")

    # rate setup: antennas on axis 1, strided subcarriers, path loss removed
    Ht = H if a.ant_axis == 1 else np.swapaxes(H, 1, 2)
    Nt, Nf = Ht.shape[1:]
    sl = slice(None, None, a.sc_stride)
    gain = np.sqrt(Nt * Nf / h2)[:, None, None]
    Ht_s = (Ht * gain)[:, :, sl]
    prep = lambda Hh: (Hh if a.ant_axis == 1 else np.swapaxes(Hh, 1, 2))[:, :, sl]
    draws = make_groups(ctx.ep_test, a.Ku, a.draws, seed=2026)
    n = len(H)
    print(f"rate: Nt={Nt} Nf={Nf} stride={a.sc_stride} Ku={a.Ku} groups/draw={len(draws[0])}", flush=True)

    out = dict(eval_type="review_rate", created_at=time.strftime("%Y-%m-%dT%H:%M:%S"), env=ctx.env,
               b_c=a.bc, snr_db=a.snr, Ku=a.Ku, draws=a.draws, sc_stride=a.sc_stride,
               gates=dict(G2_max_abs=g2), rows=[], ablation=[])
    se = {}           # (method, k) -> {snr: per-user SE averaged over subsets}
    nmse = {}

    def add(key, Hprep_list, eps_list):
        """Hprep_list: strided reconstructions (antennas on axis 1), one per subset."""
        nmse[key] = np.mean(eps_list, 0)
        se[key] = {s: np.nanmean([se_per_user(Ht_s, Hp, draws, s, n) for Hp in Hprep_list], 0)
                   for s in a.snr}

    add(("perfect", 0), [prep(H)], [np.zeros(n)])
    add(("A", 0), [prep(HA)], [antA_rec])
    del HA
    W = np.load(a.recon) if a.recon else None
    if W is not None:
        if "test_ids" in W.files:
            assert np.array_equal(np.asarray(W["test_ids"]), np.asarray(ctx.meta["test_ids"])), \
                "W rows are not in ctx.X_test order"
        wk = [x for x in W.files if x.startswith("W_k")]
        mixed = {x.split("_e")[0] for x in wk if "_e" in x} & {x for x in wk if "_e" not in x}
        assert not mixed, f"both ensemble and per-model keys for {sorted(mixed)}; export to a fresh file"
        print(f"W recon: {len(wk)} arrays", flush=True)
    pos_cache = {}
    for k in [k for k in a.k if k <= len(ctx.X_pool)]:
        q = min(k, ctx.r)
        Hs, es, Hw, ew = [], [], [], []
        seeds = a.seeds if k < len(ctx.X_pool) else a.seeds[:1]
        for seed in seeds:
            pos = C.draw_subset(ctx, k, seed)
            pos_cache[(k, seed)] = pos
            Xc = M.unit_rows(M.quantize_rows(ctx.X_pool[pos], a.bc))
            V, _, _ = M.completion_basis(ctx.Vs, Xc, q)
            Hh = antenna(proj(V))
            Hs.append(prep(Hh))
            es.append((np.abs(H - Hh) ** 2).sum((1, 2)) / h2)
            del Hh
            if W is not None:
                # one key per subset (W_k8_s100) or one per model (W_k8_s100_e42, ...):
                # every model counts as its own reconstruction, so SE is averaged over
                # models as Table I averages NMSE, never over an ensemble output
                base = f"W_k{k}_s{seed}"
                for key in [x for x in W.files if x == base or x.startswith(base + "_e")]:
                    Hwh = antenna(np.asarray(W[key], np.float64))
                    Hw.append(prep(Hwh))
                    ew.append((np.abs(H - Hwh) ** 2).sum((1, 2)) / h2)
                    del Hwh
        add(("completion", k), Hs, es)
        if Hw:
            add(("W", k), Hw, ew)
        print(f"k={k} completion NMSE {nmse[('completion', k)].mean():.4f} SE "
              + " ".join(f"{s:g}dB={np.nanmean(se[('completion', k)][s]):.3f}" for s in a.snr)
              + f" | A " + " ".join(f"{np.nanmean(se[('A', 0)][s]):.3f}" for s in a.snr), flush=True)

    # paired rows (episode-weighted like Table I)
    ok = ~np.isnan(se[("A", 0)][a.snr[0]])
    for (meth, k), d in se.items():
        for s in a.snr:
            row = dict(method=meth, k=k, snr_db=s, nmse=float(nmse[(meth, k)].mean()),
                       se=float(np.nanmean(d[s])), users=int(ok.sum()))
            if meth not in ("A", "perfect"):
                for base in ("A", "perfect") + (("W",) if ("W", k) in se and meth != "W" else ()):
                    bk = (base, 0) if base != "W" else ("W", k)
                    b = M.paired_cluster_bootstrap((d[s] - se[bk][s])[ok], ctx.ep_test[ok], B=a.B, seed=k)
                    row[f"dse_vs_{base}"] = b["episode_weighted"]
                    row[f"dse_vs_{base}_ci"] = b["episode_weighted_ci"]
                gap = np.nanmean(se[("perfect", 0)][s] - se[("A", 0)][s])
                row["gap_recovered"] = float((row["se"] - np.nanmean(se[("A", 0)][s])) / gap)
            out["rows"].append(row)

    # random-drop ablation (NMSE, identity shortcut, b_c = 8)
    for k in [k for k in a.k if k < ctx.r]:
        q = min(k, ctx.r)
        weak, rnd = [], []
        for seed in a.seeds:
            pos = pos_cache.get((k, seed), C.draw_subset(ctx, k, seed))
            Xc = M.unit_rows(M.quantize_rows(ctx.X_pool[pos], a.bc))
            weak.append(M.eps_ant(M.eps_tr_basis(ctx.X_test, M.completion_basis(ctx.Vs, Xc, q)[0]),
                                  ctx.rho_test))
            for j in range(a.n_perm):
                V, _, _ = M.completion_basis(ctx.Vs, Xc, q, drop="random",
                                             rng=np.random.default_rng([seed, k, j]))
                rnd.append(M.eps_ant(M.eps_tr_basis(ctx.X_test, V), ctx.rho_test))
        weak, rnd = np.mean(weak, 0), np.stack(rnd)
        b = M.paired_cluster_bootstrap(rnd.mean(0) - weak, ctx.ep_test, B=a.B, seed=k)
        out["ablation"].append(dict(k=k, weakest=float(weak.mean()), random=float(rnd.mean()),
                                    random_range=[float(rnd.mean(1).min()), float(rnd.mean(1).max())],
                                    d_random_minus_weakest=b["episode_weighted"],
                                    ci=b["episode_weighted_ci"]))
        print(f"ablation k={k}: weakest {weak.mean():.4f} random {rnd.mean():.4f} "
              f"[{rnd.mean(1).min():.4f},{rnd.mean(1).max():.4f}]", flush=True)

    logs = C.ROOT / "new_implementation/results/logs"
    tabs = C.ROOT / "new_implementation/results/tables"
    figs = C.ROOT / "new_implementation/results/figures"
    for d in (logs, tabs, figs):
        d.mkdir(parents=True, exist_ok=True)
    tag = "" if a.Ku == 4 else f"_ku{a.Ku}"
    (logs / f"review_rate{tag}_latest.json").write_text(json.dumps(out, indent=1))
    np.savez(logs / f"review_rate{tag}_per_user.npz",
             **{f"se_{m}_k{k}_{s:g}dB": v[s] for (m, k), v in se.items() for s in a.snr},
             **{f"nmse_{m}_k{k}": v for (m, k), v in nmse.items()}, ep=ctx.ep_test)

    f = lambda c: f"[{c[0]:+.3f}, {c[1]:+.3f}]"
    L = [f"# ZF spectral efficiency, E4 ({a.Ku} users/group, equal power, b_c={a.bc})", "",
         "| SNR | method | k | NMSE | SE | ΔSE vs A | ΔSE vs W | ΔSE vs perfect | gap recovered |",
         "|--:|---|--:|--:|--:|---|---|---|--:|"]
    for r in out["rows"]:
        L.append(f"| {r['snr_db']:g} | {r['method']} | {r['k']} | {r['nmse']:.3f} | {r['se']:.3f} | "
                 + (f"{r['dse_vs_A']:+.3f} {f(r['dse_vs_A_ci'])}" if "dse_vs_A" in r else "–") + " | "
                 + (f"{r['dse_vs_W']:+.3f} {f(r['dse_vs_W_ci'])}" if "dse_vs_W" in r else "–") + " | "
                 + (f"{r['dse_vs_perfect']:+.3f}" if "dse_vs_perfect" in r else "–") + " | "
                 + (f"{r['gap_recovered']:.2f}" if "gap_recovered" in r else "–") + " |")
    L += ["", "# Random-drop ablation (antenna NMSE)", "",
          "| k | weakest | random (mean, range over perms×subsets) | Δ random − weakest |", "|--:|--:|---|---|"]
    for r in out["ablation"]:
        L.append(f"| {r['k']} | {r['weakest']:.4f} | {r['random']:.4f} [{r['random_range'][0]:.4f}, "
                 f"{r['random_range'][1]:.4f}] | {r['d_random_minus_weakest']:+.4f} {f(r['ci'])} |")
    (tabs / f"rate{tag}.md").write_text("\n".join(L) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 8})
    fig, axes = plt.subplots(1, len(a.snr), figsize=(3.45 * len(a.snr) / 1.4, 2.2), squeeze=False)
    for ax, s in zip(axes[0], a.snr):
        rs = [r for r in out["rows"] if r["snr_db"] == s]
        ref = {r["method"]: r["se"] for r in rs if r["k"] == 0}
        for meth, col in (("completion", "#7a1f2b"), ("W", "#7f8c8d")):
            pts = sorted((r["k"], r["se"]) for r in rs if r["method"] == meth)
            if pts:
                ax.plot(*zip(*pts), "o-", color=col, ms=3, lw=1, label=meth)
        ax.axhline(ref["A"], color="#2c3e50", ls="--", lw=0.8, label="A")
        ax.axhline(ref["perfect"], color="0.4", ls=":", lw=0.8, label="perfect CSI")
        ax.set_xscale("log", base=2); ax.set_xlabel("collected users $k$")
        ax.set_ylabel("ZF SE per user (bit/s/Hz)"); ax.set_title(f"{s:g} dB", fontsize=7)
    axes[0][0].legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(figs / f"fig_rate_vs_k{tag}.pdf", bbox_inches="tight"); plt.close(fig)

    k0 = min(k for (m, k) in se if m == "completion")
    s0 = a.snr[0]
    dn = nmse[("completion", k0)] - nmse[("A", 0)]
    ds = se[("completion", k0)][s0] - se[("A", 0)][s0]
    fig, ax = plt.subplots(figsize=(3.45, 2.4))
    ax.scatter(dn[ok], ds[ok], s=3, color="#7a1f2b", alpha=0.6)
    ax.axhline(0, color="0.5", lw=0.6); ax.axvline(0, color="0.5", lw=0.6)
    ax.set_xlabel(f"Δ antenna NMSE per user (completion − A, k={k0})")
    ax.set_ylabel(f"Δ ZF SE (bit/s/Hz, {s0:g} dB)")
    fig.savefig(figs / f"fig_rate_peruser_k{k0}{tag}.pdf", bbox_inches="tight"); plt.close(fig)
    print("wrote", logs / f"review_rate{tag}_latest.json", tabs / f"rate{tag}.md")


if __name__ == "__main__":
    main()
