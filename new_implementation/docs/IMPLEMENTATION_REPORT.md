# Implementation report (historical + extensions)

> **Paper numbers and framing:** use [`STATUS.md`](STATUS.md) only.
> This report is a deeper narrative. §§10–12 (shrinkage / Ledoit–Wolf) are
> **extensions not in the submitted paper** — code/logs under `../archive/`.
>
> Cleanup 2026-10-15: Stage-1 diagnostic renamed `q_site_cap` / `n_spikes_pool`;
> paper cost claim is `completion_qfull` (`q=min(k,r)`, n_val=0); single
> completion implementation in `adapt/`; single `review/` under `new_implementation/`.

**Status:** Stage-1 frozen 2026-10-04; reviewer suite 2026-10-09; cleanup 2026-10-15  
**Code root:** `new_implementation/`  
**Canonical logs:** `new_implementation/results/logs/` (+ `archive/logs/` for extensions)

---

## 1. Executive summary

A two-sided linear CSI codec trained at a source site (E1 UMi) must be moved to a new cell. The paper studies **cell-level** adaptation: collect `k` target users once, update a shared rank-`r=128` basis, broadcast a compact downlink update amortized over the cell.

Two closed-form updates live in the same protocol:

1. **Source-anchored rank completion** — keep the strongest source directions, replace `q` weakest ones with residual target PCs (discrete, spike-ruled, parameter-free).
2. **Rank-r covariance shrinkage** — top-`r` eigenvectors of `α Σ_s^{(r)} + (1−α) Σ̂_t`, with `α` from held-out data or from **Ledoit–Wolf / Schäfer–Strimmer** on the collected rows alone.

**Headline findings**

| Claim | Evidence |
|-------|----------|
| Geometry: neither source nor target alone | G-bound ≪ A; E4-PCA ≪ G on transform NMSE |
| Completion beats fair W at mid-`k` | Paired Δ vs W at k=128: **−0.120** |
| Cost law exact (not “1/10”) | At b_c=8: swap/W = 0.091 (k=8) → ≈1 (k=128) |
| When to adapt = residual structure, not outside energy | E2: OE=0.627, q*=0; E3: OE=0.395, q*=128 |
| Target PCA alone fails at small `k` | k=8: 0.897 vs completion 0.535 |
| Rank-r shrinkage ≈ completion cost, slightly better NMSE | Δ(lr−comp) @ k=8: **−0.0077** [−0.010, −0.005] |
| LW closes the held-out-α gap | LW-trace @ k=8: **0.527** ≈ held-out shrink; beats q_rule by −0.016 |
| Recommend at small `k` | **Rank-r shrinkage + LW-raw** (also refuses to adapt on E2) |

Contribution for the paper: **geometry + cell protocol + cost law + regime analysis**, with two closed-form updates; completion is the discrete/spike-ruled instance; shrinkage+LW is the small-`k` recommendation.

---

## 2. Problem setting

### 2.1 Two-sided linear CSI codec

Channels are represented as unit-normalized beam–DCT rows `x ∈ ℝ^D`, `D = 4096 = 2 × 32 × 64`. The UE encodes `z = Eᵀ x` and the gNB reconstructs `x̂ = G z`. For an orthonormal basis `V`, both sides use `E = G = V` and the per-user **transform NMSE** is

```text
ε_tr(u) = 1 − ‖Vᵀ x_u‖²
```

Antenna-domain NMSE follows the exact identity (used throughout for speed after gate check):

```text
ε_ant(u) = (1 − ρ_u) + ρ_u · ε_tr(u)
```

where `ρ_u` is the fraction of antenna energy captured by the E1 beam–DCT prep.

### 2.2 Geometric premise (“Neither Side Alone”)

On E4, with the frozen E1 source basis `V_s`:

| Quantity | Transform NMSE |
|----------|---------------:|
| A (source codec, no adapt) | 0.5369 |
| G-bound (ridge decoder, frozen encoder `We = V_sᵀ`) | 0.2942 |
| E4 full-pool PCA at rank 128 | 0.1224 |

Source alone is far from optimal; target PCA needs many users; mid-`k` is the interesting regime. **G** is defined once, in `adapt/geometry.py::g_bound_nmse`:

```text
Z = X_train V
Wd = X_trainᵀ Z (ZᵀZ + λI)⁻¹ ,  λ = 1e-6 · tr(ZᵀZ)/r
NMSE = mean_u ‖x_u − (Vᵀ x_u)ᵀ Wdᵀ‖² / ‖x_u‖²
```

### 2.3 Cell protocol

1. Collect `k` target CSI reports at `b_c` bits/entry (uplink).
2. Optionally use held-out episodes for selecting `q` or `α` (charged in the cost model).
3. Form a new rank-`r` basis by a closed-form update.
4. Broadcast the update at `b_w` bits/entry (downlink); every UE and the gNB share the new codec.
5. Evaluate antenna NMSE on the **included test** set (never used for fitting).

---

## 3. Datasets and splits

### 3.1 Environments

| Env | Role | Notes |
|-----|------|-------|
| **E1** `e1_umi` | Source site | Fit `V_s` (r=128) on included train; also `Σ_s` / `λ_s` for shrinkage |
| **E2** `e2_uma` | Required small-shift target | Same family; flat residual → **don't adapt** |
| **E3** `e3_rma` | Required medium-shift target | Structured residual → **adapt** |
| **E4** `e4_raymobtime` | Main transfer target | Episode-blocked; large structured shift |

Constants (`adapt/constants.py`):

```python
E1 = "e1_umi"
E4 = "e4_raymobtime"
RANK = 128
D = 4096  # 2 * 32 * 64 beam–DCT
INCLUSION_LOG10_H2 = -13.0
N_HOLDOUT_EPISODES = 2
HOLDOUT_SEED = 0
SUBSET_SEEDS = (100, 101, 102, 103, 104)
K_GRID = (8, 16, 32, 64, 128, 256, 512, 1024, 2027)
Q_GRID = (0, 2, 4, 8, 16, 32, 64, 128)
P_ENC = 525_010   # W downlink at b_w=16 → 8_400_160 bit ≈ 8.4 Mbit
```

### 3.2 E4 pool sizes (frozen, gate-asserted)

| Pool | Count | Role |
|------|------:|------|
| Included train | 2115 | Geometry / optional target PCA fit |
| Collectable pool | 2027 | Draw `k` users for adaptation |
| Held-out users | 88 | Episodes {34, 41}; choose `q_val` / `α_val` |
| Included test | 1007 | Reported NMSE; episode bootstrap CIs |

Freeze stamp (`freeze_status_latest.json`): git `2a715dd…`, inclusion `≥ −13` log₁₀‖H‖², full-pool E4 build.

### 3.3 Representation

Parent pipeline `csixenv.transforms.forward` under E1 beam indices `S` and DCT size `K_DCT=64`:

```python
# review/context.py (simplified)
def _forward_unit(H, S, chunk=256):
    from csixenv.transforms import forward
    xs, rhos = [], []
    for i in range(0, len(H), chunk):
        Hc = np.asarray(H[i:i + chunk])
        x, s_u = forward(Hc, S, K_DCT)
        x = x.reshape(len(x), -1).astype(np.float64)
        nx2 = (x ** 2).sum(1)
        h2 = (np.abs(Hc) ** 2).sum((1, 2))
        rhos.append(nx2 * np.asarray(s_u, np.float64).reshape(-1) ** 2
                    / np.maximum(h2, 1e-300))
        xs.append(unit_rows(x))
    return np.vstack(xs), np.concatenate(rhos)
```

**Source fit mode:** default `REVIEW_SOURCE_FIT=raw` — `V_s` from SVD of `x / s_fit` (matches frozen `adapt/` / `cell_swap_latest.json`). Unit-row fit is available as a diagnostic only.

### 3.4 Collection draws

Default: `adapt.pools.draw_collection` (episode-blocked on E4; IID on E2/E3). Subset seeds `{100…104}`. Positions into the collect pool are sorted, which matters for cache keys (see §10.1).

---

## 4. Methods

### 4.1 Source-anchored rank completion

Keep latent size `r = 128`. For swap count `q`:

1. Stack `k` unit rows `X̃ ∈ ℝ^{k×D}`.
2. Source energies `e_j = (1/k) Σ_u (v_jᵀ x̃_u)²`.
3. Drop the `q` directions with smallest `e_j` → kept `V_K`.
4. Residual `R = X̃ − X̃ V_K V_Kᵀ`.
5. Top-`q` right singular vectors of `R` → `Q_q` (re-orthogonalized vs `V_K`).
6. `V′ = [V_K, Q_q]` (still rank `r`; `q = r` ⇒ target PCA on the collection).
7. Choose `q*` by held-out (`q_val`) or spike rule (`q_rule`); `q*=0` means no adaptation.
8. Broadcast `Q_q` (+ slot indices); UEs update encoders; gNB updates decoder locally.

```python
# review/methods.py — completion_basis
def completion_basis(Vs, Xc, q, drop="weakest", rng=None):
    r = Vs.shape[1]
    e = ((Xc @ Vs) ** 2).mean(0)
    if q == 0:
        return Vs.copy(), np.array([], int), e
    if drop == "weakest":
        order = np.argsort(e, kind="stable")
    elif drop == "random":
        order = (rng or np.random.default_rng(0)).permutation(r)
    dropped, keep = order[:q], np.sort(order[q:])
    VK = Vs[:, keep]
    R = Xc - (Xc @ VK) @ VK.T
    Q = top_right_sv(R, q)
    Q = Q - VK @ (VK.T @ Q)
    Q, _ = np.linalg.qr(Q)
    return np.hstack([VK, Q]), dropped, e
```

Mirror in `adapt/subspace_swap.py::fixed_rank_swap` (used by Stage-1 scripts).

### 4.2 Spike / profitable-swap rule (`q_rule`, no held-out)

Residual `R₀ = X_c(I − V_s V_sᵀ)` lives in `D_res = D − r = 3968` dimensions. With `k ≪ D_res`, the sample covariance has ≤ `k` nonzero eigenvalues, so **median bulk is zero**. The rule estimates `σ²` from the **trace** (Kritchman–Nadler style), detects spikes above the BBP edge, and swaps while sample residual energy (Paul overlap) exceeds the weakest source energy:

```text
Σ_{i>s} λ_i ≈ σ² [ (D_res − s) − γ Σ_{i≤s} ℓ_i/(ℓ_i − 1) ],  γ = D_res / k_eff
edge = σ² (1 + √γ)²
gain_i = σ² (ψ²_i (ℓ_i − 1) + 1)
swap while gain_i > e_(i)   (i-th weakest source energy)
```

Implemented in `review/methods.py::spike_rule` / `estimate_bulk` / `mp_debias` / `paul_overlap`.

**Older Stage-1 rule** (scripts 08/11): pool residual, `σ² = median(λ)`, threshold `1+√(D/k)`, `q_rule = min(#spikes, k, r)`. Still the Fig. 5 / writeability story; the profitable-spike rule is what the review suite uses for no-val cost.

### 4.3 Rank-r shrinkage

Replace full source covariance by the codec the UE already holds:

```text
Σ_s^{(r)} = V_s diag(λ_s) V_sᵀ ,   λ_s,j = mean_u (v_jᵀ x_u^{E1})²
V_new = top-r eigenvectors of  α Σ_s^{(r)} + (1−α) X_cᵀ X_c / k
```

Computed exactly in the joint span `Z = [V_s, Q_⊥]`:

```python
# review/run_shrink_lr.py
class LowRankShrinkage:
    def __init__(self, Vs, Xs):
        self.Vs = Vs
        self.lam = ((Xs @ Vs) ** 2).mean(0)

    def prepare(self, Xc):
        P = Xc - (Xc @ self.Vs) @ self.Vs.T
        Qp, Rp = np.linalg.qr(P.T)
        Qp = Qp[:, np.abs(np.diag(Rp)) > 1e-10]
        Z = np.hstack([self.Vs, Qp])
        Cz = Xc @ Z
        St = Cz.T @ Cz / Xc.shape[0]
        Ss = np.zeros_like(St)
        r = self.Vs.shape[1]
        Ss[np.arange(r), np.arange(r)] = self.lam
        return Z, Ss, St, Qp.shape[1]

    def basis(self, prep, a):
        Z, Ss, St, _ = prep
        n, r = Z.shape[1], self.Vs.shape[1]
        _, U = eigh(a * Ss + (1 - a) * St, subset_by_index=[n - r, n - 1])
        return Z @ U[:, ::-1]
```

**Broadcast cost** ≈ completion: `k_⊥ · D · b_w + (r + k_⊥) · r · b_w` (send `Q_⊥` + mixing `M`).

Full shrinkage (`ShrinkageFamily` in `methods.py`) uses the 1400-d E1 source span; same α grid; more expensive broadcast if the full basis moves.

### 4.4 Ledoit–Wolf / Schäfer–Strimmer α (no held-out)

```text
α* = clip( Σ_{ij} Var(s_ij) / ‖S − T‖_F² , 0, 1 )
```

Everything from the `k × k` Gram `G = X_c X_cᵀ` (never a `D × D` matrix):

```python
# review/run_shrink_lw.py
def lw_alpha(Xc, Vs, lam, scaling):
    k = Xc.shape[0]
    G = Xc @ Xc.T
    G2 = G ** 2
    sum_g2 = G2.sum()
    num = (np.sum(np.diag(G) ** 2) - sum_g2 / k) / (k * (k - 1))
    S_f2 = sum_g2 / k ** 2
    P2 = (Xc @ Vs) ** 2
    if scaling == "raw":
        c = 1.0
    elif scaling == "trace":
        c = float(np.trace(G) / k) / float(lam.sum())
    tr_ST = c * float((P2 @ lam).sum() / k)
    T_f2 = c ** 2 * float((lam ** 2).sum())
    den = S_f2 - 2.0 * tr_ST + T_f2
    a = float(np.clip(num / den, 0.0, 1.0)) if den > 0 else 1.0
    return dict(alpha=a, num=float(num), den=float(den), target_scale=c)
```

Two pre-declared scalings: **`raw`** (T as source second moment) and **`trace`** (rescale T to `tr(S)=1`).

### 4.5 Other baselines

| Method | Definition |
|--------|------------|
| **A** | Frozen source `V_s` |
| **W** | Fine-tune encoder/decoder on collected users; adequate epoch budget; 5 E1 seeds; holdout early-stop (epoch 0 eligible) |
| **LoRA-q** | Low-rank adapter, rank-matched to `q_val` (and explicit q∈{64,128} sweep) |
| **Target PCA** | Top `min(k,r)` PCs of `X_c` only |
| **Grassmann geodesic** | Geodesic from `V_s` to target PCA span; fraction `t` by val / oracle |
| **Random-drop ablation** | Completion but drop random source directions instead of weakest |

---

## 5. Cost model

Exact bit accounting (`review/methods.py::cost`, `adapt/cost_ledger.py`):

| Protocol | Uplink | Downlink |
|----------|--------|----------|
| Completion (`q` swaps) | `(k + n_val)·D·b_c` | `q·(D·b_w + ⌈log₂ r⌉)` |
| Rank-r shrinkage | same uplink | `k_⊥·D·b_w + (r+k_⊥)·r·b_w` |
| Full-basis move (full shrink / Grassmann) | same | `r·D·b_w` |
| W fine-tune | `(k + n_val)·D·b_c` | `P_enc·b_w ≈ 8.4 Mbit` |
| Per-UE FT (2501-style) | `P_dec·b_w` / UE | 0 |

Closed form when `k ≤ r` and `q* = k` (index bits omitted):

```text
swap total = k · 4096 · (b_c + b_w)
W total    = k · 4096 · b_c + 8 400 160
```

| k | swap (b_c=8) | W | swap/W |
|--:|-------------:|--:|-------:|
| 8 | 786 432 | 8 662 304 | **0.091** |
| 32 | 3 145 728 | 9 448 736 | 0.333 |
| 128 | 12 582 912 | 12 594 464 | ≈1 |

Prefer **`b_c=8`**: vs 16-bit, ≤1 pp NMSE for half the uplink bits.

---

## 6. Code architecture

```text
new_implementation/
  adapt/                 # Stage-1 package (swap, geometry, cost, rule, pools, LoRA)
  scripts/00…12_*.py     # Frozen conference pipeline
  review/                # Reviewer suite (numpy/scipy; gate → main/rule/noise/quant → plots)
    context.py           # Ctx loader, draw_subset, SOURCE_FIT
    methods.py           # completion, spike_rule, shrinkage, Grassmann, cost, bootstrap
    gate.py              # Must PASS before E4 review runs
    run_review.py        # main / rule / noise / quant
    run_shrink_lr.py     # rank-r vs full shrinkage cost comparison
    run_shrink_lw.py     # Ledoit–Wolf α (E4/E2/E3)
    plot_review.py       # fig_review_*.pdf + review_tables.md
  docs/                  # SPEC, STATUS, WRITEUP, REVIEW_STATUS, this report
  results/{logs,tables,figures}/
```

Also mirrored at repo-root `review/` for `python -m review.*` with `PYTHONPATH=src:new_implementation`.

### 6.1 Evaluation identity

After gate PASS, all review experiments use:

```python
eps_ant = (1.0 - rho) + rho * eps_tr_basis(X_test, V)
```

Gate check vs `deployment.evaluate`: max abs gap ~**1.7×10⁻⁷**.

### 6.2 Paired inference

```python
# user-weighted mean over 1007 test users;
# CI: resample whole test episodes (B=2000)
paired_cluster_bootstrap(d_method - d_baseline, ep_test)
```

Episode-weighted (mean of episode means) is logged alongside — that is what older `paired_delta.md` used and explains Table I mismatches.

---

## 7. Reproducibility pipeline

```bash
export PYTHONPATH=src:new_implementation MPLCONFIGDIR=.mplconfig

# Stage-1 (frozen logs already present)
python new_implementation/scripts/00_freeze_status.py
python new_implementation/scripts/01_run_geometry.py
python new_implementation/scripts/02_run_cell_swap.py
python new_implementation/scripts/03_run_baseline_w.py
# … 04 figures, 05 extras, 06 multi-target, 07 bc sweep,
#    08 spectral rule, 09 e2 grid, 10 paired delta, 11 sigma, 12 freeze

# Reviewer suite
python -m review.gate
python -m review.run_review --exp main --bc 8
python -m review.run_review --exp rule --envs e4 e2 e3
python -m review.run_review --exp noise
python -m review.run_review --exp quant
python -m review.run_shrink_lr
python -m review.run_shrink_lw
python -m review.run_shrink_lw --env e2 --k 32 128 350
python -m review.run_shrink_lw --env e3 --k 32 128 350
python -m review.plot_review
```

### 7.1 Gate (PASS, 2026-10-09)

| Check | Result |
|-------|--------|
| No-adapt transform / antenna | 0.53692 / 0.55872 (tol 1e-5) |
| Identity vs `deployment.evaluate` | max gap 1.65e-7 |
| Completion rows vs `cell_swap_latest.json` | 115 rows; worst ant gap 6.7e-5; q_val match |
| Pool counts | 2115 / 2027 / 88 / 1007 |

---

## 8. Stage-1 results (frozen 2026-10-04)

### 8.1 Success criteria

| # | Criterion | Status |
|---|-----------|--------|
| 1 | `q_val` never worse than A | **Holds** (all CI upper bounds < 0) |
| 2 | Completion ≥ W at `k ≤ 256` | **Holds**; gap → 0 at large k |
| 3 | Cost law | **Exact law** above |
| 4 | `q_rule` near `q_val` | **Holds** within one grid step (Stage-1 median rule) |
| 5 | E2 don't-adapt / E3 adapts | **Holds** |

### 8.2 Paired Δ (E4, antenna NMSE) — freeze table

Δ = completion − baseline (negative ⇒ completion better).

| k | q_val | completion | Δ vs A | Δ vs W | Δ vs LoRA (matched) |
|--:|------:|-----------:|-------:|-------:|--------------------:|
| 8 | 8 | 0.534 | −0.025 [−0.031, −0.019] | −0.028 | −0.022 |
| 16 | 16 | 0.501 | −0.058 | −0.053 | −0.056 |
| 32 | 32 | 0.461 | −0.100 | −0.079 | −0.082 |
| 64 | 64 | 0.397 | −0.161 | −0.129 | −0.115 |
| 128 | 128 | **0.315** | **−0.251** | **−0.120** | **−0.112** |
| 256 | 128 | 0.243 | −0.322 | −0.048 | −0.060 |
| 512 | 128 | 0.209 | −0.359 | −0.012 | −0.018 |
| 1024 | 128 | 0.182 | −0.386 | −0.004 | −0.006 |
| 2027 | 128 | 0.168 | −0.401 | −0.003 | −0.003 |

LoRA rank-128 does **not** close the gap (k=128: LoRA 0.424 vs completion 0.315).

### 8.3 When to adapt (spectral / Fig. 5)

| env | outside energy | spikes @ k=128 | eff. rank | q* | q_rule (grid) |
|-----|---------------:|---------------:|----------:|---:|--------------:|
| E2 | **0.627** | 0 | 185.6 | **0** | 0 |
| E3 | **0.395** | 57 | 73.7 | **128** | 64 |
| E4 | 0.537 | 128 | 71.8 | **128** | 128 |

**Insight:** adapt when the residual is **structured**, not when outside energy is large. E2 at k→350 still does not pay (`q*` mode ≈ 2, Δ CI covers 0).

σ² robustness (median vs 10%-trimmed lower half): E2/E3/E4 **class unchanged** at k=128.

### 8.4 W housekeeping

At k=8, W ≈ A on included test (~0.559). Early-stopping allows epoch 0; under an adequate budget the selected checkpoint often fails to beat the E1 init on included test — i.e. no useful adaptation at tiny `k`.

---

## 9. Reviewer-suite results (b_c=8, b_w=16)

No adaptation: antenna NMSE **A = 0.5587**.

### 9.1 Main table (seed-averaged)

| k | q_val | q_rule | q_full | target PCA | shrink-full val | Grassmann val |
|--:|------:|-------:|-------:|-----------:|----------------:|--------------:|
| 8 | 0.5347 | 0.5428 | 0.5328 | **0.8972** | 0.5269 | 0.5328 |
| 16 | 0.5017 | 0.5241 | 0.5017 | 0.8198 | 0.4945 | 0.5017 |
| 32 | 0.4625 | 0.4930 | 0.4625 | 0.6868 | 0.4474 | 0.4624 |
| 64 | 0.3987 | 0.4352 | 0.3987 | 0.5058 | 0.3833 | 0.3987 |
| 128 | 0.3198 | 0.4103 | 0.3198 | **0.3198** | 0.3196 | 0.3195 |
| 256 | 0.2435 | 0.3715 | 0.2435 | 0.2435 | 0.2433 | 0.2435 |
| 512 | 0.2091 | 0.3502 | 0.2091 | 0.2091 | 0.2085 | 0.2091 |
| 1024 | 0.1826 | 0.3309 | 0.1826 | 0.1826 | — | 0.1826 |
| 2027 | 0.1685 | 0.3170 | 0.1685 | 0.1685 | — | 0.1685 |

**At `k ≥ 128` with `q = 128`, completion is target PCA** — state this in the paper.

### 9.2 Cost claim with `q_rule` (no held-out)

| k | q_rule | ant | rule/W (no val) |
|--:|-------:|----:|----------------:|
| 8 | 4 | 0.543 | **0.061** |
| 32 | 16 | 0.493 | 0.222 |
| 128 | 32 | 0.410 | 0.500 |

Caveat: the profitable-spike rule **under-selects at large k** (`q_rule≈32` while `q_val=128`), so NMSE gaps grow there. The cost win is the **small-k** regime.

### 9.3 Noise (collect+val noisy, test clean)

At 20 dB ≈ clean; at 0 dB, k=256 completion ~0.295 vs clean 0.243 — degrades but still ≪ A.

### 9.4 Basis quantization (`b_w`)

8-bit broadcast with shared deterministic QR re-orthonormalization ≈ float NMSE (k=128: 0.3156 vs 0.3149). `b_w=16` is conservative; 8–12 are safe.

Figures: `fig_review_{bits,noise,quant,rule}.pdf`.

---

## 10. Rank-r shrinkage comparison

### 10.1 Cache bug (fixed)

`ShrinkageFamily` originally keyed its cache on first/last-row checksums. Sorted `draw_collection` subsets can share the same first and last user → **seed 100 and 101 at k=128 both returned `shrink_full = 0.3521434683307119`**.

Fix: hash the full array:

```python
key = (Xc.shape, hashlib.sha1(np.ascontiguousarray(Xc).tobytes()).hexdigest())
```

Rank-r path had no cache — unaffected. After rerun, k=128 `shrink_full` mean **0.3270 → 0.3196** (seeds distinct).

### 10.2 Rank-r vs completion (held-out α / q)

| k | completion | shrink-r (val) | Δ(lr−comp) [95% CI] | bits lr/comp |
|--:|-----------:|---------------:|---------------------|-------------:|
| 8 | 0.5347 | **0.5269** | **−0.0077 [−0.0101, −0.0054]** | 1.11 |
| 16 | 0.5017 | **0.4951** | −0.0065 [−0.0095, −0.0031] | 1.07 |
| 32 | 0.4625 | **0.4526** | −0.0099 [−0.0125, −0.0068] | 1.05 |
| 64 | 0.3987 | **0.3928** | −0.0059 [−0.0082, −0.0039] | 1.04 |
| 128 | 0.3198 | 0.3194 | −0.0004 (CI covers 0) | 1.03 |
| 256 | 0.2435 | 0.2435 | ~0 | 1.47 |

Broadcast cost does **not** separate the methods. Held-out α still did: shrink-r charged 88 val users (~3.95 Mbit → 0.527) vs spike-rule completion (~0.52 Mbit → 0.543). That trade-off is superseded by Ledoit–Wolf (§11).

Seed 103 @ k=8: held-out α=0 → 0.543 (worse than completion 0.531); best α → 0.522 — **α choice matters**; do not post-hoc pick α=0.05.

---

## 11. Ledoit–Wolf results (decides small-k recommendation)

### 11.1 E4

| k | q_rule | q_val | LW-raw | LW-trace | shrink-r val | oracle |
|--:|-------:|------:|-------:|---------:|-------------:|-------:|
| 8 | 0.5428 | 0.5347 | 0.5316 | **0.5272** | 0.5269 | 0.5227 |
| 16 | 0.5241 | 0.5017 | 0.4949 | **0.4930** | 0.4951 | 0.4902 |
| 32 | 0.4930 | 0.4625 | 0.4524 | **0.4500** | 0.4526 | 0.4462 |
| 64 | 0.4352 | 0.3987 | 0.3922 | **0.3896** | 0.3928 | 0.3833 |
| 128 | 0.4103 | 0.3198 | 0.3245 | 0.3207 | 0.3194 | 0.3087 |
| 256 | 0.3715 | 0.2435 | 0.2558 | 0.2523 | 0.2435 | 0.2425 |

- Δ LW-trace − q_rule @ k=8: **−0.0156 [−0.0173, −0.0139]**
- Mean α LW-trace: 0.94 → 0.71 → 0.65 → 0.46 → 0.31 → 0.19
- Bits @ k=8: q_rule **0.52 Mbit** · LW **1.06 Mbit** · held-out shrink **3.95 Mbit**

LW-trace **matches held-out shrink-r** and beats spike-rule completion at every k ≤ 64, at ~2× completion’s no-val cost (not 7.5×).

### 11.2 E2 — when-to-adapt test (A = 0.6937)

| k | q_rule | LW-raw | LW-trace | oracle |
|--:|-------:|-------:|---------:|-------:|
| 32 | 0.7059 | **0.6934** (α=0.96) | 0.7018 | 0.6935 |
| 128 | 0.7107 | **0.6925** (α=0.86) | 0.7204 | 0.6922 |
| 350 | 0.6991 | **0.6902** (α=0.69) | 0.7175 | 0.6894 |

LW-raw stays at the source; LW-trace **over-adapts** at k ≥ 128. Prefer **LW-raw** as the default weight.

### 11.3 E3 (A = 0.4040)

Both LW variants beat q_rule (k=32: ~0.351 vs 0.371; k=350: 0.204 vs 0.298). α falls with k; adaptation is profitable.

---

## 12. Insights for the paper

### 12.1 What is solid

1. **Geometry** — neither side alone; completion / shrinkage live in the mid-`k` gap between A and full-pool PCA.
2. **Cell protocol + exact cost law** — strongest for `k < r`; at `k = r` with full swap, edge vs W vanishes.
3. **When** — residual structure (spikes / profitable swaps), not outside energy. E2/E3 are required evidence.
4. **Anchoring** — target PCA without source span collapses at small `k`.
5. **Two closed-form updates** in one protocol; LW removes the held-out-α objection.

### 12.2 What not to claim

- Do **not** claim a unique cost win of completion vs shrinkage without LW context.
- Do **not** mix b_c=8 narrative with old b_c=16 Table I totals.
- Do **not** hide that at `k ≥ 128`, `q=128` completion **is** target PCA.
- Do **not** post-hoc pick α from flat held-out curves.
- Do **not** oversell the profitable-spike rule at large k (it under-adapts).

### 12.3 Framing (submitted paper)

> Source-anchored rank completion at fixed rank, with `q_val` when held-out
> users exist and parameter-free `completion_qfull` (`q=min(k,r)`) for the
> cost law. Site-level pool spike counts diagnose when to adapt (E2/E3/E4);
> they are not the cell's online selector. Shrinkage / LW are journal
> extensions only (see appendix below / `archive/`).

Abstract-scale numbers — see STATUS.md:

- Completion vs A at k=128: ant 0.315, Δ = −0.251 (episode-weighted)
- Completion vs W at k=128: Δ = −0.120
- **qfull at k=8: 0.533 ant for 0.79 Mbit, ratio vs W 0.091**

---

## 13. Artifact index

| Artifact | Path |
|----------|------|
| Spec | `docs/SPEC.md` |
| Frozen status | `docs/STATUS.md` |
| Write-up bullets | `docs/WRITEUP_POINTS.md` |
| Review status | `docs/REVIEW_STATUS.md` |
| Gate log | `results/logs/review_gate_latest.json` |
| Main review | `results/logs/review_main_latest.json` |
| Rule / noise / quant | `results/logs/review_{rule,noise,quant}_latest.json` |
| Rank-r shrink | `results/logs/review_shrink_lr_latest.json` |
| Ledoit–Wolf | `results/logs/review_shrink_lw[_e2\|_e3]_latest.json` |
| Paired Δ freeze | `results/tables/paired_delta.md` |
| Cost law | `results/tables/cost_law.md` |
| Review tables | `results/tables/review_tables.md` |
| Figures | `results/figures/fig{3–6,_bc,_review_*}.{pdf,png}` |
| Cell swap freeze | `results/logs/cell_swap_latest.json` |
| Geometry | `results/logs/geometry_latest.json` |

---

## 14. Chronology of critical decisions

1. **Method = fixed-rank completion**, not “few directions” marketing.  
2. **E2/E3 required** — outside energy alone is the wrong when-signal.  
3. **G defined once** (ridge LS on frozen encoder).  
4. **Cost = exact law**; prefer b_c=8.  
5. **Gate with raw V_s + adapt draw** before any review claim.  
6. **Rank-r shrinkage** answers “why not just shrink?” at completion cost.  
7. **Cache bug** invalidated full-shrink numbers; fixed; rerun.  
8. **Ledoit–Wolf** closes held-out-α; recommend LW-raw; keep completion as geometric instance.

---

*End of report. Numbers above are taken from the frozen / review logs dated 2026-10-04 through 2026-10-10. Re-run the commands in §7 if regenerating.*
