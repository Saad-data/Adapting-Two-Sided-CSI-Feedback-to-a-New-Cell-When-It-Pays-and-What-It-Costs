# Method and pipeline spec

**Canonical results:** [STATUS.md](STATUS.md).

## Framing

**Source-anchored rank completion** at fixed latent size `r = 128`. Given `k`
collected users, the gNB keeps the strongest source directions and replaces
`q` of them with target residual PCs.

Two paper operating points:

1. **`completion_qval`** — `q*` by held-out transform NMSE on 88 E4 users (`n_val=88`).
2. **`completion_qfull`** — `q = min(k, r)`, no held-out (`n_val=0`). Cost claim.

At `k ≥ 128` with `q = 128`, completion **is** target PCA on the collection.

E2/E3 are required targets (when-to-adapt checks).

## Algorithm (completion rank q)

1. Stack k unit-normalized tensors `X̃ ∈ R^{k×D}`, `D=4096`.
2. Source energies `e_j = (1/k) Σ_u (v_jᵀ x̃_u)²`.
3. Drop q directions with smallest `e_j` → `V_K`.
4. Residual `R = X̃ − X̃ V_K V_Kᵀ`.
5. Top-q right singular vectors of `R` → `Q_q`.
6. `V′ = [V_K, Q_q]` (rank 128).
7. Choose operating point: `q_val` or `q_full = min(k,r)`.
8. Broadcast `Q_q` (+ indices); UEs update encoders.

Canonical code: `adapt/subspace_swap.py::fixed_rank_swap`.

## G (sole definition)

Ridge LS decoder with frozen encoder `We = Vᵀ` — `adapt/geometry.py::g_bound_nmse`.

## Cost model

`adapt/cost_ledger.py` charges `n_val`:

| Protocol | n_val | Closed form (index bits omitted) |
|----------|------:|----------------------------------|
| completion_qfull, `q=k≤r` | 0 | `k·4096·(b_c+b_w)` |
| completion_qval, `q=k≤r` | 88 | `(k+88)·4096·b_c + k·4096·b_w` |
| W | 88 | `(k+88)·4096·b_c + P_enc·b_w` |

Prefer `b_c=8`. Label every log with `b_c`.

## Site diagnostic (`q_site_cap`)

Pool residual spectrum on the **full collectable pool** (E4: 2027 users).
σ² = median of economy-SVD eigenvalues (nonzero sample eigenvalues).
Threshold `1+√(D/k)`; `q_site_cap = min(#spikes_pool, k, r)`.
**Diagnostic only** — Fig. 5 / when-to-adapt narrative. Not a cell selector.

## Required experiments

1. Geometry; completion grid + `q_val` + `completion_qfull`.
2. Fair W (5 E1 seeds, adequate budget).
3. Target PCA + LoRA-q; episode-bootstrap CIs (**episode-weighted** for Table I).
4. E2/E3 targets.
5. `b_c ∈ {8,16}` sweep.
6. Site diagnostic + Fig. 5.
7. Paired Δ table.
