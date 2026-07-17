# Bootstrap and paired comparisons

## Units of resampling

| Environment | Resampling unit | Rationale |
|-------------|-----------------|-----------|
| E1, E2, E3 | **user** | IID (or near-IID) user pools; users are exchangeable |
| E4 Raymobtime | **episode** | Users within an episode are correlated; with ~8 test episodes, user-level CIs understate uncertainty |

Implementation: `csixenv.eval.bootstrap`.

- `bootstrap_mean_ci` — user-level percentile CI for a mean
- `bootstrap_block_mean_ci` — cluster bootstrap: resample episode blocks with replacement, concatenate users, take mean
- `paired_bootstrap_mean_ci` / `paired_bootstrap_block_mean_ci` — same for mean(a − b) on aligned per-user vectors

Factorial Cell A–E CIs on E4 (`--bootstrap`) use **episode-blocked** resampling. Expect wider intervals than the old 300-user bootstrap; that width is the honest uncertainty of an 8-episode test set.

## Test pool size

Never hardcode test-pool size (neither 300 nor 321). Always read
`manifest.subset_indices(..., "test")` after `manifest.verify`. E4 sizes follow the
frozen episode-blocked split.

## Paired bootstrap script

```bash
python scripts/run_paired_bootstrap.py \
  --env e4_raymobtime \
  --log-a results/logs/e4_v2_factorial_transfer_r128_latest.json \
  --cell-a A \
  --log-b results/logs/e4_v2_factorial_transfer_r128_latest.json \
  --cell-b E \
  --n-boot 2000 --seed 0
```

Requirements:

1. Both cells must store `per_user_nmse` (run factorial with `--per-user` or `--bootstrap`).
2. Vectors must share the same length and the same manifest test-index order.
3. `--env e4_raymobtime` → episode-blocked paired CI; any other env → user-level paired CI.
4. Output JSON records `unit` (`user` | `episode`), `n_units`, `lo`, `hi`, `point_estimate` (= mean(a−b)).

## Caption language (paper)

Prefer: “95% episode-blocked bootstrap CI over the E4 test set” rather than “over N test users.”
For E1–E3: “95% bootstrap CI over test users.”
