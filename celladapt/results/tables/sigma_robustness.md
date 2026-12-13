# Rule robustness to σ²

Primary σ² = median(λ). Robustness σ² = 10%-trimmed mean of the lower half of the residual spectrum. Pass if E2/E3/E4 class at k=128 is identical under both estimators.

**Classification unchanged:** True

| env | median class (k=128) | trimmed-mean class (k=128) | spikes med→trim @128 |
|-----|---------------------:|---------------------------:|---------------------:|
| e2_uma | dont_adapt | dont_adapt | 0 → 4 |
| e3_rma | adapt | adapt | 57 → 123 |
| e4_raymobtime | adapt | adapt | 128 → 128 |

