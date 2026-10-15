# Points for the write-up

**Numbers:** [STATUS.md](STATUS.md) only — do not duplicate tables here.

## When to adapt (E2 vs E3)

- E3: smallest outside energy (0.395) but structured residual → adapt (`q*=128`).
- E2: largest outside energy (0.627) but flat residual → don't adapt (`q*=0`).
- Sentence: adapt when the residual is structured, not when it is merely large.
- Site diagnostic `q_site_cap` / pool spikes supports the narrative; it is **not**
  the cell's online selector (that is `q_val` or `q_full`).

## Cost claim

`completion_qfull` at `b_c=8`: **0.533 ant for 0.79 Mbit at k=8**, ratio vs W **0.091**.
Do not cite the archived 0.061 (trace `q_rule`) number.

## LoRA / convergence / σ²

See STATUS.md and `paired_delta.md` / `sigma_robustness.md`.
