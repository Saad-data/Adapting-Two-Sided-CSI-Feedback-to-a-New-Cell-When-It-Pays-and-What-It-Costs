# Numbers in the logs

Paper text is in `docs/PAPER.md`. A few printed digits are rounded.

A in the logs is 0.5587. The paper prints 0.559, and 7.83 bit/s/Hz. Perfect CSI SE is 9.24.

At k=8 the qval antenna NMSE in `paired_delta.md` is 0.5347 and qfull is 0.5328. The table in the paper says 0.535. The cost sentence uses qfull, 0.533 at 0.79 Mbit. Subset range on qval at k=8: 0.5198 to 0.5431 (paper: 0.520 to 0.543).

W means by k, from `baseline_w_latest.json`: 0.559, 0.539, 0.438, 0.291, 0.187, 0.171.

| What | File |
|------|------|
| Table II deltas | `results/tables/paired_delta.md` |
| Fine-tuning | `results/logs/baseline_w_latest.json` |
| SE | `results/tables/rate_ku1.md` |
| Fig. 2 / Table III | `results/tables/kuser_diag.md` |
| Table IV | `results/tables/cv_decide.md` |
| Fig. 3 | `results/tables/cost_accuracy.md` |
| bc = 8 swap | `results/logs/cell_swap_bc8_latest.json` |

bc = 16 logs are the earlier sweep (`cell_swap_bc16_latest.json`). The paper uses bc = 8.

```bash
python -m review.gate
```
