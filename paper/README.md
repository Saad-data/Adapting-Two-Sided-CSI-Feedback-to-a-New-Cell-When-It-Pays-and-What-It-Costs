# Paper (EIEAI 2026)

LaTeX for the conference submission. Generated artifacts land in `generated/`; figure
PDFs are synced into `figures/` by the build script (self-contained upload paths).

**Blind vs camera-ready:** one `main.tex` — set `\blindtrue` (default) for submission
or `\blindfalse` for camera-ready. Blind mode omits the AI acknowledgment and clears
`pdfauthor` metadata.

## Build after evaluation

```bash
./scripts/build_paper_results.sh

cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

Or run the full pre-submission gate (pipeline + tests + LaTeX + wording + standalone build):

```bash
./scripts/verify_submission_gate.sh
```

`build_paper_results.sh` runs factorial eval at all ranks (32/64/128/256), bootstrap
at r=128, augments the full-grid report, computes relative metrics, calls
`make_figures.py`, and copies figure PDFs into `paper/figures/`.

Key paper artifacts:

- `figures/fig_transform_transfer_r128.pdf` — zero-shot E1–E4 transfer
- `figures/fig_factorial_transfer_r128.pdf` — **main E4 result**
- `figures/fig_factorial_gap_closed_by_rank.pdf`
- `figures/fig_factorial_transfer_by_rank.pdf`
- `figures/fig_factorial_per_user_cdf_r128.pdf`
- `generated/table_factorial_transfer_r128.tex` — factorial A--E table
- `generated/table_factorial_by_rank.tex`
- `generated/table_factorial_gap_closed.tex`
- `generated/table_factorial_scale_diagnostic.tex`
- `generated/table_zero_shot_transform_r128.tex`
- `generated/table_negative_controls.tex`
- `generated/table_compressibility.tex` — E1 held-out test NMSE vs rank
- `generated/table_checkpoint_provenance.tex` — checkpoint families (hand-maintained)
- `generated/macros.tex` — manifest hash, git commit, seed list

Legacy diagnostic tables (not included in `main.tex`) are written to
`generated/legacy/`.

**Primary metric:** transform-domain NMSE. Antenna-domain NMSE is diagnostic only.
