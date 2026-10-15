# Related work (novelty ledger)

Run a deeper search before any “first” claim. Current anchors:

| Paper | Owns | Leaves open |
|-------|------|-------------|
| [2501.18250](https://arxiv.org/pdf/2501.18250) Neural CSI FT + update cost | Full FT beats encoder-only; update bits in the rate | Which geometric update; when not to adapt; cell amortization |
| [2510.25181](https://arxiv.org/html/2510.25181) Fed-PELAD | Personalized encoders; LoRA shared decoder | Fixed-rate geometric update; threshold |
| [2211.14785](https://arxiv.org/pdf/2211.14785) CSI-TransNet | Lightweight plug-in for new scenarios | Collection cost; when updates pay off |
| UniversalNet / EG-CsiNet | Zero-shot via prep / physics | Few-shot regime and its cost |

**Our claim surface:** cell-level fixed-rank subspace swap + crossover rule +
amortized uplink-collection / downlink-broadcast ledger on ray-traced
episode-blocked evaluation.

Also cite sample-eigenvector theory: Baik–Ben Arous–Péché (2005), Paul (2007).
