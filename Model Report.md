# Hat Orbit — Self-Play Trainer & Formula Report

- **Episodes:** 8 (max 25 tiles/ep, temp=0.35, ε=0.0420, random_opening=True)
- **Runtime:** `147.46s` (`numpy` used: `True`)
- **Best Episode:** Ep #1 — Peak Fill `44.47%`, Tiles `25`, Area `167663 px²`, Level `3`, CR `28.28x`
- **Average Compression Ratio:** `28.28x` (avg chunks: `2.00`)

## Learned Utility & Stochastic Sampling
- **Utility Equation:** `U(c) = (+2.200)*sharedSeams + (+1.400)*radialDist + (+0.750)*angularGap + (+0.900)*compactness + (+0.350)*edgeAlign + (+0.150)*chiralFlip + (+0.450)*ringMargin`
- **Sampling Policy:** `P(c) = (1 - 0.0420) * softmax(U(c) / 0.350) + 0.0420 / K  (top K=12)`

## Growth & Compression Laws
- **Area Law:** `Area(N) = 6706.50 * N  (exact isometry invariant)`
- **Radius Power-Law Fit:** `R_max(N) ≈ 95.31 * N^0.406  (log-log R²=0.948)`
- **Radius Linear Fit:** `R_max(N) ≈ 129.97 + 9.78 * N  (R²=0.925)`
- **Chunk Compression Formula:** `CR(N) = (224 * N) / (16 * C(N) + 6 * N_chunked + 10 * N_delta)`

## Top Mined Empirical Seam Rules
- `(N,S2) -> (Y1N,M2)` — count `4` (`2.1%`)
- `(N,S9) -> (Y4N,M8)` — count `3` (`1.6%`)
- `(N,S2) -> (Y5N,M2)` — count `3` (`1.6%`)
- `(N,S8) -> (Y3N,M9)` — count `2` (`1.0%`)
- `(N,S3) -> (Y5F,M7)` — count `2` (`1.0%`)
- `(N,S2) -> (Y0F,M2)` — count `2` (`1.0%`)

- **Avg Extra Shared Seams / Placement:** `1.802`
- **Chirality Transitions:** `N→N 69.4%`, `N→F 30.6%`, `F→N 30.9%`, `F→F 69.0%`
- **Rejection Totals:** `{"REJECT_OVERLAP": 11661, "REJECT_RING_BREACH": 9592, "REJECT_SWEEP": 58}`

## Local Packing vs. Exact H/T/P/F Substitution
Stochastic local edge-by-edge packing optimizes finite circular coverage under collision and boundary constraints with randomized openings; exact H/T/P/F hierarchical substitution guarantees an infinite, strictly aperiodic, 100% gap-free plane tiling with zero internal voids.
