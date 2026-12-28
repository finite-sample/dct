**Table 1. Paired change against `standard`, two models on disjoint halves.** Percentage points, mean ± paired SE over 50 trials. Δ accuracy / Δ agreement.

| Arm | Adult (3k) | Breast Cancer | High Noise | Small Sample | High Dim |
|---|---|---|---|---|---|
| `dropout=0.5` | +0.0 ± 0.1 / -0.1 ± 0.2 | +0.1 ± 0.0 / +0.2 ± 0.1 | -0.7 ± 0.3 / -0.3 ± 0.6 | -0.4 ± 0.2 / +0.3 ± 0.3 | -0.5 ± 0.4 / +0.1 ± 0.9 |
| `dropout=0.7` | -0.1 ± 0.1 / -0.9 ± 0.4 | +0.2 ± 0.1 / +0.2 ± 0.2 | -2.4 ± 0.5 / -2.8 ± 1.1 | -0.5 ± 0.3 / -0.4 ± 0.6 | -2.3 ± 0.6 / -4.4 ± 1.5 |
| `wd=3` | +0.3 ± 0.1 / -0.6 ± 0.2 | +0.3 ± 0.1 / +0.0 ± 0.1 | +1.3 ± 0.3 / +1.7 ± 0.6 | +0.4 ± 0.2 / +0.8 ± 0.4 | +0.7 ± 0.2 / +1.1 ± 0.5 |
| `wd=10` | +0.5 ± 0.1 / +1.7 ± 0.2 | +0.3 ± 0.1 / +0.2 ± 0.2 | -0.7 ± 0.4 / +0.5 ± 1.0 | +1.2 ± 0.3 / +3.0 ± 0.7 | +2.2 ± 0.4 / +2.4 ± 0.8 |
| `5 passes` | -0.2 ± 0.1 / -0.7 ± 0.4 | +0.0 ± 0.1 / +0.2 ± 0.1 | +0.3 ± 0.2 / +0.4 ± 0.4 | +0.0 ± 0.2 / -0.2 ± 0.4 | -0.1 ± 0.2 / -0.1 ± 0.6 |
| `DCT lam=1.5` | -0.1 ± 0.1 / -0.7 ± 0.4 | +0.1 ± 0.1 / +0.1 ± 0.1 | +0.3 ± 0.3 / +0.5 ± 0.5 | +0.1 ± 0.1 / +0.3 ± 0.4 | +0.1 ± 0.2 / +0.1 ± 0.5 |
| `DCT lam=5` | +0.0 ± 0.1 / -0.8 ± 0.4 | +0.1 ± 0.0 / +0.2 ± 0.1 | +0.9 ± 0.3 / +1.3 ± 0.5 | +0.4 ± 0.2 / +0.9 ± 0.4 | +0.3 ± 0.2 / +0.3 ± 0.6 |
| `DCT lam=15` | -1.3 ± 0.2 / -1.9 ± 0.6 | +0.2 ± 0.1 / +0.2 ± 0.1 | +0.5 ± 0.3 / +0.6 ± 0.7 | +0.6 ± 0.3 / +1.6 ± 0.6 | +0.4 ± 0.3 / +0.1 ± 0.8 |
| `DCT lam=5, 2 passes` | -0.0 ± 0.1 / -0.7 ± 0.3 | +0.1 ± 0.1 / +0.1 ± 0.1 | +0.7 ± 0.3 / +0.5 ± 0.6 | +0.4 ± 0.2 / +1.0 ± 0.4 | +0.3 ± 0.2 / +0.1 ± 0.6 |
| `bagging-5` | +0.2 ± 0.1 / +1.8 ± 0.3 | +0.2 ± 0.1 / -0.1 ± 0.2 | -0.9 ± 0.3 / -0.5 ± 0.8 | -0.0 ± 0.3 / +1.0 ± 0.7 | -0.3 ± 0.4 / -0.3 ± 1.3 |
| `seed-ens-5` | +0.3 ± 0.1 / +1.0 ± 0.2 | +0.1 ± 0.1 / +0.1 ± 0.1 | +1.9 ± 0.2 / +2.4 ± 0.6 | +0.9 ± 0.2 / +1.7 ± 0.6 | +1.8 ± 0.4 / +4.1 ± 0.9 |
| `data=50%` | -0.7 ± 0.1 / -1.4 ± 0.4 | -0.7 ± 0.1 / -0.8 ± 0.2 | -8.4 ± 0.6 / -12.4 ± 1.4 | -4.3 ± 0.5 / -6.9 ± 1.1 | -6.5 ± 0.6 / -10.4 ± 2.0 |

**Table 2. Agreement relative to the single-pass frontier at the target accuracy or better.** Interpolate between undominated settings in the dropout and weight decay sweeps. Below that range use the highest-agreement setting. Points, mean ± bootstrap SE over trials. Negative means the frontier does better.

| Arm | Adult (3k) | Breast Cancer | High Noise | Small Sample | High Dim |
|---|---|---|---|---|---|
| `DCT lam=1.5` | -2.9 ± 0.5 | -0.3 ± 0.2 | -1.6 ± 0.5 | -2.8 ± 0.5 | -2.2 ± 0.7 |
| `DCT lam=5` | -2.8 ± 0.5 | -0.1 ± 0.2 | -0.8 ± 0.5 | -2.2 ± 0.5 | -2.1 ± 0.7 |
| `DCT lam=15` | -5.1 ± 0.6 | -0.1 ± 0.2 | -1.5 ± 0.6 | -1.5 ± 0.5 | -2.2 ± 0.7 |
| `DCT lam=5, 2 passes` | -2.8 ± 0.4 | -0.3 ± 0.2 | -1.6 ± 0.6 | -2.0 ± 0.5 | -2.3 ± 0.7 |
| `bagging-5` | -0.1 ± 0.4 | -0.4 ± 0.2 | -2.6 ± 0.7 | -2.0 ± 0.6 | -2.6 ± 1.2 |
| `seed-ens-5` | -0.8 ± 0.3 | -0.3 ± 0.2 | more accurate than any frontier point | -1.4 ± 0.4 | +1.7 ± 0.7 |

**Table 3. Where the disagreement goes.** Change vs `standard` in disagreement between two seeds on the same half (seed) and between the two halves with different seeds (sample), in points. `standard` row: levels.

| Arm | Adult (3k) | Breast Cancer | High Noise | Small Sample | High Dim |
|---|---|---|---|---|---|
| `standard` (levels) | 5.2 seed, 7.8 sample | 1.2 seed, 3.1 sample | 13.5 seed, 25.9 sample | 7.8 seed, 15.2 sample | 20.2 seed, 35.0 sample |
| `dropout=0.5` | -0.1 seed, +0.1 sample | -0.0 seed, -0.2 sample | -1.1 seed, +0.3 sample | -0.5 seed, -0.3 sample | -0.5 seed, -0.1 sample |
| `wd=10` | -1.9 seed, -1.7 sample | -0.8 seed, -0.2 sample | -1.6 seed, -0.5 sample | -4.5 seed, -3.0 sample | -6.3 seed, -2.4 sample |
| `DCT lam=5` | -0.4 seed, +0.8 sample | -0.0 seed, -0.2 sample | -2.4 seed, -1.3 sample | -0.9 seed, -0.9 sample | -3.3 seed, -0.3 sample |
| `DCT lam=15` | -1.2 seed, +1.9 sample | -0.1 seed, -0.2 sample | -2.9 seed, -0.6 sample | -2.7 seed, -1.6 sample | -4.3 seed, -0.1 sample |
| `seed-ens-5` | -3.1 seed, -1.0 sample | -0.7 seed, -0.1 sample | -7.3 seed, -2.4 sample | -4.5 seed, -1.7 sample | -11.3 seed, -4.1 sample |
| `bagging-5` | -1.6 seed, -1.8 sample | -0.2 seed, +0.1 sample | -0.6 seed, +0.5 sample | -0.6 seed, -1.0 sample | -1.9 seed, +0.3 sample |

**Table 4. The vote ensemble.** Over the ~30 models evaluated on each test point, we report pairwise disagreement, mean error and overconfidence (mean vote share of the majority class minus majority-vote accuracy). Training sets can overlap across trials.

| Arm | Adult (3k) | Breast Cancer | High Noise | Small Sample | High Dim |
|---|---|---|---|---|---|
| `standard` | 7.2 / 16.5 / +10.6 | 2.9 / 3.4 / +0.5 | 22.5 / 28.6 / +8.2 | 14.0 / 18.5 / +5.8 | 31.8 / 34.5 / +5.4 |
| `wd=10` | 5.6 / 16.0 / +11.6 | 2.3 / 3.0 / +0.8 | 22.1 / 29.3 / +10.2 | 10.7 / 17.3 / +7.3 | 28.9 / 32.2 / +5.3 |
| `DCT lam=5` | 7.8 / 16.5 / +10.3 | 2.7 / 3.2 / +0.8 | 21.7 / 27.7 / +9.1 | 13.0 / 18.0 / +6.7 | 31.0 / 34.2 / +5.6 |
| `seed-ens-5` | 6.0 / 16.2 / +11.5 | 2.7 / 3.2 / +0.7 | 19.4 / 26.7 / +10.0 | 12.1 / 17.6 / +6.8 | 27.3 / 32.7 / +9.2 |

**Table 5. Linear simulation: DCT λ=5 against the sweeps.** The first two columns use the accuracy rule in Table 2 (points ± bootstrap SE). The last two give every interpolated dropout rate matching DCT agreement and the corresponding DCT minus dropout accuracy gap in points, in the same order.

| Scenario, n | vs dropout sweep | vs ridge sweep | equivalent q | accuracy gap |
|---|---|---|---|---|
| bottom, 100 | -14.2 ± 1.6 | -15.9 ± 1.8 | 0.723 | -0.002 |
| bottom, 300 | -20.4 ± 1.1 | -23.5 ± 1.1 | 0.725 | +0.039 |
| top, 100 | +0.1 ± 0.2 | -0.1 ± 0.2 | 0.676, 0.734 | +0.044, +0.327 |
| top, 300 | +0.0 ± 0.1 | +0.0 ± 0.1 | 0.695, 0.704 | +0.031, +0.070 |

**Table 6. Protocol check: fixed 30 epochs, no validation split (the original protocol).** Δ accuracy / Δ agreement vs `standard`, points.

| Arm | Adult (3k) | Breast Cancer | High Noise | Small Sample | High Dim |
|---|---|---|---|---|---|
| `dropout=0.5` | +0.6 ± 0.1 / +2.0 ± 0.2 | +0.0 ± 0.1 / +0.4 ± 0.1 | -1.0 ± 0.2 / +1.6 ± 0.4 | +0.1 ± 0.2 / +1.4 ± 0.4 | +0.1 ± 0.2 / +1.2 ± 0.4 |
| `wd=10` | +1.3 ± 0.1 / +7.7 ± 0.3 | +0.3 ± 0.1 / +0.9 ± 0.2 | -1.9 ± 0.2 / +2.3 ± 0.6 | -0.2 ± 0.2 / +2.9 ± 0.5 | +1.1 ± 0.3 / +2.4 ± 0.5 |
| `DCT lam=5` | +0.6 ± 0.1 / +1.9 ± 0.2 | +0.0 ± 0.1 / -0.0 ± 0.1 | +0.5 ± 0.2 / +2.1 ± 0.4 | +0.5 ± 0.2 / +1.3 ± 0.3 | +0.0 ± 0.2 / +0.9 ± 0.4 |
| `DCT lam=15` | +1.0 ± 0.1 / +3.2 ± 0.2 | +0.1 ± 0.1 / +0.3 ± 0.1 | -1.0 ± 0.2 / +1.8 ± 0.6 | +0.2 ± 0.2 / +2.7 ± 0.5 | +0.1 ± 0.3 / +1.8 ± 0.4 |
| `seed-ens-5` | +0.4 ± 0.1 / +1.2 ± 0.2 | -0.0 ± 0.1 / +0.0 ± 0.1 | +1.0 ± 0.2 / +2.4 ± 0.4 | +0.5 ± 0.2 / +1.0 ± 0.2 | +0.9 ± 0.2 / +1.9 ± 0.4 |

**Table 7. Adult with training-only preprocessing.** Mean paired differences ± SE in percentage points for 50 trials. The two models use different halves and different seeds.

| Protocol | Contrast | Δ accuracy | Δ agreement |
|---|---|---|---|
| Early stopping | `DCT lam=5` − `standard` | +0.22 ± 0.08 | +0.32 ± 0.25 |
| Early stopping | `wd=10` − `DCT lam=5` | -0.33 ± 0.11 | +1.07 ± 0.34 |
| 30 epochs | `DCT lam=5` − `standard` | +0.76 ± 0.08 | +2.10 ± 0.17 |
| 30 epochs | `wd=10` − `DCT lam=5` | -0.06 ± 0.12 | +5.09 ± 0.27 |
