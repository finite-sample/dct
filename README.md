## Dropout-Consistency Training and the stability ladder

Turney (1995) argued that a good learner should produce essentially the same concept when trained on two independent samples from the same distribution. Stability here means **agreement**: train two models on disjoint samples and count how often they give the same label on new data. The machine-learning literature calls the opposite quantity **prediction churn**.

**Dropout-Consistency Training (DCT)** tries to build stability into one model. Each minibatch is run through the network n times, each time with a different random dropout mask, and the loss penalizes the n predictions for disagreeing:

```python
def dct_loss(model, x, y, n_passes=5, lam=1.5):
    logits = [model(x) for _ in range(n_passes)]                  # dropout on
    ce = mean(cross_entropy(z, y) for z in logits)
    penalty = mean(mse(softmax(z_i), softmax(z_j)) for i < j)
    return ce + lam * penalty
```

The loss is related to pseudo-ensemble regularization (Bachman et al. 2014), fraternal dropout (Zolna et al. 2018) and R-Drop (Liang et al. 2021). Here the penalty is squared distance between probabilities. **Is DCT a good way to buy cross-sample stability, and is it better than the one-line alternatives, raising the dropout rate or the weight decay, at comparable accuracy?**

**Bottom line.** On five small tabular problems, try tuning weight decay first. In the original early-stopping runs, weight decay 10 beats DCT λ=5 by 2.1 to 2.4 points of agreement at *higher* average accuracy on Adult, Small Sample and High Dim. On High Noise it loses on both measures, but weight decay 5 beats DCT on both. On Breast Cancer the agreement difference is 0.02 points with weight decay 10.

**The Adult comparison changes in the training-only rerun.** Fitting categories and scaling on the training rows alone, weight decay 10 still gains 1.07 points of agreement over DCT, but gives up 0.33 points of accuracy with early stopping. DCT itself goes from losing 0.76 points of agreement against standard to gaining 0.32 (SE 0.25). See Table 7 for both training budgets.

### Choosing a churn reducer (small tabular MLPs)

Original runs. Paired change against `standard` (dropout 0.3, early stopping), mean over 50 trials and five datasets, in points. Full per-dataset numbers are in Table 1; the frontier comparison in Table 2.

| Method | Training passes per step / models at prediction | Δ accuracy | Δ agreement | vs single-pass frontier at target accuracy or better |
|---|---|---|---|---|
| `wd=5`, `wd=10` (weight decay) | 1× / 1× | +0.9, +0.7 | **+1.1, +1.6** | part of the sweep |
| `dropout=0.5` | 1× / 1× | −0.3 | +0.0 | part of the sweep |
| `DCT lam=5` | 5× / 1× | +0.4 | +0.4 | −0.1 to −2.8 |
| `seed-ens-5` | 5× / 5× | **+1.0** | **+1.9** | +1.7 to −1.4 |
| `bagging-5` | 5× / 5× | −0.2 | +0.4 | −0.1 to −2.6 |

- Weight decay 20 predicts the positive class on just 0.25% of Adult cases and loses 20.25 points of agreement on High Noise. Check accuracy and predicted class shares alongside agreement.
- Averaging five seeds gains 1.7 ± 0.7 points of agreement over the frontier on High Dim. On High Noise the ensemble is more accurate than every single-pass setting, so there is no match.

### Why you'd expect this (the formalization)

Write S for a training sample, f_S(x) for the predicted probability of class 1, and ŷ_S(x) for the hard label.

1. **Disagreement is a variance.** Let π(x) be the share of training samples whose model says class 1 at x. Two independent models agree at x with probability π² + (1−π)², so disagreement is 2·E_x[π(x)(1−π(x))]: twice the variance of the hard vote across samples. Exact, with no model assumptions. The experiment estimates π(x) from about 30 held-out predictions per point. Training sets overlap across trials.
2. **Hard agreement cannot be bought by flattening.** A temperature change that preserves the decision boundary leaves every hard label unchanged. In `results/temperature.csv`, hard agreement stays fixed at T = 0.5, 1, 2 while the soft metric exp(−symmetric KL) moves from 0.70 to 0.95 on High Noise.
3. **In a linear model, DCT locally reweights the dropout penalty.** With input dropout at rate q and the usual 1/(1−q) rescaling, the logit's variance across masks is q/(1−q)·Σⱼ wⱼ²xⱼ². The mean pairwise MSE of n predictions equals twice their sample variance for n ≥ 2. By the delta method Var(p) ≈ [p(1−p)]²·Var(logit). So the DCT penalty is approximately
   2λ·q/(1−q)·E_x[(p(1−p))²·Σⱼ wⱼ²xⱼ²],
   while the second-order approximation to dropout's penalty (Wager, Wang & Liang 2013) is
   ½·q/(1−q)·E_x[p(1−p)·Σⱼ wⱼ²xⱼ²].
   Their ratio is 4λ·p(1−p). At λ=5 and q=0.3, the combined coefficient matches dropout at q′=0.5625 for p(1−p)=0.1 and q′=0.72 for p(1−p)=0.25. The matching rate depends on the point. The approximation can also miss. With one feature, wx=2, zero intercept and q=0.3, the two possible predictions give an expected pairwise MSE of 0.0834, compared with 0.0378 from the formula.
4. **The penalty targets mask variance.** In a local linear approximation the variance of a prediction is gᵀΣg, with g the gradient with respect to the weights. The covariance Σ across trained models can differ from the one induced by dropout masks within a fit. The effect on agreement across retrains is an empirical question.
5. **Does DCT help more when only the seed changes?** Compare two seeds on the same half with two seeds on different halves. This measures two disagreement rates. Subtracting them does not isolate the effect of changing the sample with the seed held fixed.
6. **Agreement and calibration.** Under class-aggregated calibration, expected disagreement between independent model draws equals expected test error (Jiang, Nagarajan, Baek & Kolter 2022). The difference between majority-vote confidence and majority-vote accuracy is a separate quantity.

The stability ladder here includes more data, shrinkage (including DCT), averaging seeds and bagging. Anchoring to a previous model by distillation (Jiang et al. 2022) has a different target and is out of scope.

### Design

- **Linear simulation** (`linear_sim.py`). x ~ N(0, Σ) in 30 dimensions with eigenvalues 1/k; the true coefficient lies on the five largest eigendirections (shrinkage removes noise and keeps signal) or the five smallest (shrinkage eats the signal). Bayes accuracy 80%. Each of 50 trials draws two disjoint halves of n = 100 or 300 and a 2,000-point test set. Sweeps: ridge over C; dropout via Wager et al.'s approximate penalty over q; DCT over λ at q = 0.3 using the approximation and with sampled masks (5 passes, and 2 passes at λ=5); bagging-5. Deterministic arms are fit by L-BFGS, so the comparison is between penalties, not optimizers.
- **MLP experiment** (`experiment.py`). Five datasets: three synthetic `make_classification` problems (High Noise, Small Sample, High Dim), Breast Cancer, and 3,000 rows of UCI Adult. Per trial, 30% is held out as a test set and the rest is split into two disjoint halves; each half keeps a fifth for early stopping (patience 5 on validation cross-entropy, up to 100 epochs). Three models per arm: A on half 1, B on half 2, C on half 1, all with different seeds. (A, B) is the cross-sample pair; (A, C) the seed-only pair. The network is a 2-layer MLP (64 units, ReLU, dropout), AdamW, batch 32. 50 trials, every arm on the same splits.
- **Arms.** `standard` (dropout 0.3); dropout 0.1 / 0.5 / 0.7; weight decay 1 / 3 / 5 / 10 / 20 / 30; `5 passes` (DCT's compute, no penalty); DCT λ = 0.5 / 1.5 / 5 / 15 with 5 passes, and λ=5 with 2 passes; `bagging-5` and `seed-ens-5` (five models, probabilities averaged); and `standard` on 25 / 50 / 75% of each half, to price agreement in data. The focal DCT arm is λ=5, 5 passes.
- **Preprocessing.** Tables 1–4 and 6 and the MLP figures use the original runs. Adult categories were grouped using all 3,000 feature rows, including the test set. Each early-stopping scaler used the whole half, including validation rows. For the reduced-data arms only, A and C also drew different subsets. New runs fit the encoder and scaler on optimization rows alone and keep the A/C subset fixed. Table 7 repeats the three focal Adult settings this way, using the current implementation of the same loss.
- **Metrics.** Agreement is the share of test points on which the pair gives the same label. Cohen's κ adjusts for label frequencies and is undefined when both models always predict the same single class. This happens on all 50 Adult A/B trials at weight decay 30.
- **Frontier test.** Keep the settings no other single-pass setting improves on both measures, allowing a tie on one. Interpolate between adjacent retained settings. Below their accuracy range use the highest agreement, above it leave the comparison blank. This is a descriptive benchmark selected on the same trials. The paired SEs describe variation over splits of the given datasets. They do not account for selecting a setting on new data.

### Results

![Paired change in accuracy and agreement](results/frontier.png)

*Original early-stopping runs. The Adult panel groups categories across the 3,000 rows, giving −0.76 points of agreement for DCT λ=5 against standard. Table 7 uses training rows alone and gives +0.32 points.*

![Linear simulation](results/linear_frontier.png)

<!-- tables:start -->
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
<!-- tables:end -->

### What the tests say

- **Point 3, the mapping.** At λ=5, sampled masks and the approximation differ by at most 0.24 points of agreement across the four linear settings. Matching *agreement* by interpolation gives q between 0.676 and 0.734, with two matches in each large-eigendirection case (Table 5). Those settings need not be good choices. With signal on the smallest eigendirections and n=100, q=0.1 gives 69.85% accuracy and 67.78% agreement, against DCT's 58.65% and 53.61%. This explains the 14.2-point agreement gap even though q≈0.72 can match DCT. At n=300 the gap is 20.4 points.
- **The frontier.** In the original early-stopping runs, DCT λ=5 lies 2.1 to 2.8 agreement points below the frontier on Adult, Small Sample and High Dim. On High Noise the gap is 0.8 ± 0.5 and on Breast Cancer 0.1 ± 0.2 (Table 2). Only Adult's comparison among the first three uses interpolation, between weight decay 10 and 20. In Small Sample and High Dim, weight decay 10 already has higher average accuracy and agreement. On High Noise that setting is weight decay 5.
- **Point 5, seed vs sample.** DCT λ=5 reduces disagreement on the same half by 2.36 points on High Noise, 0.95 on Small Sample and 3.31 on High Dim. Across halves and seeds the reductions are 1.32, 0.85 and 0.28 points (Table 3). At λ=15 the reduction on Small Sample reaches 1.58 points.
- **Point 6, overconfidence.** On Adult the pooled votes give 7.15% disagreement and 16.45% mean error for standard (Table 4). Panel b shows the association between agreement and majority-vote overconfidence across settings. Both use many of the same predictions.
- **Point 4, targeting.** Baseline mask variance and variance of the logit margin across models have Spearman correlations of 0.54 to 0.94. Correlations between baseline mask variance and the reduction in across-model variance are negative on three of five datasets for DCT λ=5 (range −0.61 to 0.18) and on one for weight decay 10 (−0.05 to 0.71). The log ratios use points with positive variance in both fits. Clipping probabilities can make margins constant, particularly after 30 epochs. See the counts in `targeting.csv` under each protocol.
- **Price in data.** The fitted slope ranges from 0.64 points of agreement per doubling on Breast Cancer to 10.04 on Small Sample. We tried 25% to 100% of the available data. The 2.26× estimate for weight decay 10 on Adult is an extrapolation (`results/data_equivalents.csv`).
- **Training budget.** With 30 epochs and no validation split, the original DCT λ=5 agreement change ranges from −0.04 points on Breast Cancer to +2.1 on High Noise (Table 6). On Adult with training-only preprocessing, DCT gains 2.10 points after 30 epochs and 0.32 with early stopping (Table 7). The protocols also differ in the number of training rows.

![Mechanism](results/mechanism.png)

### What this study adds

The evaluation follows Turney (1995). Madani, Pennock & Flake (2004) used disjoint-halves agreement as a validation tool. The churn literature includes ensembles and distillation (Milani Fard et al. 2016, Bhojanapalli et al. 2021, Jiang et al. 2022). Here we compare probability-MSE consistency with dropout and weight decay, measuring both agreement across seeds on the same data and agreement across different training halves and seeds.

### Reproduce

```sh
uv sync
make ci
make figures   # Recompute the README from the saved runs
```

The original early-stopping predictions are outside Git. Without them, analysis keeps the saved vote, targeting and temperature tables. The fixed-budget predictions are included. New fits use training-only preprocessing and write to a separate directory. To repeat Table 7, compare the two resulting Adult CSVs with `results/checks/adult_early.csv` and `results/checks/adult_fixed30.csv` by trial, arm and pair.

```sh
uv run python experiment.py --datasets 'Adult (3k)' --arms standard 'wd=10' 'DCT lam=5'
uv run python experiment.py --datasets 'Adult (3k)' --arms standard 'wd=10' 'DCT lam=5' --fixed-epochs 30
```

For all datasets and arms, use fresh output directories. The training script skips existing dataset files on a full run.

```sh
make linear
uv run python experiment.py --out results/train_only/full
uv run python analysis.py --results results/train_only/full
uv run python experiment.py --fixed-epochs 30 --out results/train_only/full30
uv run python analysis.py --results results/train_only/full30
```

### References

- Bachman, P., Alsharif, O. & Precup, D. (2014). [Learning with pseudo-ensembles](https://arxiv.org/abs/1412.4864). *NeurIPS*.
- Bhojanapalli, S. et al. (2021). [On the reproducibility of neural network predictions](https://arxiv.org/abs/2102.03349).
- Breiman, L. (1996). Bagging predictors. *Machine Learning* 24: 123–140.
- Jiang, H., Narasimhan, H., Bahri, D., Cotter, A. & Rostamizadeh, A. (2022). [Churn reduction via distillation](https://arxiv.org/abs/2106.02654). *ICLR*.
- Jiang, Y., Nagarajan, V., Baek, C. & Kolter, J. Z. (2022). [Assessing generalization of SGD via disagreement](https://arxiv.org/abs/2106.13799). *ICLR*.
- Liang, X., Wu, L. et al. (2021). [R-Drop: regularized dropout for neural networks](https://arxiv.org/abs/2106.14448). *NeurIPS*.
- Madani, O., Pennock, D. & Flake, G. (2004). Co-validation: using model disagreement to validate classification algorithms. *NeurIPS*.
- Milani Fard, M. et al. (2016). Launch and iterate: reducing prediction churn. *NeurIPS*.
- Turney, P. (1995). Bias and the quantification of stability. *Machine Learning* 20: 23–33.
- Wager, S., Wang, S. & Liang, P. (2013). Dropout training as adaptive regularization. *NeurIPS*.
- Wei, C., Kakade, S. & Ma, T. (2020). [The implicit and explicit regularization effects of dropout](https://arxiv.org/abs/2002.12915). *ICML*.
- Zolna, K., Arpit, D., Suhubdy, D. & Bengio, Y. (2018). [Fraternal dropout](https://arxiv.org/abs/1711.00066). *ICLR*.
