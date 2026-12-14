# Phase 3 S5: tune-window report (for G3)

Tune window 2009-2015 (1869 games, final cutoff, playoffs and ties included); warm-up residual-pool seasons 2003-2008 were used as pool members only and are not reported as results. Data were cut at the tune window's last season before anything was built: the confirm window (2016-2021), validation, the contaminated seasons and the live seasons were not used by any feature, rating, baseline, pool or score in this report.

Commit `91e4fb84f496` (dirty: False), Phase 3 config hash `eeddd99424d4`, frame hash `c5f78d0ac020394b`. Variants counter (cumulative, Phase 2 + Phase 3): **120**; this study scored 34 (8 baselines, 24 T1 configurations, 2 distribution families).

**This report is the input to G3. Nothing in the confirm window was scored by this study; `[gates] g3_cleared` is `False` in the configuration this run read.** Sign convention for every paired comparison below: a positive gain means the first-named candidate has the LOWER mean squared error (or lower score) than the baseline it is compared with.

## 1. Margin: B0 against the constant

| model | RMSE | MAE | 2009 | 2010 | 2011 | 2012 | 2013 | 2014 | 2015 |
|---|---|---|---|---|---|---|---|---|---|
| Bm0 | 15.163 | 11.706 | 16.478 | 14.933 | 15.180 | 15.454 | 14.194 | 15.558 | 14.215 |
| B0 | 13.950 | 10.841 | 14.648 | 14.156 | 13.983 | 14.184 | 12.986 | 14.590 | 13.002 |

B0 against Bm0, paired: RMSE 13.950 vs 15.163; mean squared-error gain 35.303 (95% CI 28.031 to 42.876); improved in 100% of tune seasons. The Phase 3 B0 walk-forward equals the Phase 2 `walk_forward_regression` to 1e-9: **True**.

T1's own margin (H - A) is a diagnostic only: RMSE 13.948.

## 2. Total: baselines, the T1 grid and the T2 gate

| baseline | RMSE | MAE | 2009 | 2010 | 2011 | 2012 | 2013 | 2014 | 2015 |
|---|---|---|---|---|---|---|---|---|---|
| Bt0 | 14.050 | 11.030 | 13.834 | 14.182 | 13.445 | 14.409 | 14.988 | 13.741 | 13.694 |
| Bt1 | 13.866 | 10.963 | 13.802 | 14.059 | 13.307 | 14.172 | 14.577 | 13.578 | 13.524 |
| Bt2 | 13.539 | 10.766 | 13.506 | 14.013 | 12.056 | 13.997 | 14.195 | 13.378 | 13.517 |

Best baseline on tune: **Bt2**.

T1 grid (24 pre-registered configurations, tune walk-forward total RMSE, best first):

| half-life | carry | lambda | RMSE |
|---|---|---|---|
| 365.0000 | 0.6000 | 6.0000 | 13.3952 |
| 180.0000 | 1.0000 | 6.0000 | 13.3955 |
| 730.0000 | 0.6000 | 6.0000 | 13.4057 |
| 180.0000 | 0.6000 | 6.0000 | 13.4123 |
| 730.0000 | 0.6000 | 18.0000 | 13.4185 |
| 365.0000 | 1.0000 | 6.0000 | 13.4221 |
| 365.0000 | 1.0000 | 18.0000 | 13.4229 |
| 365.0000 | 0.6000 | 18.0000 | 13.4304 |
| 180.0000 | 1.0000 | 18.0000 | 13.4443 |
| 730.0000 | 1.0000 | 18.0000 | 13.4529 |
| 730.0000 | 0.6000 | 2.0000 | 13.4634 |
| 365.0000 | 1.0000 | 2.0000 | 13.4710 |
| 365.0000 | 0.6000 | 2.0000 | 13.4716 |
| 180.0000 | 0.6000 | 18.0000 | 13.4722 |
| 730.0000 | 1.0000 | 6.0000 | 13.4795 |
| 180.0000 | 1.0000 | 2.0000 | 13.4811 |
| 730.0000 | 1.0000 | 2.0000 | 13.5145 |
| 730.0000 | 1.0000 | 54.0000 | 13.5208 |
| 180.0000 | 0.6000 | 2.0000 | 13.5265 |
| 365.0000 | 1.0000 | 54.0000 | 13.5505 |
| 730.0000 | 0.6000 | 54.0000 | 13.5629 |
| 365.0000 | 0.6000 | 54.0000 | 13.5953 |
| 180.0000 | 1.0000 | 54.0000 | 13.6162 |
| 180.0000 | 0.6000 | 54.0000 | 13.6451 |

Winner: half-life 365 d, carry 0.6, lambda 6, RMSE 13.3952. Edges of the grid hit by the winner: season carry (lowest value in the grid) (the grid is not extended afterwards).

T1 winner against Bt2, paired on identical games: RMSE 13.3952 vs 13.5393; mean squared-error gain 3.8816 (95% CI 1.0110 to 6.7483); improved in 71% of tune seasons. The T1 winner was selected on these same seasons, so this gain is optimistic by construction; it is NOT evidence of skill (confirm is).

**T2 gate:** point estimate favourable = True, seasons improved 71% (needs >= 70%) -> **MET**.

Total head used by the joint model: **T1(hl=365,carry=0.6,lam=6)**.

## 3. Home and away points

**Home**:

| model | RMSE |
|---|---|
| Bh0 | 10.587 |
| Bh1 | 10.076 |
| joint (T, M) | 9.882 |

Joint vs Bh1: MSE gain 3.8697 (95% CI 2.1068 to 5.6861), improved in 100% of seasons.

**Away**:

| model | RMSE |
|---|---|
| Ba0 | 10.078 |
| Ba1 | 9.573 |
| joint (T, M) | 9.453 |

Joint vs Ba1: MSE gain 2.2886 (95% CI 0.2974 to 4.3013), improved in 86% of seasons.

## 4. Joint predictive distribution: Gaussian against empirical

Expanding out-of-sample residual pool, seasons 2003 to S-1 (sizes: 2009: 1602, 2010: 1869, 2011: 2136, 2012: 2403, 2013: 2670, 2014: 2937, 2015: 3204). Energy score: Euclidean norm in points on (M, T), 64000 common-random-number draws for the Gaussian, exact for the empirical pool.

| family | energy | energy (independent comparator) | CRPS margin | CRPS total |
|---|---|---|---|---|
| gaussian | 12.0839 | 12.0844 | 7.8007 | 7.5445 |
| empirical | 12.0741 | 12.0743 | 7.7966 | 7.5368 |

Empirical against Gaussian: relative energy-score reduction 0.08% (95% CI of the mean difference 0.0003 to 0.0200); better in 71% of seasons; CRPS differences (Gaussian minus empirical; positive = empirical better): margin 0.0040, total 0.0078; mean distance of 50/80/90% margin and total coverage from nominal: Gaussian 0.0100, empirical 0.0053.

Tune-stage reading of the adoption rule: gain >= 1%: False; seasons >= 70%: True; CRPS not worse: True; coverage not worse: True. tune-stage reading only; adoption needs the confirm window as well (sections 6.3, 14: G3 first), so the default stays Gaussian.

Coverage of central intervals (share of games inside; nominal in the header), by family:

| family | target | 50% | 80% | 90% |
|---|---|---|---|---|
| gaussian | margin | 0.536 (z +3.1 FAIL) | 0.800 (z -0.0) | 0.890 (z -1.5) |
| gaussian | total | 0.502 (z +0.2) | 0.804 (z +0.5) | 0.907 (z +1.1) |
| gaussian | home | 0.496 (z -0.3) | 0.787 (z -1.5) | 0.884 (z -2.2 FAIL) |
| gaussian | away | 0.514 (z +1.2) | 0.811 (z +1.2) | 0.903 (z +0.4) |
| gaussian | joint | 0.506 (z +0.5) | 0.787 (z -1.5) | 0.900 (z +0.1) |
| empirical | margin | 0.515 (z +1.3) | 0.806 (z +0.6) | 0.896 (z -0.5) |
| empirical | total | 0.498 (z -0.2) | 0.803 (z +0.3) | 0.903 (z +0.5) |
| empirical | home | 0.509 (z +0.8) | 0.792 (z -0.9) | 0.888 (z -1.8) |
| empirical | away | 0.515 (z +1.3) | 0.813 (z +1.4) | 0.899 (z -0.2) |
| empirical | joint | 0.506 (z +0.5) | 0.791 (z -1.0) | 0.897 (z -0.4) |

z is the pooled distance from nominal in binomial standard errors; FAIL marks a pooled |z| > 2 or any season |z| > 3 (plan 6.4 J1/J2).

Release gate readings on the tune window (confirm is still to come):

- J1 (H and A interval coverage): gaussian: FAIL; empirical: pass
- J2 (joint-region coverage): gaussian: pass; empirical: pass
- J3 (dependence-preserving joint vs independent marginals, energy score): gaussian: gain 0.0005 (0.00%, 95% CI 0.0000 to 0.0009, seasons improved 86%) -> pass; empirical: gain 0.0002 (0.00%, 95% CI -0.0036 to 0.0041, seasons improved 71%) -> pass
- J4 (implied cov(H, A) inside the bootstrap CI of the observed): implied -1.35, observed -3.80 (CI -8.43 to 0.94) -> pass

### Dependence of the out-of-sample residuals (tune seasons)

- corr(r_M, r_T): 0.045 (95% paired-cluster CI 0.002 to 0.088); Spearman 0.053
- corr(|r_M|, r_T): 0.079 (CI 0.038 to 0.122); corr(r_M^2, r_T): 0.100 (CI 0.062 to 0.138)
- share of r_T > 0 when |r_M| is in the top quartile: 0.547 (overall 0.484)
- corr(r_H, r_A): -0.041 (CI -0.092 to 0.010); cov(r_H, r_A) -3.80

Residual variance by predicted-total tercile:

| tercile | n | var_rt | var_rm |
|---|---|---|---|
| 0 | 623 | 166.927 | 193.967 |
| 1 | 623 | 170.323 | 192.740 |
| 2 | 623 | 200.874 | 197.634 |

Residual variance by weeks into the season:

| bucket | n | var_rt | var_rm |
|---|---|---|---|
| weeks 1-6 | 635 | 168.256 | 184.622 |
| weeks 7-12 | 597 | 184.721 | 191.402 |
| weeks 13+ | 637 | 186.185 | 207.912 |

### PIT histograms (share of games per decile of the predictive CDF; flat = 0.100)

| family | target | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | max |dev| (SE) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gaussian | margin | 0.102 | 0.083 | 0.095 | 0.119 | 0.105 | 0.117 | 0.105 | 0.080 | 0.096 | 0.098 | 2.845 |
| gaussian | total | 0.094 | 0.108 | 0.110 | 0.103 | 0.109 | 0.101 | 0.097 | 0.089 | 0.087 | 0.102 | 1.920 |
| gaussian | home | 0.100 | 0.101 | 0.113 | 0.106 | 0.097 | 0.103 | 0.093 | 0.092 | 0.082 | 0.113 | 2.614 |
| gaussian | away | 0.089 | 0.113 | 0.103 | 0.108 | 0.108 | 0.097 | 0.103 | 0.101 | 0.079 | 0.100 | 3.076 |
| empirical | margin | 0.103 | 0.085 | 0.102 | 0.110 | 0.102 | 0.103 | 0.096 | 0.101 | 0.106 | 0.091 | 2.151 |
| empirical | total | 0.103 | 0.099 | 0.104 | 0.092 | 0.097 | 0.100 | 0.105 | 0.109 | 0.098 | 0.094 | 1.318 |
| empirical | home | 0.102 | 0.092 | 0.104 | 0.105 | 0.104 | 0.096 | 0.097 | 0.101 | 0.094 | 0.105 | 1.149 |
| empirical | away | 0.096 | 0.097 | 0.095 | 0.101 | 0.119 | 0.091 | 0.108 | 0.105 | 0.096 | 0.090 | 2.783 |

Scores are integers and the forecasts continuous (the empirical CDF is a step function), so mild deviations from flat at the ends are expected; the SE column assumes independent games.

### Against the baselines on equal terms (plan section 7): same families, same kind of out-of-sample residual pool

| comparison | family | CRPS baseline | CRPS candidate | gain | CI low | CI high | gain % | seasons improved % |
|---|---|---|---|---|---|---|---|---|
| margin: B0 vs Bm0 | gaussian | 8.4906 | 7.8007 | 0.6899 | 0.5428 | 0.8416 | 8.1255 | 100.0000 |
| margin: B0 vs Bm0 | empirical | 8.4742 | 7.7966 | 0.6775 | 0.5266 | 0.8379 | 7.9951 | 100.0000 |
| total: T1(hl=365,carry=0.6,lam=6) (joint model's head) vs Bt2 | gaussian | 7.6347 | 7.5445 | 0.0902 | 0.0282 | 0.1505 | 1.1810 | 71.4286 |
| total: T1(hl=365,carry=0.6,lam=6) (joint model's head) vs Bt2 | empirical | 7.6245 | 7.5368 | 0.0877 | 0.0256 | 0.1489 | 1.1505 | 71.4286 |
| total: T1(hl=365,carry=0.6,lam=6) (T1 winner) vs Bt2 | gaussian | 7.6347 | 7.5445 | 0.0902 | 0.0293 | 0.1520 | 1.1810 | 71.4286 |
| total: T1(hl=365,carry=0.6,lam=6) (T1 winner) vs Bt2 | empirical | 7.6245 | 7.5368 | 0.0877 | 0.0263 | 0.1482 | 1.1505 | 71.4286 |
| home points: joint vs Bh1 | gaussian | 5.6827 | 5.5835 | 0.0991 | 0.0502 | 0.1510 | 1.7447 | 100.0000 |
| home points: joint vs Bh1 | empirical | 5.6783 | 5.5799 | 0.0984 | 0.0480 | 0.1472 | 1.7331 | 100.0000 |
| away points: joint vs Ba1 | gaussian | 5.4017 | 5.3225 | 0.0792 | 0.0194 | 0.1388 | 1.4665 | 85.7143 |
| away points: joint vs Ba1 | empirical | 5.3970 | 5.3187 | 0.0783 | 0.0224 | 0.1362 | 1.4512 | 85.7143 |

Joint (M, T) energy score: the model against the baseline pair (Bm0, Bt2) with its own pool, paired on identical games:

| family | energy baseline | energy model | gain | CI low | CI high | gain % | seasons improved % |
|---|---|---|---|---|---|---|---|
| gaussian | 12.7118 | 12.0839 | 0.6279 | 0.4977 | 0.7606 | 4.9393 | 100.0000 |
| empirical | 12.6962 | 12.0741 | 0.6221 | 0.4918 | 0.7545 | 4.9000 | 100.0000 |

Positive gain = the candidate scores lower (better). A candidate whose point forecast is the baseline's (for example when T1 does not beat the baseline on tune) shows a gain of exactly zero.

## 5. Win probability

| model | log loss | Brier | calibration slope | intercept |
|---|---|---|---|---|
| B0 margin head, gaussian family | 0.6215 | 0.2165 | 1.0938 | 0.0041 |
| B0 margin head, empirical family | 0.6215 | 0.2165 | 1.0454 | 0.0295 |
| B0 logistic classifier (Phase 2) | 0.6213 | 0.2164 | 1.0595 | -0.0340 |

Temperature rule: a scalar temperature is allowed only if the tune slope is outside [0.9, 1.1]; the Gaussian-family slope is 1.094 -> **temperature NOT needed**.

## 6. Market, descriptive upper bound (never used for selection)

Lines exist for 1869 of 1869 tune games; the market's capture time is unknown (likely closer to kickoff than the 90-minute model cutoff), so it is a context benchmark. Positive gain = the model's squared error is lower.

| target | n | RMSE model | RMSE market | MSE gain (model - market) | CI low | CI high |
|---|---|---|---|---|---|---|
| margin | 1869 | 13.950 | 13.715 | -6.517 | -10.727 | -2.563 |
| total | 1869 | 13.395 | 13.297 | -2.633 | -5.505 | 0.092 |
| home | 1869 | 9.882 | 9.758 | -2.445 | -4.226 | -0.655 |
| away | 1869 | 9.453 | 9.340 | -2.130 | -3.813 | -0.510 |

Win probability log loss on 1852 games: model 0.6211, de-vigged market 0.6074.

## 7. Shuffled-outcome placebo

Each placebo permutes (home score, away score) pairs within season, seeded. Margin: B0 is refitted on the permuted labels (200 permutations). Totals: the T1 winner and the best baseline are REBUILT from the permuted history (ratings, baselines and outcomes all from permuted results; 200 permutations). Margin: a constant is optimal when nothing predicts the result, so B0's placebo gain is at or below zero and a real gain must clear it. Totals: the placebo null is NOT zero. On shuffled results a more heavily regularised head beats a less regularised one (a strongly shrunk T1 against a baseline that carries team deviations), so the real T1-against-baseline gain is to be read against the placebo distribution, and a real gain at or below the placebo's is explained by regularisation alone, never by team information. This is a SANITY AND LEAK CHECK, not a significance test: the T1 winner and the best baseline are held fixed (no re-selection over the 24 configurations inside a placebo), so the share of placebos at or above the real gain is not a p-value.

| comparison | real MSE gain | placebo mean | placebo 95th pct | placebo max | share of placebos >= real |
|---|---|---|---|---|---|
| margin_B0_vs_Bm0 | 35.3030 | -0.4877 | 0.1967 | 0.8043 | 0.0000 |
| total_T1_vs_best_baseline | 3.8816 | 3.1562 | 4.3852 | 5.4265 | 0.1900 |

## 8. Pre-declared definitions the owner may overrule before confirm is touched

All were committed (`config/phase3.toml`, `docs/PHASE3_PLAN.md`; the git history dates each) before any tune number existed, including the pre-scoring amendments listed in plan 7.1: the Gaussian is centred at mu plus the pool mean with pool covariance (ddof 1); win probability uses the integer-lattice continuity correction; energy score in unscaled points (Gaussian: 64000 antithetic whitened draws and the exact pair term); empirical joint region by Mahalanobis distance of pool pairs; baselines Bm0/Bt0/Bh0/Ba0 from 1999, Bt1 trailing three seasons, Bt2/Bh1/Ba1 shrink n/(n+8) with the 36-hour availability rule; T1 read out directly (no recalibration layer), max_seasons_back 4; total head = T1 only if its tune RMSE is below the best baseline's; placebo = within-season pair permutation.

## 9. Caveats stated plainly

- The T1 configuration was selected on these same tune seasons (24 configurations), so every tune-window number involving T1 is optimistic by construction; confirm is the clean test.
- The warm-up residual pool (2003-2008) and, for later tune seasons, the pool seasons inside the tune window use T1 with hyper-parameters chosen on the tune window: a mild selection effect on the family comparison, to be re-checked on confirm.
- Totals are mostly noise: a model that beats the constant by a few hundredths of a point of RMSE is not a model with a demonstrable edge. The decision rests on confirm.
- The empirical family does not reproduce key-number clumping (plan 7.1 item 12); expect no advantage from that source.
- Coverage z-scores assume independent games (the plan's J1/J2 rule); games within a week share weather and officiating, so the true standard errors are somewhat larger.
- The market's capture time is unknown; it is shown as an upper-bound context benchmark and played no part in any choice.

## 10. What the owner decides at G3

Whether to open the confirm window (`g3_cleared = true`), after which each of the six K3 comparisons may be scored once. The T1 winner configuration is committed in `config/phase3.toml` before that.

**Design question for the owner (the rule was NOT changed by this study).** The pre-declared J3 gate asks that the dependence-preserving joint score be no worse, as a POINT ESTIMATE, than the independent-marginals comparator. If M and T are in truth independent, a correct joint model has an expected gain of zero, so the gate then fails about half the time by chance alone (a synthetic check with independent residuals gave a small negative gain with a confidence interval below zero and 0% of seasons improved). Options: keep the rule as written, adopt a stated non-inferiority margin, or make J3 report-only. The owner decides before confirm; this report only flags it.
