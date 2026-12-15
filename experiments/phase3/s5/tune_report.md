# Phase 3 S5: tune-window report (for G3)

Tune window 2009-2015 (1869 games, final cutoff, playoffs and ties included); warm-up residual-pool seasons 2003-2008 were used as pool members only and are not reported as results. Data were cut at the tune window's last season before anything was built: the confirm window (2016-2021), validation, the contaminated seasons and the live seasons were not used by any feature, rating, baseline, pool or score in this report.

Commit `d999a8511a8c` (dirty: False), Phase 3 config hash `30246663b269`, frame hash `c5f78d0ac020394b`. Variants counter (cumulative, Phase 2 + Phase 3): **120**; this study scored 34 (8 baselines, 24 T1 configurations, 2 distribution families); this is a re-run of the first S5 run with diagnostics added after the independent review, and the variants were counted once, at that first run.

Numbers: run `08073b1cfb46` (saved in `tune_results.json`); report text rendered by commit `80e5a51223ad`.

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

**T2 gate:** point estimate favourable = True, seasons improved 5 of 7 (71%; needs >= 70%, that is at least 5) -> **MET**.
The gate is met by the letter of the rule with 0 season(s) to spare: a different sign in 1 season(s) would have dropped T2. Read it together with the per-season gains below.
Total head used by the joint model: **T1(hl=365,carry=0.6,lam=6)**.

### 2a. The T1 winner against each baseline, and season by season

| baseline | RMSE baseline | RMSE T1 winner | MSE gain | CI low | CI high | seasons improved % |
|---|---|---|---|---|---|---|
| Bt0 | 14.0504 | 13.3952 | 17.9817 | 12.8278 | 23.0797 | 100.0000 |
| Bt1 | 13.8658 | 13.3952 | 12.8293 | 8.3587 | 17.4932 | 85.7143 |
| Bt2 (best, pre-declared yardstick) | 13.5393 | 13.3952 | 3.8816 | 1.0110 | 6.7483 | 71.4286 |

Mean squared-error gain of the T1 winner (positive = T1 closer), by tune season, with the Student-t interval over the seasons (the seasons as the units; the game-level CI above asks a different question):

| baseline | 2009 | 2010 | 2011 | 2012 | 2013 | 2014 | 2015 | mean | season-level 95% t: low | high |
|---|---|---|---|---|---|---|---|---|---|---|
| Bt0 | 16.66 | 6.12 | 34.99 | 23.80 | 24.37 | 16.87 | 3.07 | 17.98 | 7.78 | 28.18 |
| Bt1 | 15.78 | 2.64 | 31.30 | 17.03 | 12.21 | 12.42 | -1.58 | 12.83 | 2.99 | 22.67 |
| Bt2 | 7.69 | 1.33 | -0.43 | 12.10 | 1.21 | 7.04 | -1.77 | 3.88 | -0.84 | 8.60 |

Grid flatness: the runner-up is 0.0002 RMSE behind the winner; 2 of 24 configurations (the winner included) are within 0.01 RMSE of it; 19 of 24 beat Bt2. The winner and the runner-up are indistinguishable on tune, so the choice between them carries no information; most of the grid beats the yardstick, so the gain over it does not hinge on one exact configuration.

### 2b. How much of the gain survives choosing the configuration on other seasons

The tune gain above is for a configuration chosen on the same seasons it is scored on. Here the configuration is chosen on OTHER seasons' errors: forward-chained (pick the lowest-MSE configuration on earlier seasons only, at least two; the clean, time-ordered scheme) and leave-one-season-out (pick on all the other tune seasons; their forecasts were fitted on results that include the held-out season, a second-order and inherent overlap). Ties go to the earlier-listed configuration (the pre-declared winner rule breaks ties differently; immaterial here). All forecasts are already out of sample by cutoff; this is a diagnostic added after the independent review, it changes no selection, and the 'in-sample' column is the winner's gain on the same games.

| scheme | baseline | games | in-sample gain, same games | selected-out-of-season gain | CI low | CI high | seasons improved % |
|---|---|---|---|---|---|---|---|
| forward-chained | Bt0 | 1335 | 20.619 | 18.975 | 13.084 | 25.035 | 100.000 |
| forward-chained | Bt1 | 1335 | 14.277 | 12.634 | 7.301 | 18.051 | 80.000 |
| forward-chained | Bt2 | 1335 | 3.629 | 1.985 | -2.836 | 6.552 | 40.000 |
| leave-one-season-out | Bt0 | 1869 | 17.982 | 16.490 | 11.847 | 21.363 | 100.000 |
| leave-one-season-out | Bt1 | 1869 | 12.829 | 11.337 | 7.127 | 15.619 | 85.714 |
| leave-one-season-out | Bt2 | 1869 | 3.882 | 2.390 | -0.742 | 5.588 | 57.143 |

- forward-chained picks (held-out season: half-life/carry/lambda): 2011: 730/1/18, 2012: 730/0.6/6, 2013: 730/0.6/6, 2014: 365/0.6/6, 2015: 365/0.6/6
- leave-one-season-out picks (held-out season: half-life/carry/lambda): 2009: 180/1/6, 2010: 180/1/6, 2011: 730/0.6/18, 2012: 180/1/6, 2013: 730/0.6/6, 2014: 180/1/6, 2015: 365/0.6/6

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

Variance of the total's residual in the top tercile of predicted totals over the bottom tercile: 1.20. Both families use ONE residual spread for every game, so any dependence of the spread on the predicted total shows up as under-coverage in one tercile and over-coverage in another; the report does not model it.

Residual variance by weeks into the season:

| bucket | n | var_rt | var_rm |
|---|---|---|---|
| weeks 1-6 | 635 | 168.256 | 184.622 |
| weeks 7-12 | 597 | 184.721 | 191.402 |
| weeks 13+ | 637 | 186.185 | 207.912 |

### PIT histograms (share of games per decile of the predictive CDF; flat = 0.100)

| family | target | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | max |dev| (SE) | chi-square (9 df) | non-flat at 5% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gaussian | margin | 0.102 | 0.083 | 0.095 | 0.119 | 0.105 | 0.117 | 0.105 | 0.080 | 0.096 | 0.098 | 2.845 | 26.104 | yes |
| gaussian | total | 0.094 | 0.108 | 0.110 | 0.103 | 0.109 | 0.101 | 0.097 | 0.089 | 0.087 | 0.102 | 1.920 | 11.487 | no |
| gaussian | home | 0.100 | 0.101 | 0.113 | 0.106 | 0.097 | 0.103 | 0.093 | 0.092 | 0.082 | 0.113 | 2.614 | 15.799 | no |
| gaussian | away | 0.089 | 0.113 | 0.103 | 0.108 | 0.108 | 0.097 | 0.103 | 0.101 | 0.079 | 0.100 | 3.076 | 16.720 | no |
| empirical | margin | 0.103 | 0.085 | 0.102 | 0.110 | 0.102 | 0.103 | 0.096 | 0.101 | 0.106 | 0.091 | 2.151 | 9.186 | no |
| empirical | total | 0.103 | 0.099 | 0.104 | 0.092 | 0.097 | 0.100 | 0.105 | 0.109 | 0.098 | 0.094 | 1.318 | 4.735 | no |
| empirical | home | 0.102 | 0.092 | 0.104 | 0.105 | 0.104 | 0.096 | 0.097 | 0.101 | 0.094 | 0.105 | 1.149 | 3.986 | no |
| empirical | away | 0.096 | 0.097 | 0.095 | 0.101 | 0.119 | 0.091 | 0.108 | 0.105 | 0.096 | 0.090 | 2.783 | 13.124 | no |

The chi-square column tests the whole histogram against flat (5% critical value 16.92 with 9 degrees of freedom; independent games assumed, so it is somewhat optimistic). Integer scores and the step-function empirical CDF can distort the outermost deciles but not an alternating pattern across the middle ones; a 'yes' is a calibration finding to be read alongside the coverage table, not explained away.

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
The point estimate is 0.006 inside the nearest edge of the band; its 95% cluster-bootstrap interval is 0.952 to 1.250, which extends beyond the band. The rule is applied to the point estimate as pre-declared; the interval says how little that settles.

## 6. Market, descriptive upper bound (never used for selection)

Lines exist for 1869 of 1869 tune games; the market's capture time is unknown (likely closer to kickoff than the 90-minute model cutoff), so it is a context benchmark. Positive gain = the model's squared error is lower.

| target | n | RMSE model | RMSE market | market MSE minus model MSE (positive = model better) | CI low | CI high |
|---|---|---|---|---|---|---|
| margin | 1869 | 13.950 | 13.715 | -6.517 | -10.727 | -2.563 |
| total | 1869 | 13.395 | 13.297 | -2.633 | -5.505 | 0.092 |
| home | 1869 | 9.882 | 9.758 | -2.445 | -4.226 | -0.655 |
| away | 1869 | 9.453 | 9.340 | -2.130 | -3.813 | -0.510 |

Win probability log loss on 1852 games: model 0.6211, de-vigged market 0.6074.

## 7. Shuffled-outcome placebos

Each placebo permutes (home score, away score) pairs within season, seeded. **Margin** (200 permutations): B0 is refitted on the permuted labels and compared with the constant, which is optimal when nothing predicts the result, so B0's placebo gain is at or below zero and a real gain must clear it. **Totals** (200 permutations): from each permuted history everything is REBUILT once (ratings, all 24 T1 configurations, the baselines and the outcomes) and two nulls are read from it. *Fixed components*: the real winner configuration against a baseline, as in the first version of this study. *Re-selection*: the configuration among the grid and the baseline among Bt0/Bt1/Bt2 are chosen AGAIN inside the permutation and the statistic is (best baseline MSE) minus (best configuration MSE): the null that matches the SELECTION PROCEDURE by which the real winner and yardstick were found (not the data: in it no head carries team information). The totals null is NOT zero: on shuffled results a more heavily regularised head beats a less regularised one (a strongly shrunk T1 against baselines that carry team deviations), and the best of 24 configurations beats a fixed baseline by chance. A real gain is therefore read against these distributions; a gain inside them could be produced by regularisation and selection alone, a gain beyond them could not. Both nulls are worlds with NO team signal, so neither isolates the increment of one head that does carry team information over another that also does (T1 over Bt2): the two can point in opposite directions, and both are shown. These are reference distributions and leak checks, not significance tests: a share of 0 means 'below 1/N', permutations are not exchangeable in every respect, and the T1 grid and baselines are a small family.

| comparison | real MSE gain | placebo mean | placebo 95th pct | placebo max | share of placebos >= real | real gain is | share passing the T2 gate |
|---|---|---|---|---|---|---|---|
| margin: B0 vs Bm0 (B0 refitted) | 35.303 | -0.488 | 0.197 | 0.804 | 0.000 | above every placebo | n/a |
| totals: winner vs Bt0, components fixed | 17.982 | -1.342 | 0.688 | 2.957 | 0.000 | above every placebo | n/a |
| totals: winner vs Bt1, components fixed | 12.829 | -6.494 | -4.465 | -2.195 | 0.000 | above every placebo | n/a |
| totals: winner vs Bt2, components fixed | 3.882 | 3.156 | 4.385 | 5.426 | 0.190 | inside the placebo range | 1.000 |
| totals: best of grid vs best baseline, RE-SELECTED in each permutation | 3.882 | -0.399 | 0.412 | 1.210 | 0.000 | above every placebo | 0.075 |

Under re-selection the best total baseline was Bt1 in 200 of 200 permutations. The share of placebos that pass the T2 gate (point estimate favourable AND at least 5 of 7 seasons improved) is the chance of the gate being met by luck with nothing to find: 7.5% when the configuration and baseline are re-selected, 100.0% with the components fixed (the latter is uninformative about this study because the fixed shrunk winner beats the less-shrunk baseline on almost any shuffled data).

## 8. Pre-declared definitions the owner may overrule before confirm is touched

All were committed (`config/phase3.toml`, `docs/PHASE3_PLAN.md`; the git history dates each) before any tune number existed, including the pre-scoring amendments listed in plan 7.1: the Gaussian is centred at mu plus the pool mean with pool covariance (ddof 1); win probability uses the integer-lattice continuity correction; energy score in unscaled points (Gaussian: 64000 antithetic whitened draws and the exact pair term); empirical joint region by Mahalanobis distance of pool pairs; baselines Bm0/Bt0/Bh0/Ba0 from 1999, Bt1 trailing three seasons, Bt2/Bh1/Ba1 shrink n/(n+8) with the 36-hour availability rule; T1 read out directly (no recalibration layer), max_seasons_back 4; total head = T1 only if its tune RMSE is below the best baseline's; placebo = within-season pair permutation.

Added after the independent review of the first version of this report and before any confirm scoring, as diagnostics only (none changes a selection, a gate or a number that existed): the winner against every total baseline, per-season gains and the Student-t interval over seasons (section 2a), season-held-out selection (2b), the grid-flatness counts, the re-selection placebo and the T2-gate pass shares (section 7), the calibration-slope interval, the PIT chi-square column and the tercile variance ratio. They re-use the real-data forecasts the study had already produced and add no model variant; the placebo rows are new fits on 200 PERMUTED histories (every configuration and baseline rebuilt on each), which are not variants on real data.

## 9. Caveats stated plainly

- The T1 configuration was selected on these same tune seasons (24 configurations), so every tune-window number involving T1 is optimistic by construction; confirm is the clean test.
- The warm-up residual pool (2003-2008) and, for later tune seasons, the pool seasons inside the tune window use T1 with hyper-parameters chosen on the tune window: a mild selection effect on the family comparison, to be re-checked on confirm.
- Totals: three layers of tune-window evidence are kept apart in sections 2a, 2b and 7 and should not be merged: the winner's gain over the constant-like baselines (Bt0, Bt1); its gain over the pre-declared best baseline (Bt2), which is small, rests on a thin season count and shrinks when the configuration is chosen on other seasons; and the placebo reference distributions. None of it is out-of-sample skill: confirm is the test.
- The empirical family does not reproduce key-number clumping (plan 7.1 item 12); expect no advantage from that source.
- Coverage z-scores assume independent games (the plan's J1/J2 rule); games within a week share weather and officiating, so the true standard errors are somewhat larger.
- The market's capture time is unknown; it is shown as an upper-bound context benchmark and played no part in any choice.

## 10. What the owner decides at G3

Whether to open the confirm window (`g3_cleared = true`), after which each of the six K3 comparisons may be scored once. The T1 winner configuration is committed in `config/phase3.toml` before that. Three items below are design questions this study surfaced; the pre-declared rules were NOT changed by it.

**1. The T2 gate was met by the letter only.** 5 of 7 seasons improved against a requirement of 5, with 0 to spare. With the configuration chosen on other seasons' errors (2b; the picks differ from season to season), the gain over Bt2 is 1.99 forward-chained (95% CI -2.84 to 6.55; 2 of 5 seasons) and 2.39 leave-one-season-out (95% CI -0.74 to 5.59; 57% of seasons), against 3.88 in sample. The two placebos read in opposite directions: with the components FIXED, the shrunk winner beat Bt2 by at least the real gain in 38 of 200 shuffled histories (placebo mean 3.16, about the size of the real gain) and met the gate in 200; with the configuration and baseline RE-SELECTED, the best of the grid beat the best baseline by the real gain in 0 and met the gate in 15. Neither null isolates T1's increment over a yardstick that itself carries team information (section 7). Under the plan the drives table (S6) follows only if T2's gate is met; whether to proceed on this evidence is the owner's call.

The Gaussian J1 failure is 1 of 6 home/away cells: home 90% (coverage 0.884, pooled z -2.2). About thirty pooled z-tests are reported, so one |z| a little above 2 is expected by chance; the rule is a hard gate nonetheless, and it decides whether home/away intervals and joint probabilities are released.

**2. The default family fails J1 on tune, and the adoption rule does not replace it.** Under the pre-declared rules home/away intervals and joint probabilities are released only if J1-J4 pass; the Gaussian family fails J1 here and the empirical family passes. The empirical family is adopted only for a >= 1.0% energy-score reduction on tune AND confirm (tune: 0.08%), so unless confirm changes the picture H/A/joint outputs stay withheld for the default family. Whether the adoption rule should also weigh coverage and PIT calibration, not the energy score alone, is a design question; it must be answered before confirm is scored, not after.

**3. The J3 gate is weak evidence at this size of dependence.** J3 asks that the dependence-preserving joint score be no worse, as a POINT ESTIMATE, than the independent-marginals comparator. The measured corr(r_M, r_T) is 0.045, so keeping the dependence is worth about 0.004% of the score while estimating a covariance adds noise: at this size of dependence and these game counts a pass is only a few times more likely when the dependence is real than when it is absent, so a pass or a fail on tune is weak evidence either way (pass-rate model, no outcome read: experiments/phase3/s5/j3_pass_rate.py). Options: keep the rule as written, adopt a stated non-inferiority margin, or make J3 report-only. The owner decides before confirm; this report only flags it.
