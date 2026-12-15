# Phase 3 G3 report: the tune window (2009 to 2015)

For the owner. This is the gate G3 of `docs/PHASE3_PLAN.md` section 14: the tune-window study is finished, and **nothing in the confirm window (2016 to 2021) has been scored, read or used**. `[gates] g3_cleared` is still `false` in `config/phase3.toml`; nothing past this point runs until you change it. The full numbers are in `experiments/phase3/s5/tune_report.md` (written by the code from `tune_results.json`); this page is the reading of them and the questions they leave you.

## What was and was not touched

- Windows used: tune 2009 to 2015 (1,869 games) scored; warm-up seasons 2003 to 2008 used only as members of the out-of-sample residual pool, never scored or reported. Data were cut at 2015 before anything was built.
- Not used: confirm 2016 to 2021, validation 2022 to 2023, contaminated 2024 to 2025, live 2026. The market lines were read only for the tune seasons, only after the model's numbers existed, only as a benchmark.
- B0 (the official baseline) and the F1 shadow model are unchanged. Both ledgers are byte-identical to before (`primary.jsonl` sha256 starts `2f273e22`, `shadow.jsonl` `1ba23c22`); `official_enabled` is still `false`; no rollout, slate or issue command was run.
- Variants counter: 120 (86 from Phase 2 plus the 34 scored in S5: 8 baselines, 24 T1 configurations, 2 distribution families). Everything added after the independent review (below) re-uses forecasts the study had already produced and adds no variant; the log records the re-run as 0 added.
- The window-use log (`experiments/phase3/window_use.jsonl`) is hash-chained and committed. It also records one interrupted re-run (a container restart killed it before it finished) and the completed ones.

## Results, in the order of the plan

**Margin (B0).** RMSE 13.950 against 15.163 for the constant: a gain of 35.3 in mean squared error (95% CI 28.0 to 42.9), better in all 7 seasons. Refitting B0 on shuffled results never produced a gain above 0.80 in 200 tries. The market's margin is better still (RMSE 13.715; the gap of 6.5 squared points has CI -10.7 to -2.6). B0's margin skill is the one result here that is large, consistent and clearly beyond every placebo.

**Home and away points.** The joint model's derived home and away points beat the best baselines (Bh1 10.076 to 9.882; Ba1 9.573 to 9.453), in 7 of 7 and 6 of 7 seasons. Most of that comes from B0's margin, not from totals.

**Totals (T1).** The T1 grid winner is half-life 365 days, season carry 0.6, lambda 6 (RMSE 13.395). Against the pre-declared best baseline Bt2 (13.539) it gains 3.88 (CI 1.01 to 6.75) and improves 5 of 7 seasons, which is 71.4% against the required 70%. So the T2 gate is **met by the letter**, and the joint model's total head is T1. How much that is worth depends on which yardstick you use:

| T1 winner against | MSE gain | seasons improved | real gain against the fixed-component placebo |
|---|---|---|---|
| Bt0 (constant league level) | 17.98 (CI 12.8 to 23.1) | 7 of 7 | above every placebo (max 2.96) |
| Bt1 (trailing three seasons) | 12.83 (CI 8.4 to 17.5) | 6 of 7 | above every placebo (max -2.2) |
| Bt2 (shrunk team deviations; the pre-declared yardstick) | 3.88 (CI 1.0 to 6.7) | 5 of 7 | inside the placebo range (19% of placebos reach it) |

Against the market's total line (RMSE 13.297) T1 is behind by 2.6 (CI -5.5 to 0.1). T1 closes 17.98 of the 20.60 squared points by which the market beats Bt0, about 87%.

What weakens the Bt2 result, in the report's sections 2a, 2b and 7:

1. **The gate has no slack.** Per-season gains over Bt2 are +7.7, +1.3, -0.4, +12.1, +1.2, +7.0, -1.8: a different sign in any one of the five improved seasons (the smallest gains are +1.2 in 2013 and +1.3 in 2010) would have dropped T2. Treating the seasons as the units, the 95% interval for the mean gain is -0.8 to +8.6.
2. **The selection is optimistic.** Choosing the configuration without the season it is scored on (leave-one-season-out) leaves a gain over Bt2 of 2.39 (CI -0.74 to 5.59) with 4 of 7 seasons improved (57%, below the 70% leg); forward-chained, 1.99 with 2 of 5 seasons. Against Bt0 and Bt1 almost everything survives (16.5 and 11.3).
3. **The grid is a ridge, not a plateau.** The winner and the runner-up (180 days, carry 1.0) differ by 0.0002 RMSE; the third is 0.0105 behind, and only 2 of the 24 are within 0.01. The selection picks different configurations in different held-out seasons.
4. **The placebo null is not zero.** On shuffled results a heavily shrunk T1 beats the less-shrunk Bt2 about as well as it does in reality (placebo mean 3.16; the real 3.88 is inside the placebo range, 19% of placebos reach it), so the fixed-component placebo cannot tell the Bt2 gain from regularisation. The **re-selection** placebo (best of the grid against best of the three baselines, chosen again inside each of 200 permutations) is the null that matches how the winner was found: it has mean -0.40 and maximum 1.21, and none of the 200 reached the real 3.88. It also passes the T2 gate rule in 7.5% of permutations, which is how often the gate would be met with nothing to find.

My reading, which is a judgement and not a computed fact: T1 carries real team-specific information about totals relative to the constant baselines, and the data are compatible with a modest edge over Bt2, but the Bt2 comparison is small, fragile and optimistic, which is exactly what the confirm window exists to resolve. I would not describe T1 as demonstrated skill on tune.

**Joint distribution.** Gaussian (the default) and empirical families have almost the same energy score (12.0839 and 12.0741; a 0.08% reduction for the empirical, against the 1.0% needed to adopt it). Against the baseline pair (Bm0, Bt2) with its own pool, the joint model reduces the energy score by 4.9%, nearly all from B0's margin skill. CRPS gains over the baselines on equal terms: margin 8.1%, total 1.2%, home 1.7%, away 1.5%.

**Calibration.** The Gaussian family's 50% margin intervals cover 53.6% (z +3.1, a real miscalibration) and its 90% home intervals 88.4% (z -2.2); the PIT histogram for the Gaussian margin is not flat (chi-square 26.1 on 9 degrees of freedom, 5% critical value 16.9, an alternating pattern across deciles rather than an end effect). The empirical family passes every coverage check. The residual variance of the total in the highest predicted-total tercile is 1.20 times the lowest; both families use one spread for all games. About thirty pooled z-tests were run, so one or two |z| above 2 are expected by chance; the margin 50% result is not one of those.

**Win probability.** Log loss 0.6211 (Gaussian family), against 0.6074 for the de-vigged market. Calibration slope 1.094, inside the allowed band [0.9, 1.1] by 0.006; its 95% interval is 0.952 to 1.250, so the "no temperature needed" reading rests on a point estimate that settles little.

**Dependence.** corr(r_M, r_T) is 0.045 (CI 0.002 to 0.088), larger in absolute-value terms: corr(|r_M|, r_T) 0.079, corr(r_M^2, r_T) 0.100. Keeping the dependence improves the Gaussian energy score by 0.0005 points (0.004%).

## What I need from you at G3

The pre-declared rules were **not changed** by this study. Four items need your decision, and I recommend answering the first three **before** you open confirm, because answering them afterwards would be a decision made after seeing confirm.

1. **Open the confirm window?** Setting `g3_cleared = true` allows each of the six K3 comparisons to be scored once. The T1 winner is already committed in `config/phase3.toml`. Confirm is the honest test of everything above, including the fragile Bt2 result, so I see no scientific reason to hold it back once items 2 and 3 are settled.
2. **The adoption rule and J1.** The default Gaussian family fails J1 (home/away interval coverage) on tune; only the empirical family passes J1 to J4. But the empirical family can be adopted only for an energy-score reduction of at least 1.0% on tune and confirm, and the tune reading is 0.08%. So unless confirm changes the picture, home/away intervals and joint probabilities stay withheld from official output. Options: keep the rule as written (accept withholding), or amend it so that coverage and PIT calibration, not the energy score alone, can justify the empirical family. I do not recommend deciding this after seeing confirm.
3. **The J3 gate.** J3 asks that the dependence-preserving joint score be no worse, as a point estimate, than the independent-marginals comparator. At a dependence this small the sign of the point estimate is close to a coin flip: an independent reviewer's simulation (not part of the repository, not reproduced here) put the pass rate at about 39% if the true correlation is 0, 82% at 0.045 and 98% at 0.10 for a sample this size. The tune "pass" tells you nothing. Options: keep it, adopt a stated non-inferiority margin, or make J3 report-only.
4. **The drives table (S6).** The plan builds it only if the T2 gate is met, and it was, by the letter. Given how little slack the gate had, you may prefer to wait for the confirm totals before spending effort on a drives table.

What I will not do without your decision: score confirm, build S6, change any rule, enable official issuance, arm a slate or start automation.

## Provenance

- Numbers: run `08073b1cfb46` (the post-review diagnostics, run from a clean tree). Every number of the first run `a0174c41dea5` reproduces exactly in it (1,801 numeric values and every per-game forecast), and an earlier re-run `4bda919c3dac`, superseded only because it did not keep the report's table order, did too. Where only wording changed since, the report text was re-rendered from the saved numbers by `nflpred phase3 render-report`, which reads nothing else.
- Config: `config/phase3.toml`, hash `30246663b269`; recorded tune selection in its `[tune_selection]` section.
- Authoriser: hash-chained, flock-locked, fsynced window-use log; sealed tokens bound to the comparison and candidate; protected windows require the log committed to git first. It guards against accidents and against code in this package, not against someone who edits the code and the log together (stated in the plan, 7.1 item 16 and 8.7).
- Tests: the full suite passed (892) on the authoriser commit; the commits after it re-ran every Phase 3 test file; the final full-suite count is in the last commit message of this branch.
- Independent reviews: the S5 study was reviewed by a fresh-context reviewer, who reproduced every number, found no leak, and required the corrections above (the totals placebo had been over-interpreted; the T2 gate and selection optimism were not quantified); all are in the report. A second review of the new diagnostics and of authoriser v2 is recorded at the end of this file.

There is no user interface in this repository: it is a command-line tool and a library (a service and dashboards are Phase 4, outside this plan). This report and `tune_report.md` are the things to look at.
