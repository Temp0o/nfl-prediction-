<!-- Agent A4 (round 3) statistical advisor memo, integrated by the lead after reading it. No model was fitted to real outcomes and no outcome metric was computed: noise estimates come from the spread of saved per-game differences on tune, effect sizes from numbers already published, the rest from synthetic arithmetic. Script references are the agent's scratch files (not kept in the repository). -->

# A4 statistical advisor memo: evaluation power, evaluation route, architecture, challengers (2026-12-16)

Independent advisor, fresh context, read-only on the repository. The assigned commit was `475aa34`. While I worked the lead committed up to `6f608b1`: docs, plus input validation in `nflpred/evaluation/power.py`, `prospective.py` and `straight_up.py`. `PLANNING_SD` (0.0474) and the 1,770 figure are unchanged. I read the round-3 research and data-audit notes from those commits as context.

Scripts and outputs are in this folder. **No model was fitted to real outcomes, and no log loss, accuracy or Brier was computed for any model on any season.** From the saved tune per-game files I computed only standard deviations of paired differences, RMS logit differences and pick-discordance rates (the last two use no outcomes). Every effect size below is a number already printed in the docs. Game counts come from schedule columns only.

Disclosure: I saw the legacy results table in `README.md` (dev and holdout rows, including always-home for 2020-26). Nothing was chosen or computed from it; it is cited only as an exposure of confirm.

## Summary

The noise in a paired log-loss comparison is set by how far the challenger moves from the comparator: Var(d) = π(1−π)(Δlogit)² exactly, so σ ≈ 0.465 × RMS Δlogit (checked on 21 saved pairs to within 3%; median cluster design effect 1.07). The expected gain of a fitted nested challenger is (β−½)σ², where β ≈ 1 when its moves are right, so detection needs (β−½)σ ≥ 2.49/√n. On confirm (≈1,619 non-tie games) the minimum detectable effect is 0.0017-0.0038 log loss at K=1 for typical challengers (up to 0.0043 at K=2; 0.0052 for a mover the size of R2), about 0.2-0.4 accuracy points at 0.10 points per 0.001. After shrinking the tune estimates, every candidate on file falls below that (F1 ≈ 0.0011-0.0020, B0+F1+F9 "C1" vs B0 ≈ 0.0018-0.0024, C1 vs F1 ≈ 0.0005), and R2's large moves are mostly noise (β 0.66 ± 0.28), so realistic power is 10-50% on every route. The only channel that could move predictions far enough to matter is pregame quarterback availability, and no retrospective window can test it fairly: there are no timed injury reports before 2010, W2 exposed the starter model on confirm, and timely depth-chart capture exists only from 2025. Recommendation: route (c), with neither 2005-08 nor a confirm challenger family and no waiver spent. Put one challenger, "QB+", into the single shadow slot before 2027 week 1: the frozen C1 with timely QB inputs through F9's existing column and an intercept-only home-advantage offset (half-life 4 seasons). Pre-declare margin CRPS as the primary metric, which is worth ×1.3-1.6 in games. For the 65% target none of this matters much: B0's planning prior is 64.9-65.4%, every model change on offer is worth ≤0.3 points, and under "missing counts as wrong" each 1% of 2027 games without a qualifying entry costs about 0.65 points, so coverage matters about three times more than any challenger.

---

## Q1. Minimum detectable effects

**Sample sizes.** Counted from the schedule columns of `data/raw/games.csv` (season and game_id only; no scores read). Non-tie counts are estimated at the tune tie rate of 3 in 1,869.

| window | games incl. ties | non-tie (planning) |
|---|---|---|
| confirm 2016-21 | 1,622 (267×4 + 269 + 285) | ≈1,619 |
| backcast 2005-08 | 1,068 | ≈1,066 |
| prospective 2027-28 | ≈570 (2 × 285) | ≈570 |
| Look-2 | 1,770 | 1,770 |

**Noise, from the saved files** (`q1_noise.py`, output `q1_noise_output.txt`). Columns:
- σ_clu: the per-game SD that carries the (season, week) clustering;
- σ_pub: the SD implied by the published 95% interval;
- σ_pred: computed without outcomes.

| pair | RMS Δlogit | σ_pred | σ_clu | σ_pub | pick discordance |
|---|---|---|---|---|---|
| C1 (F1+F9 joint) vs F1 | 0.055 | 0.026 | 0.027 | 0.026 | 2.9% |
| C2 blend vs F1 | 0.056 | 0.026 | 0.026 | 0.026 | 2.6% |
| F6 vs B0 (lowest of F1-F10) | 0.068 | 0.032 | 0.031 | 0.031 | 2.3% |
| F9 vs B0 | 0.071 | 0.033 | 0.035 | 0.034 | 3.0% |
| F1 vs B0 | 0.101 | 0.047 | 0.048 | 0.047 | 3.4% |
| F9 vs F1 | 0.112 | 0.052 | 0.052 | 0.052 | 4.1% |
| C1 vs B0 | 0.126 | 0.058 | 0.061 | 0.061 | 4.8% |
| F10 vs B0 (highest of F1-F10) | 0.143 | 0.066 | 0.070 | 0.069 | 3.0% |
| R2 C vs F1 | 0.174 | 0.081 | 0.084 | 0.083 | 6.1% |
| R2 C vs F1, 2011-15 only | 0.206 | 0.096 | 0.100 | n/a | 8.6% |
| R2 C vs B0 | 0.199 | 0.092 | 0.097 | 0.096 | 7.3% |

- **How σ depends on disagreement.** The per-game log-loss difference is linear in y. So Var(d | p, q, π) = π(1−π)(logit q − logit p)² holds exactly, and σ ≈ √E[p(1−p)Δlogit²] ≈ 0.465 × RMS Δlogit.
  - The realised ratio across the 21 pairs is 0.449 to 0.475.
  - The cluster design effect (variance) is 0.94 to 1.25, median about 1.07. Plan with σ_eff ≈ 1.03 × σ_pred.
  - **σ can be computed for any frozen challenger before a single outcome exists.** That makes it a legitimate pre-screen (Q5).
- **Gain is tied to distance** (`q_synth.py` §1, checked by simulation). With d = LL_challenger − LL_comparator and the true logit correction δ* regressed on the challenger's move δ with slope β:
  - improvement = (β − ½)σ²;
  - the per-game signal-to-noise ratio is μ/σ = (β − ½)σ;
  - a challenger whose move is exactly right (β = 1) gains σ²/2, and the best rescaling of its move gains β²σ²/2.

  So a challenger that barely moves predictions cannot gain much, and a challenger that moves them a lot must be right (β ≈ 1) to gain anything.

**MDE (log loss), one-sided α 0.05, power 0.80, σ_clu** (`q1_mde.py`, output `q1_mde_output.txt`). For K = 2 the alpha is planned at 0.025 (Bonferroni). Holm's step-down adds only a few points of power when both challengers are real. The implied accuracy uses 0.10 points per 0.001.

| comparison (σ) | confirm K=1 / K=2 | backcast 2005-08 | prospective 2027-28 | Look-2 |
|---|---|---|---|---|
| vs F1, small increment (0.027) | 0.0017 / 0.0019 (0.2 pt) | 0.0020 / 0.0023 | 0.0028 / 0.0031 | 0.0016 / 0.0018 |
| vs B0, F9-like (0.035) | 0.0021 / 0.0024 | 0.0026 / 0.0030 | 0.0036 / 0.0041 | 0.0020 / 0.0023 |
| vs B0, F1-like (0.048) | 0.0030 / 0.0033 (0.3 pt) | 0.0036 / 0.0041 | 0.0050 / 0.0056 | 0.0028 / 0.0032 |
| vs B0, C1-like (0.061) | 0.0038 / 0.0043 | 0.0047 / 0.0053 | 0.0064 / 0.0072 | 0.0036 / 0.0041 |
| vs F1, R2-like (0.084) | 0.0052 / 0.0059 | 0.0064 / 0.0072 | 0.0088 / 0.0099 | 0.0050 / 0.0056 |
| μ/σ needed (K=1 / K=2) | 0.062 / 0.070 | 0.076 / 0.086 | 0.104 / 0.117 | 0.059 / 0.067 |

- **Accuracy mapping** (outcome-free; B0's own predicted-probability distribution; the challenger holds extra margin information; `q1_mde.py` §C). Each 0.001 of log loss is worth 0.096 to 0.101 accuracy points, at every gain size from 0.0004 to 0.023. This confirms the earlier advisor's 0.1. Pure recalibration is worth 0 points, because it changes no pick.
- **Testing accuracy directly is hopeless.** The per-game SD of an accuracy difference is about √(discordance), 0.15 to 0.29. For F1 vs B0 (3.4% discordance) the accuracy MDE on confirm is about 1.1 points, against about 0.3 points through log loss: roughly 14 times the sample for the same effect.
- **The tune estimates are inflated.**
  - The implied β̂ values (`q1_mde_output.txt` §B; SE(β̂) = 1/(σ√n)):
    - F1: 1.72 ± 0.48;
    - F9: 2.01 ± 0.67;
    - C1 vs F1: 2.17 ± 0.86;
    - C1 vs B0: 1.57 ± 0.38;
    - R2: 0.66 ± 0.28;
    - the unselected Phase 2 family (F1-F10): mean 0.49, between-group SD 0.73.

    A fitted challenger whose information is stable should have β of about 1 to 1.3, the upper end from C = 0.05 shrinking a collinear increment.
  - Empirical Bayes over the K = 10 family gives:
    - **F1 0.0011 to 0.0020** (published 0.0028);
    - F9 about 0.0010;
    - C1 vs B0 about 0.0018 to 0.0024;
    - C1 vs F1 about 0.0005.
  - So the plan's "80% at 1,770" for F1 is the optimistic end. The likelier figure is 35% to 55%.

## Q2. Is a new challenger worth a slot, and which route?

**Power for realistic true effects** (K=1 / K=2; `q1_mde_output.txt` §D):

| case | confirm | backcast | 2027-28 | Look-2 | games for 80% |
|---|---|---|---|---|---|
| F1 vs B0, tune estimate 0.0028 | .76/.65 | .60/.48 | .40/.29 | .79/.69 | 1,809 |
| F1 vs B0, shrunk 0.0020 | .51/.38 | .38/.27 | .25/.16 | .54/.41 | 3,629 |
| C1 vs B0, shrunk 0.0024 | .48/.36 | n/a (F9 all missing before 2010) | .24/.16 | .51/.39 | 3,901 |
| C1 vs F1, tune estimate 0.0012 | .56/.44 | n/a | .28/.19 | .59/.47 | 3,081 |
| C1 vs F1, shrunk 0.0005 | .17/.10 | n/a | .11/.06 | .18/.11 | 20,389 |
| R2 vs F1, tune estimate 0.0011 | .13/.08 | n/a | .09/.05 | .14/.08 | 36,182 |

**What the near-0.001 results mean.**
- They are what the distance allows, not bad luck. C1's published 0.0012 over F1 is above its β = 1 ceiling of about 0.0004 (β̂ 2.17), so noise inflated it. R2's 0.0011 is below its own ceiling of 0.0035, because most of its moves are wrong.
- C1's increment over F1 moves predictions by RMS 0.055 logit, so even a perfect move gains only about 0.0004 to 0.0007.
- R2 moves predictions by 0.17 logit, but with β of about 0.66.
- **A new challenger deserves a slot only if its outcome-free σ against the comparator is at least about 0.08 to 0.12 (RMS move ≥ 0.17 to 0.27 logit) and there is a first-principles reason to expect β ≈ 1** (`q1_mde_output.txt` §E). No challenger on file qualifies.
- Of the classes in Q4, only pregame QB availability plausibly does. Its potential is about 25% of games with one side affected × a 0.3 to 0.5 logit move, giving RMS about 0.15 to 0.2 and σ about 0.07 to 0.09. That is a planning assumption, not a measurement.

**Routes compared** (costs as asked):

| | (a) 2005-08 one-time development window | (b) up to 2 challengers in the confirm family | (c) neither; prospective from 2027 |
|---|---|---|---|
| n / MDE (F1-like) | 1,066 / 0.0036 | 1,619 / 0.0030 (K=1) | 570 then 1,770 / 0.0050 then 0.0028 |
| Channels it can test | Score and rating challengers only. No timed injury reports before 2010, so QB and injury features are all missing. Home advantage was stable then, so a drift fix can show only its cost | All, but each is contaminated (next row) | All, cleanly; the QB channel with timely capture only here |
| Exposure | Nearly clean: 2003-08 residuals were pool members; 1999-2008 outcome shapes were inspected | Several sources (below) | None |
| Era and training | 2005 trains on 1999-2004 only (about 1,580 games). Each extra parameter costs about 1/(2n) ≈ 0.0003, against 0.00007 for a 2027 artifact, so it penalises richer challengers. It also measures a different era. Elo burn-in itself is finished by about 2002 | Comparable to 2027 | Exact target |
| Waiver or rule change | Waiver of "warm-up never scored" (D7 option B). A pass only earns a validation slot, and validation power is about 0.2 | Family declared before `g3_cleared`. Must be its own family: merging into K3's Holm hurts both | None (decision 8 already) |
| Power for the best realistic candidate | about 0.38 (F1 only) | about 0.48 (C1 vs B0, contaminated), 0.17 (C1 vs F1) | about 0.5 at Look-2. With the Q5 measures, about 0.6 to 0.7 |
| Selection risk | As a development window it is a smaller tune: even less able to choose | Low if frozen | None |

Exposure of confirm under (b):
- W1 showed a score-margin rating beating Elo there in 6 of 6 seasons. That taints F1, C1 and any margin-rating challenger.
- W2 exposed the expected-starter model (QB challengers).
- The legacy table in `README.md` and the public literature show the post-2019 drop in home advantage (drift challengers). This is an exposure, not an input.
- Seasons 2016-19 are the v0 design window. Of the Elo constants, the margin multiplier and 538's flat home advantage of 65 are confirmed in the research doc; K = 20 and 1/3 reversion as 538's values are UNVERIFIED. The README says "defaults kept" after a tuning attempt (line 196). Their shared effect cancels in challenger-minus-B0 differences, so this exposure is weaker than the lead's documents suggest.

**Recommendation: (c).**
- If the owner still wants one retrospective look, (b) restricted to one frozen challenger, in its own family, reported as an estimate, beats (a). (a) costs a waiver, cannot test the channel that matters, and is biased against richer models.
- **Disagreement with the lead's framing.** Treating "promote only after a one-sided α 0.05 pass" as the only path means no realistic challenger is ever adopted: 80% power needs about 3,600 to 3,900 games for the best candidates.
- The question of which model to publish can be separated from the claim. For example, pre-declare that at Look-2 the published model switches if the challenger's point estimates favour it on both log loss and margin CRPS, while the claim labels stay as designed. The stake is ≤ 0.2 to 0.3 accuracy points, so this is the owner's call, not a strong recommendation.

## Q3. Structural weaknesses of B0 and F1, argued without new outcome analysis

| weakness | first-principles size (log loss; accuracy) | can it reach the Q1 MDE? |
|---|---|---|
| **No pregame QB availability.** B0 has no QB term; F9 is only a linear expected-value term fed by Wednesday to Friday reports | Market gap 0.0135. The v0 oracle-starter ceiling was 0.0033 (flag formulation). The move potential (σ 0.07 to 0.09) allows 0.0025 to 0.004 at β = 1, about 0.25 to 0.4 points | **Yes: the only one**, and only prospectively with timely capture |
| Constant home advantage: the training window expands from 1999 with equal weights, so the 2027 artifact uses the 1999-2026 average | A 0.05/0.10/0.15 logit error costs 0.0003/0.0011/0.0025 (0.03/0.11/0.25 points; `q_synth_output.txt` §2a). But what can be recovered is less: an intercept-only recency refit nets −0.0001 to +0.0011, central about +0.0004. **Fully recency-weighted training is net negative** (variance cost 0.0007 at H = 4; `q3_hfa_output.txt`). The lead's 0.0003 is about right in size, though the error itself is larger than 0.05 and the mechanism must be intercept-only | No |
| Calibration slope 1.06 (tune; 1.094 for the joint model, CI 0.95 to 1.25) | 0.0002 at 1.06, 0.0005 at 1.094; accuracy 0. C = 0.05 accounts for about 2% to 3.5% of the compression (shrinkage factor 0.966 to 0.98 for n = 2,600 to 4,500) | No. Even its sign is uncertain |
| Elo constants "inherited from 2010-19" | The margin multiplier ln(\|m\|+1)·2.2/(0.001Δ+2.2) and 538's flat home advantage of 65 are confirmed in `docs/research/RESEARCH_2026-12-15.md`; K = 20 and 1/3 reversion as 538's values are from memory (UNVERIFIED). B0 uses 55 instead of 65. The README records a tuning attempt with "negligible gain, so defaults kept", so in-sample optimism is about 0. The classifier relearns home advantage through its intercept and neutral-site term. Re-processing the same scores (state-space, Kalman) moves little: round 3 found a tuned Kalman filter has week_sd ≈ 0, which is roughly F1 | No |
| Season boundary: a uniform 1/3 reversion, no offseason information, the same slope in week 1 as in week 15 | The predictive-variance lever (round-3 "Spec A") has a hard ceiling of **about 0.0001** (0.000125) even with a 9-point preseason rating SD (`q_synth_output.txt` §2c). I disagree with making it the one new test. The real offseason signal is QB change, which is the QB channel | No |
| Median imputation plus indicators | In B0 only `indoor_prior` is ever missing. Rest and stadium id are never missing in the source for 1999-2026 (checked on schedule columns). The indicator marks a venue's first game, so it mixes 1999 home openers (home advantage applies) with new international venues (neutral). That is a few games a season: negligible, but a semantic flaw. **For new groups whose data begin on a date, the indicators act as era dummies** (the R2 diagnostic) and mimic drift. Rule: no missing indicator for a feature whose missingness is era-confined; use a covered-era-only fit or fill structurally | No (B0). It is a design hazard for new challengers |
| Classifier fitted on the binary outcome although margins exist | Estimation cost is about k/(2n·0.59) at n ≈ 7,500, so about 0.0002 is recoverable. The margin head's probability was 0.6216 vs 0.6213 | No |
| Elo burn-in and new teams at 1500 | Rows from 1999 are 1/28 of 2027 training: negligible. Matters only for (a) | No |

All non-QB items together come to about 0.0005 to 0.0015 log loss (≤ 0.15 points). Each is below every MDE in Q1.

## Q4. Candidate classes: prior gain against B0+F1, and cost

The bound on the prior comes from the distance budget: gain ≤ β²σ²/2, with σ the outcome-free disagreement.

| rank | class | prior gain vs B0+F1 | accuracy | build cost | where testable | verdict |
|---|---|---|---|---|---|---|
| 1 | **QB availability and value** (538-style: expected starter from timestamped depth charts and injury reports, QB value in points, offseason QB change) | 0.001 to 0.0025 prospectively. Historically F9's increment over F1 is about 0.0005 to 0.001 after shrinkage | 0.1 to 0.25 pt | Medium to high. The F9 pieces exist; capture cadence C3 is needed | Prospective only | **Build** |
| 2 | **Home-advantage drift**, intercept-only recency offset | −0.0001 to +0.0011 (central 0.0004) | ≤ 0.1 pt | Very low (about 30 lines) | Prospective only | **Build, folded into 1** |
| 3 | Recalibration (temperature, or a larger C) | 0.0002 to 0.0005 | 0 | Very low | — | Skip: sign uncertain, accuracy unchanged |
| 4 | Preseason priors (roster, coach, QB continuity) | 0.0004 to 0.0008 without market win totals; the QB part is in 1 | < 0.1 pt | High. Rosters are untimed before 2025 | Prospective | Skip, except its QB part (in 1) |
| 5 | Player-value-weighted non-QB availability | 0 to 0.001. R2 showed β ≈ 0.66 at σ 0.084 | < 0.1 pt | High. Snap counts from 2012 are not point-in-time | Prospective | Skip |
| 6 | Dynamic Bayesian / Glickman-Stern state-space ratings | ≤ 0.0003 to 0.0005. Expected disagreement with B0+F1 is RMS about 0.05, so σ ≈ 0.023 | ≈ 0 | Medium | Rating windows | Skip |
| 7 | Hierarchical (team-specific home advantage, partial pooling) | ≤ 0.0003, with a risk of β < ½ | ≈ 0 | Medium | — | Skip |
| 8 | Stacking and ensembles | ≈ 0. C2 was +0.0002 (null), and C1 is already the stack | 0 | Low | — | Skip |
| 9 | Gradient boosting | < 0. Legacy hgb lost to logistic regression in 11 of 14 configurations; at about 7 near-linear features and n ≈ 7,500 it adds variance | < 0 | Low | — | Skip |

**Recommendation: build two components and register them as ONE challenger, "QB+", in the single shadow slot (K = 1).**
- **Slots.** The ledger has two roles only (`ROLES = ("primary", "shadow")`, `nflpred/predictions/types.py:35`), and D2 allows one shadow slot.
  - QB+ nests F1, so this is D2's "switch to C1" option, extended. F1's own 2032 test is given up.
  - Nothing official is lost: no official shadow-paired game exists yet while issuance is held.
  - Keeping F1 as well would need a third ledger role (new code) and an owner decision. Its test would then come second in a fixed sequence (Holm over two needs ×1.27 the games).
- **QB+ is built on C1, which did not meet R1's pre-registered rule.** Registering it is the owner's call under D2, as the R1 pre-registration allows. It is not a promotion.
- Component 2 alone is undetectable (σ²/2 ≈ 0.0001 to 0.0006), so it should not take its own slot.

How each setting is fixed without data:
1. **Base:** R1's C1 exactly as frozen (B0+F1+F9: Phase 2 frozen F1 ridge constants and F9 definition, `logreg_factory`, C = 0.05, the B0 imputer). Nothing re-chosen.
2. **QB inputs:** F9's frozen column, definition and value scale, unchanged.
   - Timely capture (C3(a)) changes only how fresh the inputs are.
   - At most one addition: a depth-chart override of which QB is the expected starter, inside F9's existing expected-starter step, with no new column and no indicator. Wording fixed now: "QB1 on the last timestamped depth-chart snapshot before the cutoff, unless that player is listed Out or Doubtful at the cutoff, in which case QB2". It applies wherever a timestamped snapshot exists (2025-26 training rows, 2027+ serving); otherwise F9's existing rule applies.
   - The QB coefficient is fitted inside each training fold only. No grid.
   - **Disclosed train/serve skew:**
     - the injury basis is `source_timestamp` for 2010-24, but untimed for 2009, 2025 and 2026 (2025-26 timing is lost for good: round-3 data audit F1), and `first_seen_live` from 2027;
     - depth charts are timestamped only from 2025, which gives 956 games of history.
     - So F9 carries more information in 2027 than in its training average. The fitted coefficient will under-react (β > 1), which is the conservative direction.
   - If the owner prefers zero skew, drop the override. QB+ is then C1 plus the offset, fed by timely injury capture.
3. **Home-advantage offset:** fit the model with equal weights as now, then refit only the intercept on the training rows, holding the other coefficients as an offset, with season weights 2^(−k/4).
   - H = 4 seasons minimises the maximum regret over prior scenarios, using no outcomes: no change; a step of 0.05, 0.10 or 0.15 logit 3 or 7 seasons ago; a linear drift. Regret ≤ 0.0001 (`q3_hfa.py`).
4. **Exclude:** recalibration, any change of C, cleaning QB effects out of past margins (round 3 measured a gain of 0.045 margin RMSE points even with the leak), and team-specific home advantage. Each is worth less than 0.0003 and adds a risk of bugs.
5. **Gate before registering** (outcome-free, on 2026 games where timestamped depth charts exist):
   - Compute σ_pred(QB+ vs C1), the increment from timely QB inputs.
     - If it is below about 0.02 (maximum gain β²σ²/2 ≈ 0.0002 at β = 1), the timely-QB part adds nothing measurable. Register C1 plus the offset, without the depth-chart dependence.
   - Report σ_pred(QB+ vs B0) as a planning power at Look-2 (β = 1):

     | σ | log loss | CRPS |
     |---|---|---|
     | 0.06 | 0.35 | 0.45 |
     | 0.08 | 0.52 | 0.65 |
     | 0.10 | 0.68 | 0.81 |

   - QB+ inherits C1's σ of about 0.061 against B0, so a gate against B0 alone would pass trivially.
6. **Register before 2027 week 1.** The hash, primary metric (E2) and Look-2 rule are fixed in a committed pre-registration.

## Q5. More power from authorised data, without selection

1. **Margin-based proper scores (the largest gain).**
   - Under a Gaussian margin, the sign keeps φ(z)²/(Φ(1−Φ)) of the information about a location shift. Averaged over B0's games this is 0.586, so the margin is worth 1.71 times the games.
   - Simulated paired tests (`q_synth_output.txt` §3), as an effective-n multiplier against binary log loss:

     | margin noise | log score | squared error | CRPS |
     |---|---|---|---|
     | Gaussian | ×1.65-1.74 | ×1.63-1.73 | ×1.57-1.68 |
     | integer margins | ×1.37-1.56 | ×1.37-1.54 | ×1.32-1.49 |
     | t₅ tails | ×0.93-0.98 (gain lost) | ×0.95-0.99 (gain lost) | ×1.28-1.34 |

   - **Use CRPS: ×1.3 to 1.6.**
   - Evidence already on file (`screening.md`, 10 groups; `q5_onfile_output.txt`):
     - the mean z² of the margin squared-error test is 1.62 times that of the log-loss test (1.31 without F10);
     - the two tests agree in sign in 8 of 10 groups;
     - F1 itself was weaker on margins (z −1.96 vs −2.55). That is one realisation, from a different model head.
   - What it buys: the Look-2 MDE shrinks by 12% to 21%, or Look-2-level power arrives at about 1,100 to 1,350 games (about 2030 to 2031 instead of 2032).
   - Conditions:
     - pre-declare it before any shadow result is read. It is implementable without a schema change: every ledger entry, primary and shadow, already stores `margin_mean` and `margin_sd` (`types.py:119-120`; `engine.py:179`; `ledger.py:277`), so the Gaussian CRPS is computable from the ledger;
     - keep log loss as a no-worse co-condition, so that the published `p_home_win` cannot get worse;
     - not on confirm for Elo or ridge models (W1 exposed their margin scale and bias).
2. **One combined challenger, or a fixed sequence instead of Holm.** Holm or Bonferroni over two inflates the MDE by ×1.127, which is ×1.27 in games. With the single shadow role, K = 1 anyway.
3. **Pre-declared annual looks with O'Brien-Fleming-type spending** (570, 1,140, 1,770 games; boundaries z 3.25, 2.18, 1.69). Power is unchanged (0.795 vs 0.80). The expected number of games used drops to 1,480 (true effect at 80% power) or 1,640 (at 50%) (`q5_seq_output.txt`). This is a small gain, and it would need F1's "no interim look" rule amended.
4. **Outcome-free σ screening.** It saves slots rather than adding power: a challenger whose σ²/2 is below the MDE cannot succeed, and σ can be monitored on live predictions every season without revealing any result.
5. **Not legitimate, or no gain:**
   - market lines as a control variate (that makes the market an evaluation input, and no covariate has a known mean);
   - EPA-based "deserved margin" surrogates (they change the estimand; diagnostics only);
   - early-cutoff duplicates (no independent information);
   - totals and home or away points (no win information beyond the margin).

## Q6. Draft addition to docs/OWNER_DECISIONS.md

> ## E. How new challengers can be judged (statistical advisor A4, 2026-12-16)
>
> **Background.** How much noise a comparison carries depends on how far a challenger's predictions move away from B0's.
> - Every candidate on file moves them too little, or in the wrong places, to be detected on any window available before 2032. The realistic gains are:
>   - F1: about 0.0015 log loss;
>   - F1+F9: about 0.002;
>   - all about 0.1 to 0.25 accuracy points.
> - Only pregame quarterback availability could matter, and it can be tested fairly only from 2027, with timely data capture.
> - Each 1% of games without an official or fallback entry costs about 0.65 points of measured accuracy. That is more than any model change on offer.
>
> | # | Decision | Advisor's recommendation | Cost if you choose otherwise |
> |---|---|---|---|
> | E1 | Route for new challengers: (a) waive "warm-up never scored" and use 2005-08 once; (b) add up to two frozen challengers to the confirm family before `g3_cleared`; (c) neither, and challengers wait for 2027 | **(c).** If you want one retrospective look, choose (b) with one challenger, in its own family, reported as an estimate | (a): a waiver for about 38% power. It cannot test QB or injury challengers (no timed reports before 2010), it trains on 6 seasons, and it measures an older era. (b): 10-50% power, and every credible challenger is pre-exposed there (W1 margin ratings, W2 starter model, public knowledge of the drop in home advantage) |
> | E2 | Primary metric for challenger vs B0 | Margin CRPS, with log loss no worse. Worth about 1.3-1.6 times the games. Fix it before any shadow result is read. The ledger already stores the margin mean and sd for both roles, so no schema change is needed | Keeping log loss alone means Look-2 power stays about 0.4-0.55 |
> | E3 | Multiplicity across challengers | One challenger in the one shadow slot (K = 1). If you later add a second shadow role (new code), test in a fixed sequence, strongest prior first | Holm over two needs about 27% more games |
> | E4 | What goes into the shadow slot before 2027 week 1 (extends D2) | "QB+" replaces F1: the frozen B0+F1+F9 (C1; it did not meet R1's rule, so this is your call, not a promotion), with timely QB inputs through F9's existing column and an intercept-only home-advantage offset (half-life 4 seasons, fixed without data). Before registering, check without outcomes that the timely-QB part moves predictions at all (σ against C1 ≥ about 0.02) | Keeping F1 forgoes the only channel with real potential. Keeping both needs a new ledger role |
> | E5 | (Optional) Which model is published versus what is claimed | You may pre-declare that the published model switches at Look-2 if the challenger's point estimates are better on both metrics, while claim labels keep the strict rule. The stake is at most 0.2-0.3 accuracy points | Under the strict rule alone, no realistic challenger is ever adopted |
>
> Nothing here touches confirm, validation or the ledgers. Every figure comes from saved tune noise estimates, numbers already published, and synthetic arithmetic (`scratchpad/a4_stats/`).

---

### Files (all in `/tmp/claude-0/s/645351307691/scratchpad/a4_stats/`)
- `q1_noise.py` → `q1_noise_output.txt`, `q1_noise_table.csv`, `q1_published_implied_sd.json`: the SDs, outcome-free σ, design effects and discordance.
- `q1_mde.py` → `q1_mde_output.txt`, `q1_mde.json`: the MDE tables, β reading, empirical-Bayes shrinkage, accuracy mapping, route power and required σ.
- `q_synth.py` → `q_synth_output.txt`: the β-identity simulation, the costs of a home-advantage error, slope and predictive variance, and the margin-score efficiency.
- `q3_hfa.py` → `q3_hfa_output.txt`: the half-life chosen without data (intercept-only vs full reweighting).
- `q5_onfile.py` → `q5_onfile_output.txt`: z statistics for margin vs log loss from `screening.md`.
- `q5_seq.py` → `q5_seq_output.txt`: the group-sequential and Holm arithmetic.
