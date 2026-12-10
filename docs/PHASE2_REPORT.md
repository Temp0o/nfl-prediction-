# Phase 2 report: point-in-time prediction engine

Branch `claude/serene-gauss-rviang`. Nothing is merged into `main`; the owner reviews this branch first. Every number below is reproducible from
the committed code and the files named next to it.

## Bottom line

The engine works: it builds point-in-time features with leakage tests that can fail, evaluates them with multiple-comparison control, and defines
honest references. **No feature group was demonstrated to improve predictions.** The recommended Phase 2 model is therefore the point-in-time
baseline B0 (v0 schedule context + Elo difference, no quarterback term). On the tune window (2009-2015, 1,866 games) B0 has log loss 0.6213 against
0.6211 for the legacy v0 Elo model that peeks at the actual starter (difference -0.0001, 95% interval -0.0034 to +0.0032), so the honest engine
reproduces v0-level skill without using any information that is unknowable at the cutoff.

## What was screened and what happened

Ten comparisons (F1-F10), each group added alone to B0, one shared bootstrap, simultaneous 95% intervals, Holm and max-T adjusted p-values
(`experiments/phase2/screening.md`). **None passed screening on the tune window; the confirm window was never scored for any feature group.**

| group | diff in log loss vs B0 | seasons improved | simultaneous 95% upper bound | Holm p | verdict |
|---|---|---|---|---|---|
| F1 score-margin ridge | -0.0028 | 6 of 7 | +0.0002 | 0.063 | not demonstrated (closest) |
| F9 expected-starter value | -0.0018 | 6 of 7 | +0.0004 | 0.088 | not demonstrated |
| F2 EPA ratings (tagged) | -0.0008 | 5 of 7 | +0.0020 | 1.0 | not demonstrated |
| F3 early-down EPA (tagged) | -0.0003 | 4 of 7 | +0.0028 | 1.0 | not demonstrated |
| F4, F5, F6, F7, F8, F10 | 0.0000 to +0.0016 (none better than B0) | at most 4 of 7 | positive | 1.0 | not demonstrated |

F1 and F9 would have been called significant by an ordinary single-experiment 95% interval; with ten simultaneous comparisons they are not
(requirement R2). F10 (starter uncertainty) made the margin model worse. The EPA question (R1) turned out not to matter for any conclusion: no
EPA-tagged group came near the threshold, and at the rating level EPA ratings were no better than score-based ratings in either window, with no
sign of catching up in later seasons (`experiments/phase2/rating_confirm.md`).

Separate, rating-level evidence (not a feature-group verdict): on 2016-2021 the frozen score-margin ridge rating beat Elo on margin squared error
(-2.91, Holm p 0.039, better in 6 of 6 seasons) while its simultaneous interval just touched zero.

## Secondary findings (never used to decide)

- **Cutoffs.** The early cutoff (Tuesday 09:00 ET) is worse than final by 0.0017 log loss (95% interval 0.0007 to 0.0026) for B0; the final cutoff is the
  headline. Almost no injury information exists at the early cutoff (123 of 9,804 team-games), so the starter model is nearly blind there.
- **Score availability (D1).** At the early cutoff, if final scores were available at game end +0 or +6 hours instead of the 36-hour rule, B0 improves by
  0.0014 (interval 0.0004 to 0.0023); at +12 hours by 0.0009. Statistics availability was held at the Phase 1 rule throughout.
- **v0 references.** `v0_elo+qb` with the ACTUAL starter (an oracle that cannot exist at a cutoff) is 0.0033 better than B0; v0-honest (carry-forward
  starter through v0's own quarterback rating code) is 0.0018 better, interval -0.0051 to +0.0013. So the ceiling for starter knowledge in this
  formulation is small, and the honest version of it is not distinguishable from zero on this window.
- **Calibration of B0** (tune): slope 1.06, intercept -0.034.

## Gates and decisions along the way

- Step 4: three rating hyper-parameter sets chosen on the tune window; three of the winners sat at grid edges and the grids were not extended.
- Step 6 calibration gate for the starter model: tune passed all four checks; confirm missed one by 0.0018 (mean probability the carry-forward
  starter starts 0.9002 vs 0.8884 observed, mostly 2021). The owner decided to record it and proceed. A fixed 0.5% probability floor was added
  after seeing near-zero estimates; it changed no verdict (`docs/PHASE2_PLAN.md` sections 15, 15a, 15b).
- Step 7: the owner decided not to spend the 2022-2023 validation window, because nothing was kept. No candidate was frozen. The 2026 forward
  check was not run (informational only; no frozen candidate).
- Contaminated seasons 2024-2025 were never scored; `authorize_window` refuses them.

## Not done, and why

- A dedicated "oracle starter" variant of the new model was not built; the `v0_elo+qb` actual-starter reference covers the same diagnostic.
- Totals and team-score baselines (D2) were not run as experiments; margin is implemented as the secondary output only.
- The primary sources describing how the nflverse EPA models were trained could not be read (their hosts are outside the network allowlist, which was
  not widened), so `docs/EPA_MEASUREMENT.md` states which parts are verified from this repository and which are not.

## Contracts (Step 8)

`nflpred/predictions/{types,scenario,service}.py` and `nflpred/observations/{schema,asof}.py`: immutable, hash-identified `OfficialPrediction`
(`off-...`) and `ScenarioPrediction` (`scn-...`) types; construction-time as-of guard (inputs strictly before the cutoff, cutoff not after
kickoff); exact additive factor contributions; observations whose availability is computed from entry time (a user's claim can delay, never advance
it), unverified and LLM-extracted observations excluded from official predictions, and absence of an injury observation reported as `UNKNOWN`,
never `HEALTHY`. AST tests prove the contract modules have no I/O, store, network, dashboard or model-server imports. There is no store and no
application behind them.

## Verification at the end of Phase 2

`baseline verify`: 28/28 configurations bit-identical. Full test suite: 396 passed (up from 168 at the start of Phase 2). The legacy v0 sources, golden files and `config/default.toml` are unchanged since Phase 1 (`git diff --quiet` test). `docs/FEATURES.md` is generated and tested for
freshness.
