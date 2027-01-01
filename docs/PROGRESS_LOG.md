# Progress log (lead's working record)

Kept short and current. Newest state first; history lives in git. Branch `claude/serene-gauss-rviang` only; `main` is never touched (`origin/main` = `4388a70`).

## Current milestone

**2026-12-30: model QB2 frozen and in use on a new web page; rounds 4 and 5 done; the search on 2009-2015 is over.** `g3_cleared = false`; only the owner changes it.
The next decision is H1 in `docs/OWNER_DECISIONS.md` (open 2016-2021 once for N1 against B0). For a reader new to the project: `NFL_NEXT_STEPS.md`.

## Binding restrictions (from the owner; they override any performance target)

- B0 is the frozen baseline. F1 is shadow-only. Market numbers are benchmarks only, never inputs.
- Protected windows:
  - validation 2022-23: never scored
  - contaminated 2024-25: labelled contaminated, one descriptive report allowed after freeze
  - confirm 2016-21: closed until the owner sets `g3_cleared`
  - live 2026+: informational only
- Tuning and selection happen only on the tune window 2009-2015 (warm-up 2003-2008 only as residual-pool members).
- Inputs:
  - Never use actual starting QBs as pregame inputs.
  - A missing injury report means unknown, not healthy.
  - Point-in-time provenance for every record.
- Never do any of these:
  - enable official issuance
  - run rollout, arm, close (real) or issue commands
  - touch `experiments/ledger`, `main` or the frozen modules
  - add paid services or new dependencies
  - delete data, models or experiment records
- Ledger sha256 (must stay unchanged): primary `2f273e22…`, shadow `1ba23c22…`.

## Window authorisations used (from `experiments/phase3/window_use.jsonl`)

- Backfilled W1-W3 (Phase 2 uses).
- S5 tune authorisations: the first run, one interrupted re-run (container restart), and re-runs `4bda919c3dac` and `08073b1cfb46`. All are tune only.
- Descriptive tune benchmarks (already-computed forecasts, no fitting, no selection): `71dd6637780b`, `d6783e674a95`, `75ab31e2714c` and `d36eb63ad5c3` (the before/after comparison).
- R1 pre-registered tune experiment: `97b38c3b81dd` (2 new variants; cumulative 122).
- R2 pre-registered tune experiment: `f022801fd561` (1 new variant; cumulative 123).
- No confirm, validation, contaminated or live use by Phase 3.
- Variants counter: 123 (86 Phase 2 + 34 S5 + 2 R1 + 1 R2). Re-runs added 0.

## Commits (this stretch)

| Commit | What |
|---|---|
| `91fd84d` | Authoriser fixes from review 2: rollback/detached HEAD, other refs, phase2.toml, live refused, seal at every read |
| `b3e6c53` | Tune results regenerated, order-preserving (run `08073b1cfb46`); every number reproduced |
| `d999a85` | G3 owner report (draft) |
| `80e5a51` | Review-2 text fixes, T2 gate lifted to module level, mutant-killing tests, J3 pass-rate model, config/plan/G3 wording (A0, A5, A9, B1-B9) |
| `edf7016` | Report re-rendered from saved numbers; golden test (report == render(results)) |
| `cdba4ea` | Tune straight-up benchmark (run `71dd6637780b`); window exposure facts; decision 5 wording |
| `780df63` | `nflpred/evaluation/straight_up.py` (the 65% report: Wilson, cluster and season intervals, met vs demonstrated, home/away, log loss, Brier, calibration, McNemar vs market) and its tune dress rehearsal (run `d6783e674a95`, superseded by `75ab31e2714c` in `1f76da3`); research notes |
| `1f76da3` | 65% evaluation design (proposal); straight_up.py aligned (Clopper-Pearson, labels, tiers); import-closure test; provenance audit; G3 decision 6 |
| `558b94f` | README status and repository map brought up to date |
| `58259a3` | Prospective sample selector (official, then eligible provisional fallback, then missing = wrong) |
| `65c6669` | This progress log: commits, team findings, next tasks |
| `45c0359` | Third review recorded in the G3 report; its wording fixes applied (J3 model assumptions, plan reserve sentence, decision 5, placebo max 0.804) |
| `7976188` | Test and baseline-verify results in the G3 report; review record made exact; design decision 10 (capture cadence) |
| `3f8b62e` | Full suite on the final code (925 passed); stale dress-rehearsal McNemar figures corrected |
| `8e10ba5` | Prospective test pins that the all-games primary carries no probability-based metric (2 mutants killed) |
| `8b6883a` | Progress log: G3 closed out; agent B not spawned and why |
| `5d56fe4` | Fixes from the review of the 65% code (rev6): one-sided alpha parameter, role check, retrospective never satisfies, pick'em agreement, t table; 10 mutants killed |
| `97760bb` | Pre-registration R1 (F1+F9 combined; K = 2; rule fixed before the run) |
| `5a75255` | R1 result (run `97b38c3b81dd`): neither candidate met the rule. C1 joint was -0.0012 vs the frozen F1, Holm p 0.056, 6/7 seasons, -0.0040 vs B0. Line stopped. Variants 122 |
| `aaca33e` | Before/after comparison (`docs/PERFORMANCE_COMPARISON.md`, run `d36eb63ad5c3`); free data source assessment (`docs/research/DATA_SOURCES_ASSESSMENT_2026-12-15.md`) |
| `a134fea`, `28cb68c`, `f2d015c` | Progress log and handoff; 933 passed on `aaca33e`; R1 near-threshold note; cap of two more tune families |
| `e247e37` | Pre-registration R2 (non-QB injury burden), committed before any code |
| `d573528` | Test tying the study's real-data T2 decision to `t2_gate_passes` (third reviewer's B7 note; mutant killed) |
| `f5205d5` | B10: the forked placebo pool has a timeout (12 h) and stops with an error instead of hanging |
| `c85880d` | Agent B's `injury_burden` feature group and 40 synthetic tests (cherry-picked after lead inspection) |
| `6f327f5` | Lead fix: real `injuries_asof` rows carry `cutoff_utc`; the feature crashed on real data (new test fails without the fix) |
| `2720578` | R2 run script with real-data replay checks (dry-run before any window use) |
| `30d8c7b` | R2 amendment A1 before authorisation: tie tolerance, rule (b) over 2011-2015, coverage guard, era diagnostic |
| `4782c05` | rev7 fixes in the runner; data-marked real-data tests for the feature |
| `afc1c7b` | R2 result (run `f022801fd561`): not promising; line stopped; variants 123 |
| `22741e4`, `ac59014`, `4bc954e`, `7caa956` | Progress log and comparison after R2; R3 not run; one-page owner decision sheet (`docs/OWNER_DECISIONS.md`); 980 passed |
| `c50fd50` | 65% evaluation code: fixes from the fresh re-review rev8 (5 must-fix, 6 should-fix), 16 new tests, 16 of 17 mutants killed |

## Reviews

- **S5 review 1 (fresh context): ACCEPT-WITH-FIXES.** All addressed: diagnostics, report text, re-run.
- **Review 2 (fresh context): A and B both ACCEPT-WITH-FIXES.**
  - A1-A4: fixed in `91fd84d`.
  - A0, A5, A9: wording and disclosure fixed in the next commit. A9's code fix needs a Phase 2 change, so it goes to the owner as G3 decision 5.
  - B1, B2, B6, B9: text fixed.
  - B3: golden test added.
  - B4, B6, B7: tests added; mutants M3, M4, V1/V2, P3, P4 now killed.
  - B5 (no integrity hash for `render_saved`) and B10 (worker hygiene): documented residual risks.
  - B8 (tie rule): disclosed.
- **Review 3 (fresh context, check of the review-2 fixes at `edf7016`): ACCEPT-WITH-FIXES, wording only.**
  - Every code finding fixed; 6 of 6 mutants killed; report re-render byte-identical; J3 model reproduced; every re-derivable number in the G3 report matched except "above 0.80" (max 0.804).
  - Its three wording fixes (J3 model assumptions; the plan's contaminated/live sentence; decision 5 now names validation and live tokens from Phase 2's `authorize_window`) are applied. Recorded at the end of `docs/PHASE3_G3_REPORT.md`.
  - B5 and B10 stay open (minor).
- **Review rev6 (fresh context; `straight_up.py` v2 and `prospective.py` against the 65% design): ACCEPT-WITH-FIXES, no must-fix.**
  - Acceptance points 1-5 hold. 22 mutants were killed and 6 survived.
  - All three should-fixes and the minor items are applied in `5d56fe4`. The 6 survivors and 4 mutants of the new code are now killed (lead's own mutation run).
  - The fixes themselves were not re-reviewed.
- **Review rev8 (fresh context; re-review of the rev6 fixes to `straight_up.py` and `prospective.py` against the 65% design): ACCEPT-WITH-FIXES.**
  - Correct:
    - Clopper-Pearson matches scipy to within 1.1e-11, and every design threshold is reproduced;
    - label boundaries;
    - ties;
    - selection order;
    - missing games counted as wrong;
    - S1-S3 are in the code.
  - MUST-FIX, all fixed in `c50fd50`, none reachable by any existing caller:
    - M1: a NaN or NA margin was scored as an away win.
    - M2: `prospective_report` defaulted to alpha 0.05. It now needs `look` 1 or 2 (alpha 0.02 or 0.03), or None for "accumulating, no claim".
    - M3: the headline hard-coded "65%".
    - M4: the reporting level moved the REFUTED boundary.
    - M5: a shadow model could carry a satisfying label, and "operationally incomplete" never reached the label.
  - SHOULD-FIX, fixed:
    - subset claim flag;
    - naive timestamps refused;
    - strict role check;
    - retrospective wording;
    - exact level rendered;
    - duplicate games refused;
    - surviving-mutant test gaps.
  - Left as minor, documented:
    - the market comparison counts moneyline-only games (the tune benchmark used spread games);
    - the always-home McNemar is two-sided (the design says one-sided);
    - the market difference uses a bootstrap interval, not Newcombe;
    - calibration has no intervals;
    - the "teams changed" exception is left to the caller.
  - The rev8 fixes were checked by the lead's mutation run (16 of 17 killed; the survivor is an equivalent second check). They were not re-reviewed.
- **Review rev7 (fresh context; `injury_burden` against PREREG R2, point-in-time focus): ACCEPT-WITH-FIXES.**
  - No leak. An independent re-implementation from the pre-registration text matched the feature on 4,515 of 4,515 games.
  - Other confirmations:
    - real basis values are `source_timestamp`, or `none` with a null time;
    - B0 and B0+F1 frame columns are unchanged;
    - 16 of 20 mutants were killed, and the 4 survivors have no instance in the data.
  - MUST-FIX:
    - a coverage guard (a frame built without injuries would give a silent null);
    - a tie tolerance (2009 and 2010 folds equal B0+F1 up to 1e-16).
  - Pre-run decision: rule (b) would have meant 5 of 5.
  - SHOULD-FIX:
    - an era diagnostic for the missing indicator;
    - a real-data test;
    - an early-cutoff replay;
    - docstring wording.
  - All handled before the run: amendment A1 in `30d8c7b`, runner and tests in `4782c05`.
  - Its 4 full-suite failures were environmental: its worktree had no git history and no market table. The same tests pass in the main checkout (976 passed).

## Owner directives added 2026-12-15 (after G3 close-out)

- Assess additional free public data sources (usefulness, coverage, reliability, leakage, value). Integrate and test only when justified, under all restrictions. Done: nothing ingested; see the assessment.
- The final handoff must include a before/after comparison: legacy model, B0, latest candidate, Vegas, on comparable samples. Verified results must be kept apart from experimental results and noise. Done: `docs/PERFORMANCE_COMPARISON.md`.
- 65% is a minimum, not a ceiling. Keep improving for as long as usage permits, and try other approaches when gains stop being credible. Stopping condition: exhausted usage or a genuine blocker.
- Consequence: R&D on tune resumes, but tune can only propose. Every line ends in a frozen challenger registered before a season and judged prospectively (design decision 8). The budget is one or two challengers (Holm). Pre-registration comes before any run, and every variant is counted.

## The 65% straight-up target: honest status

- B0's walk-forward winner accuracy on the tune window is 65.9% for the B0 classifier (1,229 of 1,866 non-tie games) and 66.0% for the joint model's margin-head pick built on B0's features (1,232 of 1,866); the benchmark JSON below labels the margin-head pick "B0". This is development data that has been looked at and tuned on many times. It is NOT an unseen-sample result and cannot be claimed against the target.
- **Headroom on tune (descriptive benchmark, run `71dd6637780b`, `experiments/phase3/benchmarks/straight_up_tune.json`):**
  - Accuracy over 1,866 non-tie games:
    - market favourite 66.7% (Wilson 95% 64.5-68.8)
    - B0 66.0% (63.8-68.1)
    - always home 57.0%
  - B0 and the market pick the same team in 85.3% of games. In the 274 games where they disagree, B0 is right 47.8% of the time.
  - The market's season range is 62.9%-70.7%. It was below 65% in 2 of 7 seasons (2012, 2015).
  - Dress rehearsal of the full report (`experiments/phase3/benchmarks/straight_up_tune_report.md`, run `75ab31e2714c`): B0 classifier 65.9% (exact 95% CI 63.7-68.0), one-sided 95% lower bound 64.0%. Development data gets no label under the design. Even read loosely, the point estimate is above 65% but the lower bound is not. B0 minus market: -0.8 points (-2.5 to +0.9); McNemar 129 vs 144, p 0.40. Log loss 0.6209 vs the market's 0.6074 on 1,852 games with a moneyline.
  - So B0 is within about 0.6 points of the market's straight-up rate, and season-to-season noise (about ±3 points) dwarfs any plausible model gain.
- No retrospective window is perfectly clean for an Elo-type model. Exposure of each candidate window (from `docs/PHASE3_PLAN.md` sections 2 and 8.1):
  - **Confirm 2016-21 (1,622 games):**
    - Phase 0 ran the v0 Elo models pooled over 2009-2021 and the pooled values were inspected.
    - Phase 2 ran rating-level checks and the starter gate there.
    - B0 itself was never scored there.
    - It is closed until the owner's G3 decision, and straight-up accuracy is not one of its six declared K3 comparisons.
  - **Validation 2022-23 (569 games):**
    - Phase 0 `baseline verify` scored the v0 models there.
    - No B0 or Phase 2 model was scored there.
    - Opening it needs owner-registered candidates (at most three).
    - At n = 569 the 95% half-width is about ±4 points, so 'demonstrated' (lower bound >= 65%) needs an observed rate near 69%.
  - **Prospective 2026+:** informational under the owner's rules. One season is 272 regular-season games.
- Until a sample is scored under a pre-declared procedure the owner has adopted, 65% is not demonstrated. The GitHub visual makeover is deferred until it is.
- Strategic reading: B0 already exceeds 65% on dev and Phase 2 found nothing that beats it, so the bottleneck is a legitimate evaluation sample, not model quality. More selection on the reused tune window adds optimism.

## Findings from the team (2026-12-15)

- **Statistical advisor:** no existing sample can demonstrate 65%.
  - Every retrospective season was scored by v0's Elo model, which shares B0's inputs, and B0's constants come from v0's 2010-2019 tuning.
  - At B0's likely true rate of about 66%, P(demonstrated) is only 12% at n = 569 and 24% at n = 2,191.
  - Only a pre-registered prospective evaluation from 2027 can carry the claim, and even there 'demonstrated' needs a true rate of about 68%.
  - It recommends:
    - B0's classifier as 'the model';
    - Clopper-Pearson intervals and four mechanical labels;
    - prospective tier primary, with two looks (2028, about 2032);
    - pausing accuracy-motivated R&D on tune (the whole log-loss gap to the market is worth about 1.4 points; detecting +1 point needs 3,000-9,000 games);
    - putting effort into 2027 coverage and timestamped QB and injury capture.
  - Owner decisions are listed in the design's section 5. G3 decision 6 was added: confirm accuracy, to be settled before `g3_cleared`.
- **Provenance audit:** no leak in B0 or T1.
  - Replaying Elo and indoor_prior for 1,869 tune games gave zero mismatches, and a scramble test passed.
  - Its import-closure suggestion is now a test.
  - Minor disclosures: estimated-availability point estimates in history, schedule fields at final state, and no tuning record for B0's constants.
- **Research:** the market's long-run straight-up rate is about 66-67%. nfelo claims 66.6% since 2009, -0.16 against the closing line. No public model reliably beats the closing line. Web access was restricted, so much of it is UNVERIFIED.

## Round 3 (2026-12-16): continuous development under the owner's new directive

The owner's directive of 2026-12-16 continues development with a team of agents. It also binds that no protected window and no spent tune data are used for further model selection. Every agent below works read-only on real data, authorises no window and writes no ledger. The developer works in its own worktree and evaluates on synthetic data only.

| Agent | Model | Assignment | Deliverable | Status |
|---|---|---|---|---|
| A4 statistical advisor | Opus | Minimum detectable effects (confirm, 2005-08 backcast, 2027-28, Look 2); whether any challenger is worth a slot; evaluation route; architecture critique; at most two challengers with a-priori settings | `scratchpad/a4_stats/memo.md` | done: `docs/research/STATS_MEMO_ROUND3_2026-12-16.md` |
| A5 code and data auditor | Opus | B0's six inputs recomputed from raw data across eras and edge cases; schedule fields kept in their final state; Elo chain; live serving path | `scratchpad/a5_audit/report.md` | done, no must-fix: `docs/research/CODE_AUDIT_ROUND3_2026-12-16.md` |
| A2 methods research | Sonnet | Methods with out-of-sample evidence (nfelo, 538 QB-Elo, Glickman-Stern, hierarchical, player value, preseason priors), given the list already tried | `scratchpad/a2_research/report.md` | done: `docs/research/RESEARCH_ROUND3_2026-12-16.md` |
| A3 data audit | Sonnet | Weaknesses in the existing tables, timestamps and coverage, readiness for 2027, unused columns | `scratchpad/a3_data/report.md` | done: `docs/research/DATA_AUDIT_ROUND3_2026-12-16.md` |
| A1 model development | Opus, own worktree | Synthetic-league testbed that compares rating update rules, with literature constants and no real outcomes | branch `a1-synth-league` (local) | **stopped by the usage limit, unfinished, not merged** |
| A6 QA | Sonnet | Every headline number reproduced from saved files; coverage gaps in the 65% code | `scratchpad/a6_qa/report.md` | done: corrections in `e73f184`, hardening in `939b84a` |

**Round 3 outcome: no accuracy change.** B0 is unchanged. No method found in research beats it without market data, and every candidate on file moves
predictions too little to be told apart from B0 on any window before 2032 (A4). The one channel with real potential is pregame quarterback availability,
testable only from 2027.

## Making it usable (2026-12-23)

Owner directive: continue until it is production ready and fully usable. No model was fitted, tuned or scored; no window was opened; the ledgers are unchanged.

| Commit | What |
|---|---|
| `34338ed` | A fresh clone without data no longer fails two tests. It also added `numpy` to `requirements.txt`, a frozen file, which broke the golden-hash test until reverted (below) |
| `ffc3e29` | `predict preview`: read-only picks from the registered model |
| `ed667ec` | Official-eligibility rule O14 (kickoff time; narrowed the same day, see below); preview flags suspect times and neutral games at a home stadium |
| `591eb5e` | Rule O15: a model may write official entries only for the season it was fitted for |
| `59489d9` | `fit-live` requires `--target-season` and refuses before the previous season's Super Bowl |
| `b1b5ce5` | Every weekday's games can be armed (Friday, Saturday, Wednesday could not be); `docs/OPERATOR_GUIDE.md`; `scripts/picks.sh` |

- **Corrected the same day:** the first O14 would have blocked correct 09:30 ET international games that the source stores with a home
  stadium (7 in 2025-2026). It now blocks only a London-type game listed late, the one direction that lets an entry in after kickoff. Added
  `requirements-lock.txt` and a tested recovery for the validation blocker.
- **Checked from a fresh clone:** download, build, validate (0 errors), snapshot, window snapshot, eligibility, issue dry run, `scripts/picks.sh`.
- **Full suite on `84455d2` (2026-12-23): 5 failed, 1054 passed.** One was the `numpy` line (now reverted). Two were tests that broke on any
  data refresh (pinned counts, snapshot against live tables; now fixed, same pinned counts). Two are the F1 data state on the main checkout
  and stay failing there until that data folder is rebuilt. `baseline verify` 28/28.
- **Independent review of `939b84a..84455d2`:** two must-fix (the line above; `issue` missing results downloaded by the same refresh, fixed in
  the guide by running `data update` twice), and smaller items (guide commands, `picks.sh`, a `fit-live` traceback; fixed; F5-F7 open).
  The fixes made after that review have not been independently reviewed.
- **Open blocker:** `docs/OWNER_DECISIONS.md` F1 (a skipped week of refreshes breaks validation for good). It needs a change to Phase 1 code, so the lead has not made it.
- **Still off:** official issuance, arming, rollout, automation.

## QB+ challenger built, not registered (2026-12-23)

Owner directive: bring the accuracy percentage up. No model change can be shown to do that on any window that may be used, so the one challenger
with real potential was built for a forward test: C1 plus the depth-chart starter override and the recency home-advantage intercept
(`998bcbc`). The outcome-free check passes (override sigma 0.037; 13 of 224 picks differ from B0). No accuracy gain is claimed. Draft:
`docs/research/PREREG_QBPLUS_DRAFT_2026-12-23.md`; registering it is decision E4.

## Agent assignments (spawned after edf7016; all finished)

| Workstream | Model | Assignment | Deliverable |
|---|---|---|---|
| E: re-review (DONE: ACCEPT-WITH-FIXES, wording only) | Sonnet, own worktree | Check every review-2 finding (A0-A10, B1-B10) against 91fd84d..edf7016; check the G3 doc numbers; targeted tests; mutants | `scratchpad/rev5/report.md` |
| C: statistical advisor (DONE: `docs/EVALUATION_65_DESIGN.md`, proposal) | Opus, fresh | Pre-declared procedure for the 65% test; window exposure; power table; R&D priorities; owner decisions | `scratchpad/advisor/evaluation_design.md` |
| F: research (DONE: `docs/research/RESEARCH_2026-12-15.md`) | Sonnet, web | Accuracy ceilings (market, 538, FPI), methods with out-of-sample evidence, free data plus licensing, open repos | `scratchpad/research/report.md` |
| D: provenance audit (DONE: `docs/research/PROVENANCE_AUDIT_2026-12-15.md`; no leak found) | Sonnet | Point-in-time trace of B0 features, Elo, T1; starters, injuries, market isolation; walk-forward refits | `scratchpad/audit/report.md` |

| E2: review of the 65% evaluation code (DONE: ACCEPT-WITH-FIXES, applied in `5d56fe4`) | Sonnet, own worktree | `straight_up.py` v2 and `prospective.py` against `docs/EVALUATION_65_DESIGN.md`; mutants on labels, CP bound, selection | `scratchpad/rev6/report.md` |

| F2: free data sources (DONE: `docs/research/DATA_SOURCES_ASSESSMENT_2026-12-15.md`) | Sonnet | Whether new free public sources could help: coverage, timestamps, leakage, value, testable now? | `scratchpad/sources/report.md` |

| B: model R&D, R2 feature (DONE: `c85880d`, cherry-picked after inspection) | own worktree | `injury_burden` group to PREREG R2, synthetic tests incl. replay; no real data, no window | branch `r2-injury-burden` |
| E3: review rev7 (DONE: ACCEPT-WITH-FIXES, all handled before the run) | Opus, fresh, own worktree | `injury_burden` against PREREG R2; leaks, coverage, mutants | `scratchpad/rev7/report.md` |
| E4: review rev8 (DONE: ACCEPT-WITH-FIXES, fixed in `c50fd50`) | fresh, own worktree | re-review of the rev6 fixes to the 65% evaluation code against the design | `scratchpad/rev8/report.md` |

- **B (model R&D) was not spawned before the owner's directive of 2026-12-15; after it, B wrote the R2 feature.** There is no authorised unseen data to judge a challenger on. Phase 2 found nothing that beats B0. The statistical advisor recommended pausing accuracy-motivated R&D on the reused tune window, where more selection adds optimism, not evidence. A challenger can be judged only after it is registered before a future season (design decision 8).

Agent outputs are data for the lead. Each is integrated into the repo only after the lead has read it.

## Next tasks (updated after R2)

1. **Owner decisions are the main blocker for credible progress:**
   - G3 decisions 1-6;
   - design section 5 decisions 1-10;
   - the shadow challenger slot: keep F1, or switch to R1's C1.

   No improvement can be validated until an unseen sample is scored: confirm is closed, validation needs registered candidates, and 2026 is informational.
2. **Cap on tune selection (written before R2):** at most two more pre-registered tune families after R1. R2 is done (null), so one is left (R3).
   - R3 runs only if a candidate has a credible prior effect of about 0.003 log loss or more against F1, AND a synthetic power check shows its pre-registered rule can detect that size.
     - R1 and R2 both landed at about -0.001 with intervals that include 0.
     - Rev7's simulation showed this window rarely flags even a real 0.0025-0.0055 gain.
   - Otherwise the tune window is recorded as spent for selection, and new ideas wait for prospective data.
   - **Assessment after R2 (2026-12-15): no candidate clears the bar, so R3 is not run, and the tune window is recorded as spent for selection.** Rough prior effects against F1, from prior knowledge and not from tune data:

     | Candidate | Prior effect | How estimated |
     |---|---|---|
     | Recency-weighted training (home-field drift) | about 0.0003 | about ½·0.05²·0.24 for a 0.05-logit intercept error |
     | Recalibration | about 0.0003 | calibration slope about 1.07 |
     | Late-season resting starters | about 0.001 | about 5 games a season at about 0.05 each. It needs standings and tiebreak logic, so the risk of a bug is high |
     | The margin head's distribution as the classifier | none | +0.0003 vs B0, already measured |
     | QB and injuries, the channels behind most of the 0.0135 market gap | about -0.001 each | already measured in R1 and R2, not distinguishable from 0 |

     The blocker is now real: no authorised unseen data remains on which any further change could be judged, until the owner decides G3 and the evaluation design. This is the stopping condition the owner named, a genuine blocker, and not a target reached.
3. **Done fill-in work:**
   - B10: pool timeout (`f5205d5`);
   - real-data T2 tied to `t2_gate_passes` (`d573528`).
4. **Still open (minor):** B5, `render-report` has no results hash. Deliberately not done: adding one would re-render the G3 report, and git history already records any edit.
5. **Timestamped QB and injury capture:** the code exists. The cadence is the owner's decision 10. R2 suggests the historical non-QB injury report adds little, so the case for capture rests on the quarterback.

## Handoff (kept current; read this first if the session ended)

State on 2026-12-30. All work is on `claude/serene-gauss-rviang`; `main` (`4388a70`) is untouched.

- **In use:** `scripts/weekly.sh` refreshes, checks, saves the week's forecasts (QB2 and B0) before kickoff, and rebuilds `site/index.html`. Commit and push
  `experiments/forward` and `site` after each run. Official issuance, arming, rollout and automation are still off.
- **Web address:** the root `index.html` forwards to `site/`, ready for GitHub Pages ("Deploy from a branch", this branch, `/ (root)`). Only the owner can switch it on.
- **Model:** QB2 (`qb2-80f92bb7045b`, trained on 1999-2025) = B0 + margin rating + expected-quarterback value + quarterback change, with the depth-chart starter. Frozen by
  `docs/research/FREEZE_QB2_2026-12-30.md`. Results: `docs/research/RESULTS_ROUND4_5_2026-12-30.md`.
- **Spent:** the one 2024-2025 report (D6); the gate is closed again. **Untouched by B0, C1, N1 and QB2:** 2016-2023.
- **Tried and not adopted after the freeze:** a corrected starter chance (`docs/research/PREREG_STARTER_CHANCE_2026-12-30.md`).
- **Reviews:** two independent ones on `abfff52`, both finished; findings and fixes at the end of the results document. The fixes were not reviewed again.
- **Tests (2026-12-31, commit `922267a`):** 1,102 passed, 2 failed in the main folder; both failures come from its out-of-date data and pass on a fresh download. `baseline verify` 28/28; ledger audit 0 errors, ledgers unchanged.
- **Main data folder:** still in the state described under F1 of the owner decisions, so two data tests fail there and saving a forecast from it is refused. A fresh
  download works.
- **Next, by value:** `NFL_NEXT_STEPS.md` section G.

## Handoff of 2026-12-23 (older; where it differs, the section above counts)

State on 2026-12-23. All work is on `claude/serene-gauss-rviang`; `main` (`4388a70`) is untouched.

- **Usable now:** `scripts/picks.sh` prints this week's picks (read-only). Steps for the ledger, a new season and recovery are in
  `docs/OPERATOR_GUIDE.md`. Official issuance, arming, rollout and automation are off.
- **Accuracy: no change is demonstrated.** B0 still makes the picks. QB+ (C1 with a depth-chart starter override and a recency home-advantage
  intercept) is built and passes its outcome-free check, is not registered, and can only be judged from 2027
  (`docs/research/PREREG_QBPLUS_DRAFT_2026-12-23.md`).
- **Commits of 2026-12-23 after `84455d2`:** `f84f348` (first review's fixes), `998bcbc` and `13d9cd9` (QB+), `f161953` (second review's
  fixes), `501195d` (the check rerun), then documentation only.
- **Tests on `501195d`,** run in three groups:
  - main checkout: 1082 passed, 2 failed, 0 skipped. Both failures are the F1 data state (below);
  - clean copy of the data: 1082 passed, 1 failed, 1 skipped (a legacy feature file that is not there). The failure was tables built with
    newer package versions than the tests ran with; after rebuilding them with the locked versions that test file passes (11/11). The whole
    suite was not run again after the rebuild;
  - `baseline verify` 28/28 (locked versions; 20/28 with scikit-learn 1.10, legacy boosting variants only); `predict audit` 0 errors;
    ledgers unchanged (primary `2f273e22`, shadow `1ba23c22`).
- **Reviews:** two independent reviews (Sonnet, own worktrees) of `939b84a..84455d2` and `84455d2..13d9cd9`, each with two must-fix findings,
  all fixed. The fixes to the second review (`f161953`) have not been independently reviewed.
- **Performance (development data only; no unseen sample has been scored).** Tune 2009-2015, 1,866 games:

  | model | accuracy | log loss |
  |---|---|---|
  | B0 (frozen baseline) | 65.9% (63.7-68.0) | 0.6213 |
  | legacy v0 Elo, same games | 66.4% | 0.6211 |
  | F1 shadow candidate (B0+F1) | 65.6% | 0.6184 |
  | R1 C1, B0+F1+F9 (failed its rule) | 66.0% | 0.6172 |
  | R2 C, B0+F1+injury burden (failed its rule) | 65.9% | 0.6173 |
  | market favourite | 66.7% | 0.6074 |
  | always home | 57.0% | 0.6835 |

  - Every accuracy difference is within noise. The market's log-loss edge is real on these games.
  - R1: -0.0012 vs the frozen F1 (Holm p 0.056).
  - R2: -0.0011 (-0.0049 to +0.0026), p 0.29.
  - Neither is proposed.
- **65%: not demonstrated, and no existing sample can demonstrate it** (`docs/EVALUATION_65_DESIGN.md`). It can be shown only by the pre-registered prospective evaluation from 2027, once the owner adopts it.
- **Limitations:**
  - F1: the main data folder fails validation since a skipped refresh, so no ledger entry can be made from it until it is rebuilt (guide) or
    the Phase 1 check is fixed (owner);
  - no weekly capture is running, so this season's injury timing is being lost;
  - eligibility rules are not versioned in the ledger (F6);
  - scikit-learn 1.14 will remove the `C` setting that B0 is fitted with: stay on the locked versions;
  - QB+ has no serving path yet.
- **Open minor risks (older, still open):**
  - B5: `render-report` has no results hash.
  - Phase 2's `authorize_window` can still mint confirm, validation and live tokens (G3 decision 5).
  - The rev8 fixes to `straight_up.py` and `prospective.py` were checked by mutation testing, not by a further independent review.
  - rev8 minors, all documented: the market comparison includes moneyline-only games; the always-home McNemar is two-sided; there is no
    Newcombe interval; calibration has no intervals.
- **Next, by value:** fix F1; start regular captures (C3); if E4 approves QB+, build its shadow serving before 2027 week 1; F5 and F6 before
  official issuance.
- **Owner decisions** are on one page with recommendations, `docs/OWNER_DECISIONS.md`. The ones that matter soonest: F1, C3, E4, C1, F4.

## 2026-12-31: owner's mission (tests on 2016-2023, two tracks, unattended routine, website)

- Season policy written first; N1 tested once on 2016-2021 (64.5%, better than B0 beyond luck); round 6 (25 variants) adopted nothing; frozen candidates tested once on 2022-2023 (football only 63.5%, betting line 66.8%).
- Market-informed forecast as its own track (`nflpred/market`). No combined model: four blends did not beat the line.
- `python -m nflpred live run` and the GitHub workflow `live`. First run failed (pyarrow changes how pandas stores text; the frozen table builder cannot take it), fixed with DuckDB; two later runs succeeded, the last saved new forecasts of both tracks.
- Three independent reviews by agents that wrote none of the code: leakage and validation, automation, website. No leak found. The findings were fixed or are listed as limits; the fixes were tested but not reviewed again.
- **Tests:** 1,153 passed, 1 failed (`test_final_cutoff_features_equal_v0_for_every_game`, only with the main folder's tables of 2026-12-23; passes on fresh data). `baseline verify` 28/28, ledger audit 0 errors.
- The public site was opened and matches the committed files. No timed run observed yet: the default branch is still `main`.
- Full report: `docs/FINAL_REPORT_2026-12-31.md`.

## 2026-12-31, evening: three options on the site, more facts per game

- The owner asked for a choice of three (football model, betting line, both combined), a fuller and clearer site, and as much information as possible.
- `nflpred/combined`: the round 6 mix `blend_10`, unchanged, saved before kickoff in `experiments/forward_combined/`, one more step of the routine that cannot stop the others.
- `nflpred/ui/facts.py`: every score since 1999, season figures with ranks, quarterback lines, leaders, stadium, coaches, rest. Shown only; not a forecast input. For a finished game only earlier games count.
- The page groups picks as strong (70% or more), lean and toss-up, each with its tested hit rate on 2011-2021 (80, 63 and 54 right in 100 for the combined option).
- `nflpred/live/weather.py`: the US National Weather Service forecast for kickoff (temperature, wind, rain), shown on the page only. The owner allowed the host. A failure is named and never stops the forecasts; two stadiums in a row without an answer end the questions. First real fetch: 15 outdoor or retractable-roof games of week 17, none failed.
- **Round 7** (`docs/research/ROUND7_2026-12-31.md`), two ideas built by separate agents. A model taught by the closing spread, averaged with the live model, met its rule narrowly (log loss -0.0016) but picked four winners fewer in 3,481 games; not offered. A search for situations where the line errs found slightly better percentages but no more winners on 1999-2008, did not hold when repeated on unseen seasons, and was not run further.
- Weather runs in the live routine since 2026-12-31T05:08Z.
- **Tests, evening of 2026-12-31:** full suite on fresh data 1,178 passed, 1 failed, 37 skipped for want of an older snapshot; those 37 then passed in the main folder. The failure was the list of code allowed near the betting line, which did not name the new combined option; it is now named there, and the rule also keeps the football code away from the combined option (tried with a deliberate violation: refused). `baseline verify` 28/28, ledger audit 0 errors.

## 2026-12-31, later: fresh betting lines (waiting for the owner's key)

- `nflpred/market/odds.py`: the median of at least three US bookmakers from The Odds API, one request per run (2 of the 500 free credits a month). Only derived values are stored. Records made from it are `market-2` and `combined-2`; without a key, or when the service fails for more than 12 hours, everything is as before (`market-1`, `combined-1`). The key is a GitHub secret, reaches only this step, and never a log or a file (tried against the real service with a false key).
- Not tested on past seasons: past lines by hour are not free. Reason to expect a gain: published studies disagree, from about two points of winners between the first and the last line of the week to no clear difference.
- **Older games** (round 8): 7,095 games of 1966-1998 from Spreadspoke (CC BY-NC-SA 4.0; rows not stored here). A state-space rating tuned on 1970-1989 did not beat the present ratings on the untouched seasons 1990-1998 (winners -0.09 points, log loss -0.0007, interval -0.0030 to +0.0014) and moved the football model on 2003-2008 by no more than chance. Not run on 2009-2021.
- **Phone redesign:** one-row games, a page per game with tabs, a bottom bar, long texts folded.
- The owner made this branch the default, so timed runs can start, and stored the odds key.
- **Confidence score** out of 10 on every pick (list, game page, each of the three options): the pick's chance in whole tens, rounded down. On 2011-2021 (combined) picks scored 5, 6, 7 and 8-or-more were right 54, 63, 78 and 87 times in 100.
- **Timed runs** started 1.5 to 3.5 hours late on 2026-12-31, too late to be sure of a run before a kickoff. The workflow now asks every half hour and `scripts/run_due.py` decides: a push or manual start always runs; a timed one runs when a game is under 2.5 hours away, one has just ended, or nothing has run for 8 hours.
