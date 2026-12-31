# Decisions waiting for the owner (one page)

Kept current by the lead. Every item below blocks credible progress: without these decisions no unseen sample can be scored, so no model change can be shown to help and the 65% target cannot be tested. Full text and reasoning are in the linked sections; this page only collects them. Nothing here has been decided or acted on.

**Update 2026-12-31.** The owner's mission of that day settled several items: **H1** and **B2** (2016-2021 opened, one registered test, passed), **D1** (2022-2023 used once), **G1** (the betting line is shown as its own forecast), **C3** (regular captures, by the GitHub routine). `docs/research/SEASON_POLICY_2026-12-31.md` says what each season may still be used for. **New and most urgent: make `claude/serene-gauss-rviang` the default branch**, or the routine's timer never starts. F1 does not affect the GitHub routine, which starts from an empty folder each time. Official issuance (C1) stays off.

**Decision 2026-12-31 (evening), a combined forecast is published.** The round 6 rule said that no combined forecast would be offered unless it beat the betting line beyond luck; none did. The owner then asked: "I want you to update the website where there's 3 options of the different algorithms I can use. Yours, the one that's trained on the betting thing, and then both of those together." So `blend_10`, exactly as registered and tested (nine tenths line, one tenth football), is saved and shown as `combined-1`, with the statement that it is level with the line, not better. The round 6 results stay as they are, and it is not scored on 2022-2023.

**Order that unblocks the most:** F1 (keeps the system usable), A (how a claim is judged), then B (confirm), then C (prospective 2027), then the rest.

## A. How any accuracy claim is judged (decide before anything is scored)

| # | Decision | Lead's recommendation | Source |
|---|---|---|---|
| A1 | Which output is "the model" | The published classifier `p_home_win`; the margin sign is secondary | Design section 5, item 2 |
| A2 | Claim language and the tier that can satisfy the target | Adopt the four labels (DEMONSTRATED / MET on point estimate / NOT MET but consistent / REFUTED). Only the prospective tier can satisfy. Accept in advance that "demonstrated" is unlikely | Design 5.3 |
| A3 | Challengers | None is scored for the target unless it is frozen and registered first. Holm applies across candidates, and B0 stays the headline | Design 5.8 |

## B. The confirm window 2016-2021 (closed until `g3_cleared = true`)

| # | Decision | Lead's recommendation | Source |
|---|---|---|---|
| B1 | Accuracy on confirm: add one declared secondary readout (B0 accuracy, no selection) to the confirm family, or forbid any accuracy computed from the K3 files | Amend: add the readout, and label 2016-19 "v0 design window". Settle this before B2 | G3 decision 6, design 5.1 |
| B2 | Open confirm (`g3_cleared = true`): each of the six K3 comparisons is scored once | Open it once B1, B3 and B4 are settled | G3 decision 1 |
| B3 | Adoption rule and J1: the Gaussian family fails one J1 cell (z -2.2) | Decide before confirm: keep the rule (intervals withheld), or let coverage and PIT calibration justify the empirical family | G3 decision 2 |
| B4 | The J3 dependence gate (little power) | Keep it, adopt a stated non-inferiority margin, or make it report-only. Decide before confirm | G3 decision 3 |
| B5 | Phase 2 commands can mint confirm tokens outside the register | Allow a small guard in `nflpred/cli_phase2.py` that refuses them while `g3_cleared` is false | G3 decision 5, design 5.1 |
| B6 | Drives table (S6) | Wait for the confirm totals | G3 decision 4 |

## C. The only evaluation that can demonstrate 65%: prospective, from 2027

| # | Decision | Lead's recommendation | Source |
|---|---|---|---|
| C1 | Make the frozen B0's official primary entries from 2027 on the evaluation sample. This amends "2026+ informational" for this purpose only. Two looks. Enable official issuance and arm every slate before 2027 week 1 | Yes. **Time-critical: everything must be in place before 2027 week 1** | Design 5.5 |
| C2 | A missing official entry is replaced by the last pre-kickoff provisional entry with `games_ahead = 0` | Yes, as the primary rule, with an official-only secondary figure. If declined, missing entries count as wrong | Design 5.6 |
| C3 | Capture cadence for QB and injury news: (a) manual `data update` daily Wednesday to Sunday plus pre-kickoff, (b) the D14 runner once approved, (c) none | (a) now. R2 found the historical non-QB injury report adds little, so the case rests mainly on the quarterback | Design 5.10 |
| C4 | The rest of 2026 | An operational rehearsal only; no accuracy figure labelled | Design 5.7 |

## D. Other

| # | Decision | Lead's recommendation | Source |
|---|---|---|---|
| D1 | Validation 2022-23: (a) a one-time exception that scores the B0 artifact trained on 1999-2021 once (retrospective, cannot satisfy), or (b) leave it unspent | (a) is the cleanest retrospective estimate. (b) is fully consistent with the existing rules | Design 5.4 |
| D2 | The single shadow challenger slot: keep F1 (B0+F1, frozen) or switch to R1's C1 (B0+F1+F9) | Keep F1 unless you prefer C1's slightly lower tune log loss (-0.0012 vs F1, not distinguishable). There is one slot either way | `docs/PROGRESS_LOG.md`, `docs/research/PREREG_R1_COMBINED_2026-12-15.md` |
| D3 | Accuracy-motivated R&D on tune | Already at its end. R1 and R2 were null, R3 was not run, and the tune window is recorded as spent for selection | Design 5.9, `docs/PROGRESS_LOG.md` |

## E. How new challengers can be judged (statistical advisor A4, 2026-12-16)

**Background.** How much noise a comparison carries depends on how far a challenger's predictions move away from B0's.
- Every candidate on file moves them too little, or in the wrong places, to be detected on any window available before 2032. The realistic gains are:
  - F1: about 0.0015 log loss;
  - F1+F9: about 0.002;
  - all about 0.1 to 0.25 accuracy points.
- Only pregame quarterback availability could matter, and it can be tested fairly only from 2027, with timely data capture.
- Each 1% of games without an official or fallback entry costs about 0.65 points of measured accuracy. That is more than any model change on offer.

| # | Decision | Advisor's recommendation | Cost if you choose otherwise |
|---|---|---|---|
| E1 | Route for new challengers: (a) waive "warm-up never scored" and use 2005-08 once; (b) add up to two frozen challengers to the confirm family before `g3_cleared`; (c) neither, and challengers wait for 2027 | **(c).** If you want one retrospective look, choose (b) with one challenger, in its own family, reported as an estimate | (a): a waiver for about 38% power. It cannot test QB or injury challengers (no timed reports before 2010), it trains on 6 seasons, and it measures an older era. (b): 10-50% power, and every credible challenger is pre-exposed there (W1 margin ratings, W2 starter model, public knowledge of the drop in home advantage) |
| E2 | Primary metric for challenger vs B0 | Margin CRPS, with log loss no worse. Worth about 1.3-1.6 times the games. Fix it before any shadow result is read. The ledger already stores the margin mean and sd for both roles, so no schema change is needed | Keeping log loss alone means Look-2 power stays about 0.4-0.55 |
| E3 | Multiplicity across challengers | One challenger in the one shadow slot (K = 1). If you later add a second shadow role (new code), test in a fixed sequence, strongest prior first | Holm over two needs about 27% more games |
| E4 | What goes into the shadow slot before 2027 week 1 (extends D2) | "QB+" replaces F1: the frozen B0+F1+F9 (C1; it did not meet R1's rule, so this is your call, not a promotion), with timely QB inputs through F9's existing column and an intercept-only home-advantage offset (half-life 4 seasons, fixed without data). Before registering, check without outcomes that the timely-QB part moves predictions at all (σ against C1 ≥ about 0.02). **Built 2026-12-23 and the check passes (σ 0.037); draft: `docs/research/PREREG_QBPLUS_DRAFT_2026-12-23.md`. Not registered** | Keeping F1 forgoes the only channel with real potential. Keeping both needs a new ledger role |
| E5 | (Optional) Which model is published versus what is claimed | You may pre-declare that the published model switches at Look-2 if the challenger's point estimates are better on both metrics, while claim labels keep the strict rule. The stake is at most 0.2-0.3 accuracy points | Under the strict rule alone, no realistic challenger is ever adopted |

Nothing here touches confirm, validation or the ledgers. Every figure comes from saved tune noise estimates, numbers already published, and synthetic arithmetic (`scratchpad/a4_stats/`).

Full reasoning: `docs/research/STATS_MEMO_ROUND3_2026-12-16.md`.

## F. Production use (added 2026-12-23)

**F1 is the one that can stop the system working.** The rest are smaller.

| # | Decision | Lead's recommendation | Source |
|---|---|---|---|
| F1 | **A skipped week of refreshes breaks the data validation until the data folder is rebuilt.** A result first seen after the team's next game is stamped with the late time (correct), and the check `prior_results_available_before_final_cutoff` then raises an ERROR that never clears, so no snapshot and no ledger entry can be made. Seen on 2026-12-23: 30 team-games after a gap of about two weeks. (a) In `nflpred/data/validate.py` (Phase 1 code, which needs your approval to change), report gaps caused only by a late refresh (`observed_ingest`) as a WARN and keep the ERROR for every other gap; (b) keep the check, refresh every week without fail, and rebuild the data folder after a miss (tested; past results then carry the rule time, not the time seen); (c) something else | (a). The predictions already ignore a result they did not have at the time, so the check's job (catching a wrong availability rule) is unchanged | Found 2026-12-23; report `data/v1/reports/20261223T000145Z` |
| F2 | A result first seen while its game is still being played is dated to the final play, a moment nobody saw the complete data. Fix in Phase 1 code: take "first seen" from the first refresh whose play count equals the final count | Approve with F1. No effect on B0 values today | Audit S2, `docs/research/CODE_AUDIT_ROUND3_2026-12-16.md` |
| F3 | The source schedule has had wrong kickoff times and venues. Rule O14 refuses official status only for a game at a European venue listed at 16:00 ET or later. It misses a London game stored under a home stadium, and a morning game listed in the afternoon (see F5). Also correct or reject them in the data layer (Phase 1 code) | Approve before C1 | Audit S1, S3; review of 2026-12-23 |
| F4 | **Ratify what the lead changed on 2026-12-23 without asking first.** Two new eligibility rules: O14 (a London game listed in the US evening cannot be official) and O15 (a model cannot write official entries for a season it was not fitted for). `arm-slate` now accepts any weekday (Friday, Saturday and Wednesday games could never be armed, so "arm every slate" was impossible), and the D15 sentence in `docs/PHASE3_PLAN.md` says so | Ratify. Both rules only make official status harder to get; arming is still yours and is refused while issuance is off. If you say no, they are reverted | Commits of 2026-12-23, `docs/PROGRESS_LOG.md` |
| F5 | **Refuse to record a game whose schedule already has a result.** If the source lists a kickoff later than the real one but still plausible, a finished game can be recorded, and even marked official once issuance is on | Approve before C1. One check in `predict issue`; it only refuses | Independent review, 2026-12-23 |
| F6 | **Eligibility rules are not versioned in the ledger.** The audit rebuilds old entries with today's rules, so changing a rule (for example adding a European city to O14) can make it report old entries as not rebuilding | Before C1: store a rules version with each entry. Until then, change no rule once official entries exist | Same review |
| F7 | `arm-slate` arms every game of the weekday, including one that can never be official (kickoff listed too late), which is then recorded as a missed window | Leave: the narrowed O14 makes this rare | Same review |

## G. A market-based pick (added 2026-12-23)

| # | Decision | Lead's recommendation | Source |
|---|---|---|---|
| G1 | **Show a second, clearly labelled pick taken from the betting line** (the favourite, no fitted blend) beside B0's. It needs your permission: market data is currently kept out of predictions. It is the market's accuracy, not the model's, and would not count toward 65% | Your call. It is the only way to a higher winner percentage today: the favourite won 66.7% against B0's 65.9% on 2009-2015 (a gap within noise), probably from closing lines, so picks made earlier in the week may do a little worse | `docs/PERFORMANCE_COMPARISON.md` |

## H. The new model (added 2026-12-30)

| # | Decision | Lead's recommendation | Source |
|---|---|---|---|
| H1 | **Open 2016-2021 once for the frozen model N1 against B0 and the market.** This is the only fresh evidence available before late 2027. It needs `g3_cleared = true` and uses the window up for N1. Expect about 1,600 games: enough to see whether the 0.006 log-loss gain is real, not enough to prove a small gain in winners. In Phase 2 the margin rating's point error and the starter model's calibration were checked there, and the original model was tuned on 2016-2019, so it is a strong check, not a perfectly clean one. No win probability of B0, C1, N1 or QB2 has been scored there. 2022-2023 stays closed | Yes, once, with the comparison and pass mark written down first. Do it before any new model version, because the next version would need its own test | `docs/research/FREEZE_QB2_2026-12-30.md` |
| H2 | **Make QB2 the main model on the page (done, reversible).** The ledger still uses B0 only | Keep. To reverse it, show `B0` in `nflpred/ui/page.py` | `docs/research/RESULTS_ROUND4_5_2026-12-30.md` |

**What the lead will not do without these decisions:**
- score confirm or validation;
- change a gate or rule;
- enable official issuance;
- arm a slate;
- start automation;
- run any rollout, arm, close or issue command.
