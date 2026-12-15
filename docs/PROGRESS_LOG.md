# Progress log (lead's working record)

Kept short and current. Newest state first; history lives in git. Branch `claude/serene-gauss-rviang` only; `main` is never touched (`origin/main` = `4388a70`).

## Current milestone

**Phase 3 G3: tune-window study finished, two independent reviews done, fixes being closed out.** G3 is the owner's gate: `g3_cleared = false`, and only the owner changes it.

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
- No confirm, validation, contaminated or live use by Phase 3.
- Variants counter: 120 (86 Phase 2 + 34 S5). Re-runs added 0.

## Commits (this stretch)

| Commit | What |
|---|---|
| `91fd84d` | Authoriser fixes from review 2: rollback/detached HEAD, other refs, phase2.toml, live refused, seal at every read |
| `b3e6c53` | Tune results regenerated, order-preserving (run `08073b1cfb46`); every number reproduced |
| `d999a85` | G3 owner report (draft) |
| (next) | Review-2 text fixes, T2 gate lifted to module level, golden and mutant-killing tests, J3 pass-rate model, config/plan/G3 wording (A0, A5, A9, B1-B9) |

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
- **Outstanding:** a short fresh-context check of the review-2 fixes before the handoff.

## The 65% straight-up target: honest status

- B0's walk-forward winner accuracy on the tune window is 66.0% (1,866 non-tie games). This is development data that has been looked at and tuned on many times. It is NOT an unseen-sample result and cannot be claimed against the target.
- **Headroom on tune (descriptive benchmark, run `71dd6637780b`, `experiments/phase3/benchmarks/straight_up_tune.json`):**
  - Accuracy over 1,866 non-tie games:
    - market favourite 66.7% (Wilson 95% 64.5-68.8)
    - B0 66.0% (63.8-68.1)
    - always home 57.0%
  - B0 and the market pick the same team in 85.3% of games. In the 274 games where they disagree, B0 is right 47.8% of the time.
  - The market's season range is 62.9%-70.7%. It was below 65% in 2 of 7 seasons (2012, 2015).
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

## Active agent assignments (spawned after edf7016)

| Workstream | Model | Assignment | Deliverable |
|---|---|---|---|
| E: re-review | Sonnet, own worktree | Check every review-2 finding (A0-A10, B1-B10) against 91fd84d..edf7016; check the G3 doc numbers; targeted tests; mutants | `scratchpad/rev5/report.md` |
| C: statistical advisor | Opus, fresh | Pre-declared procedure for the 65% test; window exposure; power table; R&D priorities; owner decisions | `scratchpad/advisor/evaluation_design.md` |
| F: research | Sonnet, web | Accuracy ceilings (market, 538, FPI), methods with out-of-sample evidence, free data plus licensing, open repos | `scratchpad/research/report.md` |
| D: provenance audit | Sonnet | Point-in-time trace of B0 features, Elo, T1; starters, injuries, market isolation; walk-forward refits | `scratchpad/audit/report.md` |

Agent outputs are data for the lead. Each is integrated into the repo only after the lead has read it.

## Next tasks

1. Commit and push the review-2 fixes, re-render the report, run the full suite and `baseline verify` (28/28).
2. Fresh-context check of the fixes; record its outcome in `docs/PHASE3_G3_REPORT.md`.
3. Pre-declare the procedure for evaluating straight-up accuracy on unseen data (statistical advisor), for the owner to adopt before confirm is opened.
4. Research (free data, methods, achievable accuracy) and a point-in-time audit of B0's inputs, in parallel.
5. Model R&D on the tune window only, with every variant counted. Anything promising is declared in config before confirm.
