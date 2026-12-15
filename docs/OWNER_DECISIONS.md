# Decisions waiting for the owner (one page)

Kept current by the lead. Every item below blocks credible progress: without these decisions no unseen sample can be scored, so no model change can be shown to help and the 65% target cannot be tested. Full text and reasoning are in the linked sections; this page only collects them. Nothing here has been decided or acted on.

**Order that unblocks the most:** A (how a claim is judged), then B (confirm), then C (prospective 2027), then the rest.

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

**What the lead will not do without these decisions:**
- score confirm or validation;
- change a gate or rule;
- enable official issuance;
- arm a slate;
- start automation;
- run any rollout, arm, close or issue command.
