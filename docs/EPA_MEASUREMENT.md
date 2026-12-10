# EPA as a measurement instrument: possible lookahead (requirement R1)

Every EPA-derived Phase 2 feature is computed from `epa`, `success` and related fields of the nflverse play-by-play
files. Those fields are not observations: they are outputs of fitted models (expected points, EP; win probability,
WP) that nflverse refits and republishes. This document records what is verified, what is not, and how Phase 2 treats
EPA-based results because of it.

## Verified from this repository's own files

Raw play-by-play files carry `last_modified` metadata (`data/v1/raw/pbp/*.meta.json`, all 28 files fetched on
2026-12-09 as `initial_load`):

| Season(s) | Published (`last_modified`) |
|---|---|
| 1999 | 2025-04-30 |
| 2000 | 2025-07-16 |
| 2001-2025 | 2026-11-28 (14 seasons), 2026-12-01 (2003, 2004), 2026-12-04 (2006-2014) |
| 2026 | 2026-12-09 |

So essentially every scored season (2009+) was regenerated within about two weeks before this data was fetched, by
the model vintage current at that time. No historical EPA value in this repository is "what was published when the
game was played": it is the latest model applied retroactively. 1999-2000 come from older vintages (warm-up only).

## Verified from the nflverse GitHub repositories (read via `github.com`, no dates in the files)

- EP/WP are xgboost models hosted in `fastrmodels`. Their NEWS records repeated rebuilds (2.0.0 new models, 2.0.5
  "rebuilt EP and WP models due to bugfixes in the underlying data", 2.1.0, 2.2.1 "re-trained EPA model with
  `fixed_drive`", and several unreleased rebuilds).
- An unreleased `nflfastR` NEWS entry states the EP change "changes `ep`, `epa` and all derived variables for all
  seasons", with a typical play's `epa` moving by 0.08-0.13. Published EPA for old seasons is therefore recomputed
  whenever the model changes.
- `ep` is the probability-weighted value of the next scoring event in the half; the code states `ep` "never uses what
  happens next". `epa` uses the next play's `ep` (and an end-of-game flag), so it describes a play's own consequence,
  which is legitimate for a *finished* game used only for *later* games.

## Not verified (primary sources were unreachable)

The pages that state the training seasons and validation scheme (the Open Source Football EP/WP post, the CRAN
`wp_model` reference, `data-raw/MODEL-README.md`) could not be read: their hosts are outside this session's network
allowlist and a search snippet is the only secondary mention (leave-one-season-out *calibration checks*, season-grouped
cross-validation for tuning). Unknown, and treated as unknown:

1. which seasons the current models were fitted on (very likely a pooled window that includes seasons later than the
   game being predicted, and the game itself);
2. whether the published `epa` for a season comes from a model that excluded that season (cross-validated) or not;
3. the exact vintage of each season's values beyond the dates above.

## Why this is a limitation but probably a small one

The channel is a *measurement-instrument lookahead*: the function mapping (down, distance, field position, clock,
score) to expected points was fitted using plays from seasons after the game, including the game's own plays. It is
not an outcome leak: no future game result enters a prediction's inputs, the function is smooth and low-dimensional
relative to ~2 million plays, and a retroactive era adjustment changes values by ~0.1 EPA per play. But it cannot be
excluded, and a rating built on EPA could look slightly better in historical seasons than it will on live games.

## How Phase 2 treats EPA-based results

1. Every feature group computed from `epa`, `success`, `cpoe` or any other fitted-model output (F2 EPA ratings, F3
   early-down EPA/success, F7 CPOE) is tagged `instrument_lookahead_possible` in the feature registry and in every
   report table. Groups built from counts and yards (F4 explosive-play rates, F5 sack rates, F6 turnover and penalty
   rates) and from scores (F1) depend on no fitted model and are not tagged.
2. An EPA-based improvement is called **demonstrated** only if it is corroborated by at least one independent check:
   (a) a score-based counterpart (F1 score-margin ridge, which depends on no fitted model) shows a gain of the same
   sign; and/or (b) the gain persists in the latest scored seasons, as a pre-declared comparison of the
   2016-2021 confirmation window against the 2009-2015 tuning window; and/or (c) it holds on the live 2026 games
   (informational). Otherwise it is reported as "suggestive, instrument-contaminated", never as definitive.
3. The relative advantage of EPA-based over score-based ratings is reported by season (era-persistence table), so
   an advantage that exists only in early seasons, where an in-sample instrument would help most, is visible.
4. Feature groups that need no fitted model (counts of sacks, attempts, penalties, points, scores, rest) are
   preferred when they do the same job, and are the reference for judging EPA gains.
5. This document is updated if the primary sources become readable.
