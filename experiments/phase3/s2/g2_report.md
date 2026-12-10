# Phase 3 S2 report for gate G2 (2026-12-10)

Stopped at G2. Nothing was scored, no reserved / confirm / contaminated / live window was read for results, no 2026 outcome was used for any fit, and the
joint model (S3) was not started. `main` is untouched. Official issuance is **held**: `config/serving.toml [issuance] official_enabled = false`.

## 1. Owner conditions

| # | Condition | Status | Evidence |
|---|---|---|---|
| 1 | Reconcile the 1,770-game power calculation | Done | `docs/PHASE3_PLAN.md` section 8.6a; `nflpred/evaluation/power.py`; `tests/test_phase3_power.py`. 1,770 / 272 = 6.5 regular seasons (6.2 with playoffs). At most 363 paired official games by the end of the 2027 regular season (the earlier "364" counted a game that cannot be official and assumed 100% coverage, and was the power of a test the decision rule forbids). Completion 2032 week 17 at 100% coverage, 2033 week 11 at 90%, 2034 playoffs at 75%. Power at the decision point: 80% / 34% / 15% for the full / half / quarter of the tune-window effect |
| 2 | B0 is the only official baseline; F1 is a frozen shadow | Done | `config/serving.toml` roles; the shadow ledger is a different file and chain; `nflpred predict show` opens only `primary.jsonl`; promoting anything needs a committed edit of `serving.toml` |
| 3 | No official prediction without a valid schedule witness | Done | `OfficialPrediction` refuses `official` without `witness_snapshot_id`; `decide_status` gives `schedule_not_witnessed`; the ledger re-derives status on every write and the audit re-derives it again. The 79 G1 predictions (`experiments/phase3/g1/`) remain provisional and are not in either ledger |
| 4 | Separate artifact ids, predictions and provenance for B0 and F1 | Done | model ids `mdl-af84bea4ab0af6973ade` (B0) and `mdl-69cccb3665bc07eb5327` (B0+F1_score_ridge); two ledgers with different genesis hashes; a model id can be registered in one ledger only (B0 is refused as shadow, the shadow as primary); the shadow's extracts carry its own rating account; B0 modules never import or name F1 (architecture test); B0 ledger bytes are identical with and without the shadow, and identical when the shadow fails (tests) |
| 5 | No 2026 outcome for tuning or candidate selection | Done | both artifacts are trained on 1999-2025 only (`train.last_season = 2025`, last training result known 2026-02-10); constants are the frozen Phase 2 values; serving code imports no metric, calibration or bootstrap module and names no scoring function (architecture test); `predict shadow-status` counts pairs and never reads an outcome |

## 2. What was built

| Piece | Where |
|---|---|
| Operational switches, official-issuance hold | `config/serving.toml`, `nflpred/serving_config.py` |
| Durable data horizon per snapshot | `nflpred/serving/horizon.py`, `experiments/serving/horizons/` (created for `snap-55b02cb76ac5a6f5` **before** the refresh; the refresh then replaced raw files, after which the sidecars no longer match and the file is the only way to read that snapshot's horizon) |
| Frozen shadow B0 + F1 | `nflpred/models/live_f1.py`, `nflpred/serving/shadow_f1.py` (extract with rating-input account folded into `bases_allowed` and `max_input_known_at`) |
| Ledgers | `nflpred/serving/ledger.py`: one append-only hash-chained file per role; registration by id, parameter hash and file SHA-256 before any entry; real clock only; `issued_at` within 120 s of the real time; nothing at or after kickoff; every entry is rebuilt from its stored extract and the registered artifact before it is accepted |
| Commands | `nflpred predict register | issue | audit | show | shadow-status` (no clock option) |
| Audit | `nflpred predict audit [--current-snapshot ID]`: chain; committed version is an exact byte prefix of the file (catches truncation); artifact hash and training window; per-entry rebuild; inputs known strictly before `as_of`; horizon file; witness; one official per game; cross-ledger checks |

One deviation from the approved plan text, recorded in section 9.2 of the plan: two ledger files (`primary.jsonl`, `shadow.jsonl`) instead of one `predictions.jsonl`, to satisfy condition 4 structurally.

## 3. Ledger state

| | primary (B0) | shadow (B0+F1_score_ridge) |
|---|---|---|
| registered model | `mdl-af84bea4ab0af6973ade`, params `dcfa0ced619e9f7b` | `mdl-69cccb3665bc07eb5327`, params `87b3c50ceb36276b` |
| entries | 1 registration + 79 provisional | 1 registration + 79 provisional |
| official | 0 | 0 |
| snapshot / data horizon | `snap-fa85e67ad20b7f7b`, created 2026-12-10T15:22:20Z, horizon 2026-12-10T15:20:30Z | same |
| `as_of` | 2026-12-10T15:20:30Z (the horizon) | same |
| schedule witness | `snap-55b02cb76ac5a6f5` (completed 2026-12-09T19:31:25Z, before `as_of`) held identical schedule fields for all 79 games | same |
| status | all provisional: `as_of` is not a final cutoff, issued before the final cutoff, horizon before the final cutoff; 64 of 79 are projections (a team has unplayed games ahead) | same |

`nflpred predict audit --current-snapshot snap-fa85e67ad20b7f7b`: 0 errors, 0 warnings. Registrations were committed (`d7ef495`) before the first entry existed.
The 15 games with no games ahead for either team (week 14) are the only ones that can become official before a later week; the Thursday game (MIN at NE, final cutoff 2026-12-10T23:45Z) cannot, because issuance is held.
The shadow's win probability minus B0's on the 79 games: mean -0.0115, sd 0.0218, largest absolute difference 0.0573. No outcome is involved.

## 4. Measured: does refresh + build + validate + snapshot fit inside the 90-minute window?

One real run on 2026-12-10 (`window_timing.log`), network as this container has it:

| Stage | Seconds | Notes |
|---|---:|---|
| `data update --through 2026` | 12.6 | 4 files changed and were downloaded (games 2.2 MB, injuries_2026 0.5 MB, players 7.7 MB, depth_charts_2026 84.7 MB), 110 unchanged, 2 identical |
| `data build` | 36.5 | incremental (per-season cache) |
| `data validate` | 72.1 | |
| `data snapshot` | 1.2 | |
| `predict issue` (both roles, 79 games, one as-of group) | 4.9 | for official issuance each distinct kickoff time is one more as-of group, about 1 s per role each |
| **Total** | **about 127 s (2.1 minutes)** | 2.4% of the 90-minute window |
| a second `data update` with nothing changed | 7.5 | |

Caveats stated plainly: a single run; a quiet Thursday with no new game results (a Sunday-night refresh after games is much larger because of play-by-play, but a pre-kickoff window refresh only sees the small game-week files); the upstream publisher's own latency is not measured and is outside our control; a scheduled runner's network may differ. **Compute time is not the constraint. The constraint is the horizon rule below.**

## 5. The official-eligibility rule as implemented (for review at G2)

A prediction is `official` only if all of these hold, otherwise it is `provisional` (and a violation that is impossible rather than merely ineligible raises and writes nothing):

1. `as_of` equals the game's final cutoff (witnessed kickoff minus 90 minutes); `issued_at` is at or after it and before kickoff; the snapshot was completed before `issued_at`; the snapshot's data horizon is at or after the cutoff.
2. Both teams have played every earlier game of the season that has a result available at `as_of` (`games_ahead` is 0 for both teams).
3. A schedule witness exists: an earlier Phase 1 snapshot, completed before `as_of`, holds identical schedule fields for the game.
4. Every input record has an allowed availability basis (`rule_event_lag`, `rule_event_lag_estimated`, `source_timestamp`, `observed_live`, `schedule_witnessed`; never `initial_load_backfill` or `none`) and was known strictly before `as_of`; for the shadow this includes every result the rating was fitted on.
5. The input guard passes (no unmodelled missing input, no unseen team).
6. The artifact was created before `issued_at` and trained only on results known strictly before `as_of`.
7. Ledger level: `official_enabled` is true, the model is registered in that role's ledger, the real clock agrees with `issued_at` within 120 s, and the game has no official entry yet in that ledger.

## 6. Decisions requested at G2

**D9 (needs a decision): the data horizon only advances when a raw file changes.** Rule 1 needs a snapshot whose `data_horizon` (the latest raw `fetched_at`) is at or after the final cutoff. A refresh in which nothing changes (the second `data update` above: 116 unchanged) records nothing, not even in `_ingest_log.jsonl`, so its snapshot would carry an older horizon and the game would be provisional although the data were just confirmed current. In the measured run four files changed within a day, and `games.csv`, injuries and depth charts do change during game week, so most windows will probably advance the horizon, but nothing guarantees it.
Options: (a) accept it, and treat missed windows as missing (coverage drops; completion dates in section 8.6a move out); (b) approve a small, additive change to the Phase 1 refresh command so that an "unchanged" confirmation is logged with its time, and let the horizon use the latest confirmation (a confirmation at T proves the data contained that content at T; it dates no record); (c) neither. My recommendation is (b), as a separate approved change; Phase 1 code is untouched until you decide.

**D10: flip `official_enabled`.** Official issuance stays held. When you are satisfied with the rule above and the entries, the switch is one reviewed commit. The earliest realistic official slate is Sunday 2026-12-13 (final cutoffs 16:30Z for the 18:00Z kickoffs, 19:35Z for 21:05Z, 19:55Z for 21:25Z, 23:50Z for the Sunday-night game; the Monday-night game's is 2026-12-14T23:45Z). An official entry exists only if someone (or a scheduled task you authorise) runs, inside each game's window:
`nflpred data update --through 2026 && nflpred data build && nflpred data validate && nflpred data snapshot --note "..." && nflpred predict issue --snapshot <new id>`; about two minutes of work.

## 7. What is not done, on purpose

No joint modelling (S3), no scoring of any window, no change to B0, `main`, `src/*`, `baseline_v0.py`, `tests/golden/*`, `config/default.toml`, `config/phase2.toml`, or Phase 1 code and tables.
