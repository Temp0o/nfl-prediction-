# Phase 3 G2b: official-eligibility review (owner's six items)

Container date 2026-12-10, real sweeps 18:12-18:15Z. Branch `claude/serene-gauss-rviang`; `origin/main` = `4388a70`, untouched (an ancestor of HEAD).
**`official_enabled = false` in `config/serving.toml` is unchanged. No official entry exists, none was written, and nothing in this report enables one.**
The G2 clearance was taken as: D9 option B (implemented), D10 (`official_enabled` stays false), and the six requests below.

| Item | Where answered | One-line result |
|---|---|---|
| 1. The complete rule, every condition and its enforcement | section 1 (+ `g2b_rules.txt`, `nflpred predict rules`) | 12 status rules O1-O12 and 6 write rules W1-W6; each lists the reason code, the code that enforces it and the tests that prove it. A test fails if the table and the code drift apart. |
| 2. How unchanged-source confirmations advance the horizon without weakening P1-P8 | section 2 | The horizon is the **earliest** per-source verification; a confirmation is accepted only for the byte-identical copy in the snapshot via a strong ETag; it never produces a `known_at`. |
| 3. Records without a defensible timestamp cannot enter an official prediction | section 3 | Six layers; 79/79 upcoming games pass the record-level re-check; a negative control taints one input and exactly the two games that depend on it drop to provisional. |
| 4. Dry run for the upcoming Sunday games, nothing written | section 4 | Real state: 13/13 provisional (window not open). Simulated windows: official-eligible only on the two timelines that satisfy every condition; 7 deliberately broken timelines are blocked. Ledgers byte-identical. |
| 5. Refresh, validate, snapshot, issue sequence | section 5 | A **window snapshot** completed after the cutoff and before issuance is required and enforced; proven over a 11^3 timeline grid. One structural fix (D11) was needed to make this possible. |
| 6. Missed windows stay missing | section 6 | Three independent refusals (status type, ledger, audit); no clock/time option exists; tested. |

## 0. What changed since G2 (so you can review the diff)

* Phase 1 (the only permitted change, D9-B): `nflpred/data/download.py` (+30/-6) and `nflpred/data/settings.py` (+2). `update_item` now also appends one line per source check to `data/v1/raw/_source_checks.jsonl`. The fetch record, the sidecars and `fetch_kind` are untouched, and no Phase 1 table, test expectation or config changed. `git diff 4388a70 -- nflpred/data` is exactly these two files.
* New: `nflpred/serving/rules.py` (the rule table), `eligibility.py` (read-only check, no ledger import), `window.py` (window snapshot).
* Changed: horizon file version 2, `SnapshotInfo.horizon_basis`, `status.py` (rule O5), `engine.py` (`records_defensible`), `ledger.py`/`audit.py` (horizon basis recorded and re-checked), `features/provenance.py` + `serving/extract.py` (indoor-record basis gate, see section 3).
* Frozen and verified unchanged: `src/*`, `baseline_v0.py`, `tests/golden/*`, `config/default.toml`, `config/phase2.toml` (diff vs `b6392f4` is empty); B0 and F1 artifacts and ledgers (`experiments/ledger/*.jsonl` unmodified in the working tree); `baseline verify` reproduces 28/28 configurations (largest difference 2.78e-17, everything else bitwise).
* No reserved window was scored or evaluated in this stage (validation 2022-23, contaminated 2024-25, 2026 informational): the checks read schedule, record availability and provenance, and no model, parameter or tuning choice changed. B0 stays the only official baseline and F1 a frozen shadow; the market is not used.

## 1. The complete official-eligibility rule (item 1)

A prediction is `official` only if **every** status rule O1-O12 holds (decided in one place, `predictions/status.py::decide_status`, then restated by the `OfficialPrediction` constructor so a hand-built object cannot skip it) and, at write time, **every** write rule W1-W6 holds (checked by the ledger, which rebuilds the prediction from the stored extract before it writes). A rule that is not met has one of four outcomes: **provisional** (the entry is still recorded, labelled provisional, never counted as official), **withheld** (nothing is built), **impossible** (the combination raises and cannot be constructed), **refused** (the ledger will not write it).

The table below is generated from `nflpred/serving/rules.py`, which `tests/test_phase3_rules.py` checks against the code: every reason code `decide_status` can emit is listed, every listed code is really emitted, every `enforced_in` symbol exists in its file, and every cited test exists. The plain-text version is `experiments/phase3/s2/g2b_rules.txt` (`python -m nflpred predict rules`).

| id | kind | condition | if not met | enforced in | proven by (tests/…) |
|---|---|---|---|---|---|
| O1 | status | as_of is the game's final cutoff = witnessed kickoff - 90 minutes. Anything built as of another moment is a provisional, as-of-now prediction. *(section 5 (official features are built at the final cutoff))* | provisional (`as_of_is_not_the_final_cutoff`) | `predictions/status::choose_as_of`<br>`predictions/status::decide_status`<br>`predictions/types::OfficialPrediction` | `test_every_status_rule_has_a_negative_control_that_blocks_official`<br>`test_choose_as_of_prefers_the_final_cutoff_only_when_it_can_be_official` |
| O2 | status | issued_at >= the final cutoff: the entry is made in the window, never before it. *(section 5 condition 1)* | provisional (`issued_before_final_cutoff`) | `predictions/status::decide_status`<br>`predictions/types::OfficialPrediction` | `test_every_status_rule_has_a_negative_control_that_blocks_official`<br>`test_provisional_when_issued_before_the_final_cutoff` |
| O3 | status | issued_at < kickoff: nothing is ever recorded for a game that has started. *(section 5 condition 2)* | impossible | `predictions/status::decide_status`<br>`predictions/types::OfficialPrediction`<br>`serving/ledger::Ledger`<br>`serving/issue::issue_role` | `test_every_status_rule_has_a_negative_control_that_blocks_official`<br>`test_a_missed_window_stays_missing`<br>`test_nothing_is_written_for_a_game_that_has_started` |
| O4 | status | data_horizon >= the final cutoff: the data had the chance to contain everything known by the cutoff. *(section 5 condition 3)* | provisional (`data_horizon_before_final_cutoff`) | `predictions/status::decide_status`<br>`predictions/types::OfficialPrediction`<br>`serving/horizon::derive` | `test_every_status_rule_has_a_negative_control_that_blocks_official`<br>`test_official_status_is_exactly_the_ordered_timeline`<br>`test_a_partial_refresh_cannot_vouch_for_the_sources_it_did_not_check` |
| O5 | status | The data horizon is the EARLIEST per-source verification time (a version 2 horizon file): every raw source was downloaded, re-downloaded identical, or ETag-confirmed unchanged (the very copy in the snapshot, no later than the snapshot) at or after it. A legacy horizon (the latest fetch) never qualifies. *(decision D9-B (closes a gap in the first S2 design))* | provisional (`data_horizon_not_all_sources_verified`) | `serving/horizon::derive`<br>`serving/horizon::verify`<br>`serving/snapshot::SnapshotInfo`<br>`predictions/status::decide_status`<br>`serving/ledger::Ledger`<br>`serving/audit::audit_role` | `test_every_status_rule_has_a_negative_control_that_blocks_official`<br>`test_a_legacy_latest_fetch_horizon_is_never_enough_for_official`<br>`test_an_official_entry_needs_a_horizon_verified_for_every_source`<br>`test_a_full_sweep_of_strong_unchanged_confirmations_advances_the_horizon_without_touching_the_fetch_record` |
| O6 | status | snapshot_created_at <= issued_at (read from the stored manifest), and data_horizon <= snapshot_created_at, as_of <= issued_at, as_of <= data_horizon. *(section 5 condition 4; P1)* | impossible | `predictions/status::decide_status`<br>`predictions/types::OfficialPrediction`<br>`serving/snapshot::read_snapshot_info`<br>`serving/horizon::derive`<br>`serving/window::create_window_snapshot` | `test_every_status_rule_has_a_negative_control_that_blocks_official`<br>`test_a_snapshot_completed_before_the_final_cutoff_is_never_official`<br>`test_issuing_before_the_snapshot_exists_is_impossible`<br>`test_a_plain_snapshot_of_unchanged_tables_is_the_old_snapshot`<br>`test_each_window_gets_its_own_snapshot_over_the_same_unchanged_table_blobs` |
| O7 | status | Every record that reached a feature has an ALLOWED basis (rule_event_lag, rule_event_lag_estimated, source_timestamp, observed_live, schedule_witnessed), a known_at that exists and is strictly before as_of, and max_input_known_at is computed from those records. `initial_load_backfill`, `none` and anything unrecognised are never evidence of availability; a record without a defensible time is excluded or refuses the prediction, never imputed. This covers each team's Elo source, the roof history behind indoor_prior and (shadow only) every result the rating was fitted on. *(section 5 condition 5; P2, P3, P4)* | provisional (`provenance_not_established`) | `features/provenance::provenance_table`<br>`features/provenance::basis_of_result`<br>`features/provenance::known_at_from_fetch`<br>`features/pit::available_prefix`<br>`serving/shadow_f1::rating_provenance`<br>`predictions/engine::records_defensible`<br>`predictions/engine::build_prediction`<br>`predictions/types::assert_prediction_asof`<br>`serving/audit::audit_role` | `test_records_without_a_defensible_availability_basis_cannot_be_official`<br>`test_a_record_without_a_known_at_cannot_reach_a_prediction`<br>`test_the_ledger_refuses_an_official_entry_built_on_an_indefensible_input`<br>`test_the_audit_flags_an_official_entry_built_on_an_indefensible_input`<br>`test_a_source_record_with_a_non_evidence_basis_makes_the_game_non_official`<br>`test_an_indoor_prior_record_with_a_non_evidence_basis_also_makes_the_game_non_official`<br>`test_a_played_game_without_any_availability_time_is_refused_not_imputed`<br>`test_an_initial_load_timestamp_is_never_evidence_of_availability`<br>`test_a_rating_input_with_an_unusable_basis_blocks_official_eligibility`<br>`test_confirmations_never_produce_a_known_at` |
| O8 | status | The schedule facts used (teams, kickoff, stadium, neutral site, game type, division flag, rest) are witnessed: the most recent OTHER Phase 1 snapshot completed strictly before as_of holds identical values. No witness, a missing game or any difference leaves the entry provisional. *(section 5 condition 6; P5)* | provisional (`schedule_not_witnessed`) | `features/provenance::schedule_witness`<br>`serving/snapshot::find_witness`<br>`predictions/types::OfficialPrediction`<br>`serving/audit::audit_role` | `test_every_status_rule_has_a_negative_control_that_blocks_official`<br>`test_no_witness_means_no_official_even_with_everything_else_in_place`<br>`test_a_schedule_change_after_the_witness_is_detected_per_field` |
| O9 | status | games_ahead = 0 for both teams: no multi-week projection is ever official. *(section 5 condition 7)* | provisional (`projection_games_ahead`) | `features/provenance::games_ahead`<br>`predictions/status::decide_status`<br>`predictions/types::OfficialPrediction` | `test_every_status_rule_has_a_negative_control_that_blocks_official`<br>`test_games_ahead_is_zero_only_for_the_next_slate` |
| O10 | status | The input guard passes: no feature that was never missing in training is missing, and both teams are known. Otherwise NO prediction is built (withheld; nothing is recorded). *(section 5 condition 8; the input guard)* | withheld (`input_guard_failed`) | `predictions/guard::InputGuard`<br>`predictions/engine::build_prediction` | `test_every_status_rule_has_a_negative_control_that_blocks_official`<br>`test_unmodelled_missing_input_is_refused_not_imputed` |
| O11 | status | The model artifact was created at or before issued_at. *(section 5 condition 9)* | provisional (`model_artifact_created_after_issue`) | `predictions/status::decide_status`<br>`serving/ledger::Ledger` | `test_every_status_rule_has_a_negative_control_that_blocks_official`<br>`test_artifact_creation_after_issue_downgrades` |
| O12 | status | The model was trained only on results whose availability time is strictly before as_of; otherwise the combination is impossible. *(section 5 information rule; no-leak training)* | impossible | `predictions/status::decide_status`<br>`models/live_b0::fit_artifact` | `test_every_status_rule_has_a_negative_control_that_blocks_official`<br>`test_a_model_trained_on_results_known_at_or_after_as_of_is_refused` |
| W1 | write | Official issuance is enabled (config/serving.toml [issuance] official_enabled). While false, an official-eligible game is HELD: reported, never written. *(decision D10 / the G2 hold)* | refused | `serving/ledger::Ledger`<br>`serving/issue::issue_role`<br>`serving_config::load_serving_config` | `test_official_entries_need_the_g2_switch_a_witness_and_are_unique`<br>`test_official_eligible_games_are_held_while_closed_and_issued_when_open` |
| W2 | write | issued_at is within 120 seconds of the real system clock, and only the real clock may write to the repository ledger. The command line has no clock or time option. *(section 9.2: no backdating)* | refused | `serving/ledger::Ledger`<br>`serving/ledger::SystemClock`<br>`cli_predict::register` | `test_a_backdated_or_forward_dated_entry_is_refused`<br>`test_only_the_real_clock_may_write_to_the_repository_ledger_directory`<br>`test_the_command_line_has_no_way_to_set_the_time` |
| W3 | write | The real clock is before kickoff when the entry is written; nothing is recorded for a started game and nothing is filled in afterwards. *(section 9.2: missed windows stay missing)* | refused | `serving/ledger::Ledger`<br>`serving/issue::issue_role`<br>`serving/audit::audit_role` | `test_a_missed_window_stays_missing`<br>`test_nothing_is_written_for_a_game_that_has_started` |
| W4 | write | At most one official entry per (game, role), immutable; nothing provisional after the official entry. *(section 9.2: at most one official per game per role)* | refused | `serving/ledger::Ledger`<br>`serving/audit::audit_role` | `test_official_entries_need_the_g2_switch_a_witness_and_are_unique` |
| W5 | write | The prediction rebuilds identically from its stored extract, the registered artifact and the horizon basis the entry records, and the model is registered in that role's ledger with the same parameters and artifact file hash. *(section 9.2 / P7: reproducibility)* | refused | `serving/ledger::recompute`<br>`serving/ledger::Ledger`<br>`serving/audit::audit_role` | `test_an_entry_that_does_not_follow_from_its_extract_is_refused`<br>`test_registration_rules` |
| W6 | write | B0 (primary) and the frozen F1 shadow have separate ledgers, ids, genesis hashes and registrations; a shadow entry can never be written to the primary ledger. *(owner condition 4 (S2): separate roles)* | refused | `serving/ledger::Ledger`<br>`serving/audit::audit_cross` | `test_a_shadow_prediction_cannot_enter_the_primary_ledger`<br>`test_the_two_ledgers_have_separate_genesis_hashes` |


How the plan's wording maps to this table: section 5 conditions 1-9 = O2, O3, O4(+O5), O6, O7, O8, O9, O10, O11; the as-of rule and the no-leak training rule = O1, O12; P1 = O6; P2-P4 = O7; P5 = O8; P6 = governed by "B0's inputs only" (the shadow's extra inputs are labelled, section 3); P7 = W5; P8 = the audit column of O5, O7, O8, W3-W6; the G2 hold (D10) = W1.

Two things the table makes explicit that the plan only implied:
* **O5 is new** (D9-B). The first S2 design computed the data horizon as the *latest* fetch time, so one source refreshed after the cutoff could have vouched for all the others. This is a gap in my own earlier design, not in your approval; it is closed by defining the horizon as the *earliest* per-source verification (section 2).
* **W1-W6 are separate from O1-O12.** An entry that is status-eligible still cannot be written unless the real clock, the registered model, the uniqueness rule and the rebuild check also hold.

## 2. How unchanged-source confirmations advance the horizon without weakening P1-P8 (item 2)

**What is recorded (Phase 1, additive).** Every refresh check of a raw source now appends `{"at", "key", "result", "method", "sha256", "etag"}` to `_source_checks.jsonl`. `result` is `unchanged`, `same_content` or `downloaded`; absent or errored checks write nothing. `method` is `etag` (the server answered "not modified" to the stored strong ETag) or `last_modified+length` (weak, recorded but never counted). This is a **different file** from the fetch record, so `fetch_kind` (`initial_load` vs `refresh`) and every sidecar `known_at` input are exactly as before.

**How the horizon is derived (`serving/horizon.py::derive`, file version 2).**
1. For each raw file in the snapshot manifest, `verified_current_at` is the latest of (a) the time that exact copy was fetched, and (b) the times of confirmations that pass **all three** tests: same `sha256` as the manifest's copy (so it vouches for *that* file, not a different version); `at <= snapshot created_at`; `method == "etag"`.
2. `data_horizon` = the **minimum** of those times over **all** raw files. One source not re-verified after the cutoff holds the whole horizon back before the cutoff, so O4 fails.
3. `latest_fetch` (the old definition) is still stored, labelled as such, and a version-1 horizon file (snapshots A and B, written before D9-B) is read as basis `latest_fetch` and is **never** accepted for official (O5).

Real example (snapshot C, `snap-72734f4834edcd0e`): horizon `2026-12-10T18:12:06Z` (the oldest verification, `pbp/play_by_play_1999.csv.gz`), latest fetch `18:12:07Z`; 115 sources verified by unchanged-confirmation, 1 by a fresh download (`games/games.csv`, which really changed). Quiet sweep (snapshot D, `snap-ec4fab2fb7936adb`): all 116 sources verified by confirmation, horizon `18:13:51Z` although the latest *fetch* is still `18:12:07Z`. That is the point: a quiet sweep now advances the horizon, and still records that nothing was downloaded.

**What a confirmation proves, and what it does not.**
* It proves: at time `at`, the source still served the same bytes (strong ETag) as the copy in the snapshot. So the snapshot cannot be missing anything the source had published by `at`. That is an **upper bound on what the data can contain**.
* It does not prove when any individual record first became available. A confirmation is never a `known_at`. An `initial_load` copy is never a `known_at` either. Record availability still comes only from the closed registry of bases in P2 (`rule_event_lag` = observed game end + 36 h, and so on), exactly as before.

**Why P1-P8 are not weakened (each mapped to the guarantee and its test).**

| Req. | Guarantee after D9-B | Proof |
|---|---|---|
| P1 | The horizon is only an upper bound (`as_of <= data_horizon <= snapshot_created_at <= issued_at`), stored in a durable file and re-derived by `audit`; the entry records the basis it was built under. | `test_phase3_horizon.py` (14), `test_a_snapshot_completed_before_the_final_cutoff_is_never_official` |
| P2 | The registry is unchanged and closed. `unchanged_confirmation` is **not** a basis; it appears only in the horizon file (`verified_by`). | `test_confirmations_never_produce_a_known_at` (AST check: nothing under `nflpred/features/` imports `serving.horizon` or reads the source-check log) |
| P3 | A record reaches a feature only with an allowed basis and `known_at < as_of`; the log is not read by the builder, so it cannot change any `known_at` or any feature value. | `test_phase3_pit.py`, `test_records_without_a_defensible_availability_basis_cannot_be_official` |
| P4 | Unverifiable records stay excluded/refused. A confirmation cannot "rescue" an untimed or `initial_load_backfill` record. | `test_an_initial_load_timestamp_is_never_evidence_of_availability`, `test_a_played_game_without_any_availability_time_is_refused_not_imputed` |
| P5 | The schedule witness is still "most recent OTHER Phase 1 snapshot created strictly before `as_of` with identical schedule fields". A confirmation proves nothing about schedule values; the witness is a different snapshot. | `test_no_witness_means_no_official_even_with_everything_else_in_place` |
| P6 | Unchanged = same bytes, so the vintage is the same one the snapshot id pins. Only B0's inputs are allowed; F1's extra rating inputs are separately gated (section 3). | `test_a_rating_input_with_an_unusable_basis_blocks_official_eligibility` |
| P7 | The entry stores the extract **and** `data_horizon_basis`; the ledger rebuilds the prediction under that basis, so a prediction made under a weaker basis cannot masquerade as a verified one. | `test_an_official_entry_needs_a_horizon_verified_for_every_source` |
| P8 | `audit` recomputes with the entry's own basis and cross-checks it against the stored horizon file. | `test_phase3_issue.py` audit tamper test |

**Quiet-sweep disclosure (D11).** Phase 1 snapshots are content-addressed: re-snapshotting identical tables returns the *old* snapshot with its *old* `created_at`. So on a quiet sweep (nothing changed) the plain `data snapshot` can never produce "a snapshot completed after the cutoff", and D9-B alone would have been unusable on a quiet Sunday. I did not change Phase 1 for this. `nflpred predict window-snapshot` snapshots the unchanged validated tables **plus** one small `serving/window_stamp.json` (time, raw-manifest hash, source-check-log hash and line count). The table blobs are byte-identical to the plain snapshot's (verified on the real tables, and C/D above share table blobs but have different stamps and ids). It is a new component the plan did not list; it is additive, and `source.kind` stays `phase1_processed` so these snapshots can serve as schedule witnesses for later windows.

**Honest limits of D9-B.** (1) It trusts the server's strong-ETag contract for byte-identity; weak or missing ETags never count. (2) The horizon says "the data was current at time T"; it cannot say a record that arrived at the source *before* T but that the source mislabels was available earlier. That is what the bases in P2 govern, not the horizon.

## 3. Records without a defensible availability timestamp cannot enter an official prediction (item 3)

**Six layers, each tested to fail closed:**
1. **Source:** Phase 1 gives each played game `result_available_at` and a basis (`rule_game_end_plus_buffer`, `rule_kickoff_plus_fallback`); the registry maps them to `rule_event_lag` / `rule_event_lag_estimated`. Anything else is `none`.
2. **Builder** (`features/pit.py::available_prefix`): a record with a disallowed basis, no `known_at`, or `known_at >= as_of` is excluded; a played game with no availability time is **refused, not imputed** (`test_a_played_game_without_any_availability_time_is_refused_not_imputed`).
3. **Provenance table** (`features/provenance.py`): counts excluded records by reason and sets `bases_allowed` only if every contributing record is allowed. Closed in this stage: the **roof history behind `indoor_prior` was never basis-gated** (only counted); it now carries `indoor_n_disallowed_basis` and is folded into `bases_allowed`.
4. **Engine** (`predictions/engine.py::records_defensible`): re-checks the stored extract record by record (basis in `OFFICIAL_BASES`, `known_at` exists and `< as_of`, no disallowed indoor or rating records) rather than trusting the flag; failure gives `provenance_not_established` (rule O7).
5. **Types:** `OfficialPrediction` re-asserts the as-of guard on `max_input_known_at`, computed from the provenance table.
6. **Ledger + audit:** the ledger rebuilds from the extract and refuses an official entry built on an indefensible input; `audit` re-checks every extract record of every official entry.

**Real evidence (`experiments/phase3/s2/g2b_input_evidence.txt`, from `g2b_input_evidence.py`, snapshot D):**

| Check | Result |
|---|---|
| Played history in the snapshot | 7,469 games: 5,869 `rule_game_end_plus_buffer` (to `rule_event_lag`), 1,600 `rule_kickoff_plus_fallback` (to `rule_event_lag_estimated`; all 1999-2018, latest 2018-10-30); **0 without `result_available_at`** |
| B0, 79 upcoming games | 158 Elo source records, all `rule_event_lag`; 0 without `known_at`; 0 with a latest input at or after `as_of`; 15,735 roof-history records, 0 with a disallowed basis |
| Record-level re-check | **79 of 79** games pass; `bases_allowed` true for all 79 |
| F1 shadow extra inputs | 1,332 rating-input games, all `rule_event_lag`, all allowed |
| Negative control | Taint `result_available_basis` of `2026_13_CIN_CLE` to `initial_load_backfill` in a *copy* of the table: exactly the two games that use it as an Elo source (`2026_14_ATL_CLE`, `2026_14_KC_CIN`) drop to provisional with `provenance_not_established`; the other 11 stay eligible. Untouched table: 13 of 13 eligible. |

Tests (all in the full suite): `test_records_without_a_defensible_availability_basis_cannot_be_official`, `test_a_record_without_a_known_at_cannot_reach_a_prediction`, `test_the_ledger_refuses_an_official_entry_built_on_an_indefensible_input`, `test_the_audit_flags_an_official_entry_built_on_an_indefensible_input`, plus the `test_phase3_pit.py` basis tests and the shadow rating-input test.

**What "defensible" means here, stated plainly.** A defensible time is one produced by a documented, conservative **rule**, not an observation: a result is treated as available 36 h after the last play (`rule_event_lag`). That is a modelling choice approved in P2, not a measurement of when the data actually appeared. Two consequences you should be aware of: (a) 1,600 old games (1999-2018) use an *estimated* game end (`rule_event_lag_estimated`); no *source record* of an upcoming game is estimated (all 158 are `rule_event_lag`); the estimated records influence a 2026 prediction only as long-settled history inside the Elo recursion and the roof history (2,250 roof-history inputs flagged), and are counted and listed in `degraded`, as P2 specifies. Their modelled availability times are at least eight years before `as_of`, so no ordering decision depends on them. If you prefer official entries to refuse any estimated input, that is a one-line change plus a decision for you, not something I applied. (b) `observed_live` (our own first-seen time) is allowed but not used by B0 yet; only 4 sources carry `fetch_kind = refresh` so far.

## 4. Dry-run eligibility for the upcoming Sunday games (item 4)

Command (read-only, no clock or time option, imports no ledger/issue/audit code, proven by an AST test):
`python -m nflpred predict eligibility --snapshot snap-ec4fab2fb7936adb --week 14 --slate sunday [--simulate-window]`.
Outputs: `g2b_eligibility_sunday.txt` (13 games x B0 and F1, real state + 9 scenarios per role), `g2b_eligibility_thursday.txt` (MIN@NE) and `g2b_eligibility_monday.txt` (PIT@JAX); the Thursday and Monday games are in the real-state check only.

**Cutoffs (witnessed kickoff - 90 min, all UTC):**

| Game(s) | Kickoff | Final cutoff (earliest moment an official entry may be issued) |
|---|---|---|
| MIN@NE (Thursday) | 12-11 01:15Z | 12-10 23:45Z |
| 9 games: ATL@CLE, CHI@MIA, DEN@NYJ, HOU@WAS, IND@PHI, KC@CIN, NO@CAR, TB@BAL, TEN@DET | 12-13 18:00Z | 12-13 16:30Z |
| LAC@LV | 12-13 21:05Z | 12-13 19:35Z |
| LA@SF, NYG@SEA | 12-13 21:25Z | 12-13 19:55Z |
| BUF@GB | 12-14 01:20Z | 12-13 23:50Z |
| PIT@JAX (Monday) | 12-15 01:15Z | 12-14 23:45Z |

**Real state now (18:15Z, window closed to official):** all 13 Sunday games, both roles: `provisional`. O1, O2, O4 are `N` (as-of is not the cutoff, issuance would be before the cutoff, horizon before the cutoff). O5 (horizon verified for every source), O7 (provenance), O8 (schedule witnessed), O9 (games_ahead 0), O10 (input guard), O11 (artifact) are `Y` for every game. Every Elo source basis is `rule_event_lag`.

**Simulation of the window (clearly labelled SIMULATION; the times are claims about a window that has not happened; nothing can be written):**

| Scenario | Expected | Result (13 games x 2 roles) |
|---|---|---|
| on_time: full sweep +1 min after the cutoff, snapshot +3, issue +5 | official-eligible | **13/13 official-eligible both roles (HELD: official_enabled = false)** |
| late_in_window: sweep +60, snapshot +62, issue +80 (10 min before kickoff) | official-eligible | 13/13 official-eligible (HELD) |
| sweep_before_cutoff: last sweep 10 min before the cutoff | provisional | 13/13 provisional (`data_horizon_before_final_cutoff`, `as_of_is_not_the_final_cutoff`) |
| partial_sweep: one source last verified 3 h before the cutoff | provisional | 13/13 provisional (the horizon is the minimum) |
| snapshot_before_cutoff: snapshot 5 min before the cutoff | provisional | 13/13 provisional |
| legacy_horizon: only a latest-fetch (v1) horizon | provisional | 13/13 provisional (`data_horizon_not_all_sources_verified`) |
| no_witness: no earlier snapshot | provisional | 13/13 provisional (`schedule_not_witnessed`) |
| issued_before_snapshot | impossible | 13/13 impossible |
| issued_after_kickoff | not built | 13/13 not built |

Every row "MATCHES" its expectation for both roles. **No entry was written:** `experiments/ledger/primary.jsonl` and `shadow.jsonl` are unmodified (80 lines each: 1 model registration + 79 provisional predictions, 0 official), and the audit after the real sweeps reports 0 errors, 0 warnings.

## 5. The refresh, validate, snapshot, issuance sequence (item 5)

For each cutoff slot (a slot is a distinct cutoff time; the 18:00Z games share one):

```
data update   -> data build   -> data validate   -> predict window-snapshot   -> predict issue
(verifies all    (rebuilds only    (0 ERROR to        (stamps a NEW snapshot      (builds as_of = cutoff, checks the
 116 sources)     changed tables)   continue)          after the sweep)            gate, writes only if everything holds)
```

* The sweep must start **at or after** the final cutoff, because O4 requires `data_horizon >= cutoff` and the horizon is the earliest per-source verification.
* The window snapshot must be created **after** the sweep and **before** issuing: `data_horizon <= snapshot_created_at <= issued_at` (O6). A snapshot completed before the cutoff has a horizon before the cutoff and fails O4; an `issued_at` before the snapshot is `impossible` (the manifest's creation time is read from the store, not trusted from a flag).
* `issue` takes its own real clock; `issued_at` must be within 120 s of it (W2) and before kickoff (W3).
* The schedule witness (O8) must be a *different* earlier snapshot created strictly before the cutoff, which is why the previous slot's or day's window snapshot (or the S2 snapshots A/B/C/D) serves as the witness for the next.

**Measured timing (real, `window_timing_g2b.log`):** update 8.1 s (7.1 s quiet), build 2.2 s (1.7 s), validate 63-64 s, window snapshot 1.7-3.6 s, issue about 5 s (S2 measurement). Sweep + snapshot is 75-80 s, then issue about 5 s, so one slot takes roughly 90 s end to end against a window of 90 minutes. Validation is the long step and runs before the snapshot, so it sits inside the cutoff-to-kickoff window, never outside.

**Evidence the order is enforced, not merely followed:** `test_official_status_is_exactly_the_ordered_timeline` runs 11 x 11 x 11 combinations of (sweep, snapshot, issue) times around the cutoff and kickoff and asserts a status of `official` **iff** `cutoff <= sweep <= snapshot <= issue < kickoff`. Real data shows the same: the two real sweeps C and D produced snapshots with identical table blobs but different ids, stamps and horizons (18:12:06Z and 18:13:51Z), because D swept with nothing changed.

**Operational prerequisites worth knowing before enabling (nothing here is automated yet):**
* The code tree must be clean and committed (`git_info` ignores only `experiments/` and `data/`), because the entry records the code commit.
* Each distinct cutoff needs its own sweep + snapshot + issue after that cutoff. The Sunday 18:00Z games, LAC@LV, the two 21:25Z games and BUF@GB are four separate slots on Sunday. Issuing a later slot's game from an earlier slot's snapshot is provisional (horizon before its cutoff).
* Nothing runs the sequence by itself. A person (or a scheduled task you approve) runs it. If nobody does, the window is missed, see item 6.

## 6. Missed windows remain missing (item 6)

"Missed" means no official entry was issued while `cutoff <= now < kickoff`. After kickoff nothing can create one:
1. **Status type (O3):** `OfficialPrediction` raises if `issued_at >= kickoff`; `issue_role` records the game in `started` and builds nothing for it.
2. **Ledger (W3):** `Ledger` raises `it is ..., at or after kickoff ...: nothing may be recorded for a started game` using the **real** clock, regardless of what `issued_at` the caller claims.
3. **No backdating (W2):** `issued_at` must be within 120 s of the real clock; the repository ledger directory accepts only `SystemClock`; the CLI has **no** clock, time or "as of" option (`test_the_command_line_has_no_way_to_set_the_time`).
4. **Audit (W3):** an entry whose `written_at` is at or after kickoff is an error.
5. **Uniqueness (W4):** at most one official per (game, role), and nothing provisional after one.

Tests: `test_a_missed_window_stays_missing`, `test_nothing_is_written_for_a_game_that_has_started`, `test_a_backdated_or_forward_dated_entry_is_refused`, `test_only_the_real_clock_may_write_to_the_repository_ledger_directory`. A later provisional entry for the same game is also impossible after kickoff (nothing is recorded for a started game).

**Limit to know:** a missed window is visible as an absent official entry plus the game appearing in the `started` list of that `issue` run; the run's report is printed, not persisted. A persistent "no official entry before kickoff" line in `audit` would make it permanent; I have not added it. It would be additive and I can do it if you want.

## Findings of this stage that you should know about

1. **Min-vs-max horizon (O5).** My first S2 definition (max of fetch times) would have let a partial sweep claim the horizon. Fixed in the D9-B design; all current official-eligibility results use the earliest verification.
2. **Snapshot content-addressing (D11).** A quiet sweep could not yield a fresh snapshot. Fixed by the additive window snapshot; Phase 1 code is untouched beyond the permitted source-check log.
3. **Indoor-prior record bases were never gated** (counted, not enforced). Now enforced. Effect on the real 79 games: none (0 disallowed), but a tainted roof record now makes the dependent games provisional (tested).
4. **Engine re-check** of records at status time instead of trusting the stored flag.
5. **Estimated-time inputs** (1999-2018 games) are allowed under P2; see section 3 for the option to forbid them.
6. **The previous S2 snapshots A and B** have version-1 horizons; they stay valid as provisional/witness material, never as official-horizon snapshots.

## What enabling official issuance would take (not done)

Per D10, a separate commit editing `official_enabled = true` in `config/serving.toml`, approved by you, followed by the section 5 sequence run inside each window. **That change has not been made, staged or committed.**

## Verification (this stage)

* Full test suite on the final tree: **609 passed** in 383 s, exit 0 (the same count as at code commit `02ad8d7`; this stage added no code after it).
* `python -m nflpred baseline verify`: 28/28 configurations reproduce (max |diff| 2.78e-17; all others bitwise).
* `python -m nflpred predict audit`: 0 errors, 0 warnings; primary and shadow 80 entries each, hash chains intact, committed bytes are an exact prefix of the working files.
* Frozen files unchanged: `src`, `baseline_v0.py`, `tests/golden`, `config/default.toml`, `config/phase2.toml` (0 diff lines vs `b6392f4`). Phase 1 changes limited to `nflpred/data/download.py` and `settings.py` (+32/-6).
* `origin/main` = `4388a70`, an ancestor of HEAD; nothing pushed to or merged into `main`.
