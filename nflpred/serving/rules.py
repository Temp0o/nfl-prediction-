"""The complete official-eligibility rule (docs/PHASE3_PLAN.md section 5, the P1-P8 provenance requirements of section 9.1, and decision D9-B),
written as data: each condition, what happens when it is not met, WHERE the code enforces it and WHICH tests prove it.

This table is not documentation that can drift: `tests/test_phase3_rules.py` checks that every reason code `decide_status` can emit is listed here,
that every listed code is really emitted, that every `enforced_in` symbol exists in the named file and every `tests` entry names a test that exists.
`nflpred predict rules` prints it.

A game's prediction is `official` only if EVERY `status` rule holds and, at write time, every `write` rule holds. There is no other route to an
official entry: `decide_status` is the only place a status is chosen, and the ledger rebuilds the prediction from its stored extract before it writes.
"""
from __future__ import annotations

from dataclasses import dataclass

PROVISIONAL = "provisional"
WITHHELD = "withheld"
IMPOSSIBLE = "impossible"          # the combination raises: nothing is built, nothing can be recorded
REFUSED = "refused"                # the ledger refuses the write


@dataclass(frozen=True)
class Rule:
    id: str
    kind: str                       # "status" (decided by decide_status / the engine) | "write" (checked by the ledger) | "audit-only"
    origin: str                     # where the requirement comes from
    text: str
    reason: str | None              # the reason code decide_status emits when unmet (None for impossible / withheld / write rules)
    unmet: str                      # PROVISIONAL | WITHHELD | IMPOSSIBLE | REFUSED
    enforced_in: tuple[str, ...]
    tests: tuple[str, ...]


G = "tests/test_phase3_official_gate.py::"
E = "tests/test_phase3_engine.py::"
L = "tests/test_phase3_ledger.py::"
I = "tests/test_phase3_issue.py::"
P = "tests/test_phase3_pit.py::"
S = "tests/test_phase3_shadow.py::"
H = "tests/test_phase3_horizon.py::"
X = "tests/test_phase3_estimated.py::"
W = "tests/test_phase3_windows.py::"
R = "tests/test_phase3_rollout.py::"

RULES: tuple[Rule, ...] = (
    # ------------------------------------------------------------------ the as-of and the window (section 5 conditions 1 and 2)
    Rule("O1", "status", "section 5 (official features are built at the final cutoff)",
         "as_of is the game's final cutoff = witnessed kickoff - 90 minutes. Anything built as of another moment is a provisional, as-of-now prediction.",
         "as_of_is_not_the_final_cutoff", PROVISIONAL,
         ("nflpred/predictions/status.py::choose_as_of", "nflpred/predictions/status.py::decide_status", "nflpred/predictions/types.py::OfficialPrediction"),
         (G + "test_every_status_rule_has_a_negative_control_that_blocks_official", E + "test_choose_as_of_prefers_the_final_cutoff_only_when_it_can_be_official")),
    Rule("O2", "status", "section 5 condition 1",
         "issued_at >= the final cutoff: the entry is made in the window, never before it.",
         "issued_before_final_cutoff", PROVISIONAL,
         ("nflpred/predictions/status.py::decide_status", "nflpred/predictions/types.py::OfficialPrediction"),
         (G + "test_every_status_rule_has_a_negative_control_that_blocks_official", E + "test_provisional_when_issued_before_the_final_cutoff")),
    Rule("O3", "status", "section 5 condition 2",
         "issued_at < kickoff: nothing is ever recorded for a game that has started.",
         None, IMPOSSIBLE,
         ("nflpred/predictions/status.py::decide_status", "nflpred/predictions/types.py::OfficialPrediction", "nflpred/serving/ledger.py::Ledger",
          "nflpred/serving/issue.py::issue_role"),
         (G + "test_every_status_rule_has_a_negative_control_that_blocks_official", G + "test_a_missed_window_stays_missing",
          L + "test_nothing_is_written_for_a_game_that_has_started")),
    # ------------------------------------------------------------------ the data (section 5 conditions 3 and 4; P1; D9-B)
    Rule("O4", "status", "section 5 condition 3",
         "data_horizon >= the final cutoff: the data had the chance to contain everything known by the cutoff.",
         "data_horizon_before_final_cutoff", PROVISIONAL,
         ("nflpred/predictions/status.py::decide_status", "nflpred/predictions/types.py::OfficialPrediction", "nflpred/serving/horizon.py::derive"),
         (G + "test_every_status_rule_has_a_negative_control_that_blocks_official", G + "test_official_status_is_exactly_the_ordered_timeline",
          H + "test_a_partial_refresh_cannot_vouch_for_the_sources_it_did_not_check")),
    Rule("O5", "status", "decision D9-B (closes a gap in the first S2 design)",
         "The data horizon is the EARLIEST per-source verification time (a version 2 horizon file): every raw source was downloaded, re-downloaded identical, or "
         "ETag-confirmed unchanged (the very copy in the snapshot, no later than the snapshot) at or after it. A legacy horizon (the latest fetch) never qualifies.",
         "data_horizon_not_all_sources_verified", PROVISIONAL,
         ("nflpred/serving/horizon.py::derive", "nflpred/serving/horizon.py::verify", "nflpred/serving/snapshot.py::SnapshotInfo",
          "nflpred/predictions/status.py::decide_status", "nflpred/serving/ledger.py::Ledger", "nflpred/serving/audit.py::audit_role"),
         (G + "test_every_status_rule_has_a_negative_control_that_blocks_official", I + "test_a_legacy_latest_fetch_horizon_is_never_enough_for_official",
          L + "test_an_official_entry_needs_a_horizon_verified_for_every_source", H + "test_a_full_sweep_of_strong_unchanged_confirmations_advances_the_horizon_without_touching_the_fetch_record")),
    Rule("O6", "status", "section 5 condition 4; P1",
         "snapshot_created_at <= issued_at (read from the stored manifest), and data_horizon <= snapshot_created_at, as_of <= issued_at, as_of <= data_horizon.",
         None, IMPOSSIBLE,
         ("nflpred/predictions/status.py::decide_status", "nflpred/predictions/types.py::OfficialPrediction", "nflpred/serving/snapshot.py::read_snapshot_info",
          "nflpred/serving/horizon.py::derive", "nflpred/serving/window.py::create_window_snapshot"),
         (G + "test_every_status_rule_has_a_negative_control_that_blocks_official", G + "test_a_snapshot_completed_before_the_final_cutoff_is_never_official",
          G + "test_issuing_before_the_snapshot_exists_is_impossible", "tests/test_phase3_window.py::test_a_plain_snapshot_of_unchanged_tables_is_the_old_snapshot",
          "tests/test_phase3_window.py::test_each_window_gets_its_own_snapshot_over_the_same_unchanged_table_blobs")),
    # ------------------------------------------------------------------ the inputs (section 5 conditions 5-8; P2-P6)
    Rule("O7", "status", "section 5 condition 5; P2, P3, P4",
         "Every record that reached a feature has an ALLOWED basis (rule_event_lag, rule_event_lag_estimated, source_timestamp, observed_live, schedule_witnessed), "
         "a known_at that exists and is strictly before as_of, and max_input_known_at is computed from those records. `initial_load_backfill`, `none` and anything "
         "unrecognised are never evidence of availability; a record without a defensible time is excluded or refuses the prediction, never imputed. "
         "This covers each team's Elo source, the roof history behind indoor_prior and (shadow only) every result the rating was fitted on.",
         "provenance_not_established", PROVISIONAL,
         ("nflpred/features/provenance.py::provenance_table", "nflpred/features/provenance.py::basis_of_result", "nflpred/features/provenance.py::known_at_from_fetch",
          "nflpred/features/pit.py::available_prefix", "nflpred/serving/shadow_f1.py::rating_provenance", "nflpred/predictions/engine.py::records_defensible",
          "nflpred/predictions/engine.py::build_prediction", "nflpred/predictions/types.py::assert_prediction_asof", "nflpred/serving/audit.py::audit_role"),
         (G + "test_records_without_a_defensible_availability_basis_cannot_be_official", G + "test_a_record_without_a_known_at_cannot_reach_a_prediction",
          G + "test_the_ledger_refuses_an_official_entry_built_on_an_indefensible_input", G + "test_the_audit_flags_an_official_entry_built_on_an_indefensible_input",
          P + "test_a_source_record_with_a_non_evidence_basis_makes_the_game_non_official",
          P + "test_an_indoor_prior_record_with_a_non_evidence_basis_also_makes_the_game_non_official",
          P + "test_a_played_game_without_any_availability_time_is_refused_not_imputed", P + "test_an_initial_load_timestamp_is_never_evidence_of_availability",
          S + "test_a_rating_input_with_an_unusable_basis_blocks_official_eligibility", H + "test_confirmations_never_produce_a_known_at")),
    Rule("O8", "status", "section 5 condition 6; P5",
         "The schedule facts used (teams, kickoff, stadium, neutral site, game type, division flag, rest) are witnessed: the most recent OTHER Phase 1 snapshot "
         "completed strictly before as_of holds identical values. No witness, a missing game or any difference leaves the entry provisional.",
         "schedule_not_witnessed", PROVISIONAL,
         ("nflpred/features/provenance.py::schedule_witness", "nflpred/serving/snapshot.py::find_witness", "nflpred/predictions/types.py::OfficialPrediction",
          "nflpred/serving/audit.py::audit_role"),
         (G + "test_every_status_rule_has_a_negative_control_that_blocks_official", I + "test_no_witness_means_no_official_even_with_everything_else_in_place",
          "tests/test_phase3_pit.py::test_a_schedule_change_after_the_witness_is_detected_per_field")),
    Rule("O9", "status", "section 5 condition 7",
         "games_ahead = 0 for both teams: no multi-week projection is ever official.",
         "projection_games_ahead", PROVISIONAL,
         ("nflpred/features/provenance.py::games_ahead", "nflpred/predictions/status.py::decide_status", "nflpred/predictions/types.py::OfficialPrediction"),
         (G + "test_every_status_rule_has_a_negative_control_that_blocks_official", "tests/test_phase3_pit.py::test_games_ahead_is_zero_only_for_the_next_slate")),
    Rule("O10", "status", "section 5 condition 8; the input guard",
         "The input guard passes: no feature that was never missing in training is missing, and both teams are known. Otherwise NO prediction is built "
         "(withheld; nothing is recorded).",
         "input_guard_failed", WITHHELD,
         ("nflpred/predictions/guard.py::InputGuard", "nflpred/predictions/engine.py::build_prediction"),
         (G + "test_every_status_rule_has_a_negative_control_that_blocks_official", E + "test_unmodelled_missing_input_is_refused_not_imputed")),
    Rule("O13", "status", "decision D12 (2026-12-11)",
         "A record whose availability time is only ESTIMATED (basis `rule_event_lag_estimated`, kept explicitly identifiable in the extract) may reach a prediction "
         "only if a conservative UPPER BOUND on its availability (latest possible kickoff + a 24 h cap on the game + the 36 h lag) is strictly before as_of. "
         "The estimated point time alone is never enough. If any bound is not before as_of, or cannot be computed, the prediction (provisional or official) is "
         "WITHHELD and nothing is recorded. This covers each team's Elo source, the roof history behind indoor_prior and (shadow only) every rating input.",
         None, WITHHELD,
         ("nflpred/features/provenance.py::estimated_upper_bound", "nflpred/features/provenance.py::provenance_table", "nflpred/serving/extract.py::_availability_block",
          "nflpred/serving/shadow_f1.py::rating_provenance", "nflpred/predictions/engine.py::estimated_bound_problem", "nflpred/predictions/engine.py::build_prediction",
          "nflpred/predictions/guard.py::EstimatedAvailabilityError", "nflpred/serving/audit.py::audit_role"),
         (G + "test_every_status_rule_has_a_negative_control_that_blocks_official", X + "test_a_bound_not_strictly_before_as_of_withholds_the_prediction",
          X + "test_a_record_counted_as_unbounded_withholds_even_if_the_stored_latest_bound_looks_fine",
          X + "test_an_estimated_source_whose_bound_is_not_yet_before_as_of_is_counted_unbounded_and_the_prediction_is_withheld",
          X + "test_the_withholding_applies_to_provisional_predictions_too", X + "test_rating_inputs_that_are_estimated_are_identified_and_bounded")),
    Rule("O14", "status", "round-3 code audit S1/S3 (2026-12-16); added 2026-12-23",
         "The scheduled kickoff is plausible for its venue: 06:00-16:00 US Eastern at a European venue, 12:00-24:00 everywhere else. The source schedule has "
         "carried 12-hour errors and international games stored with a home stadium; a wrong kickoff time would let an entry be written after the real one.",
         "kickoff_time_implausible", PROVISIONAL,
         ("nflpred/predictions/status.py::plausible_kickoff", "nflpred/predictions/status.py::decide_status"),
         (G + "test_every_status_rule_has_a_negative_control_that_blocks_official", E + "test_an_implausible_kickoff_cannot_be_official")),
    # ------------------------------------------------------------------ the model (section 5 condition 9; training window)
    Rule("O15", "status", "PHASE3_PLAN live-model rule (one fit per season on the seasons before it); added 2026-12-23",
         "The game's season is the model's target season. Without this a model left registered from last season could write official entries, which can never "
         "be replaced.",
         "model_not_fitted_for_this_season", PROVISIONAL,
         ("nflpred/predictions/status.py::decide_status", "nflpred/predictions/engine.py::build_prediction"),
         (G + "test_every_status_rule_has_a_negative_control_that_blocks_official", E + "test_a_model_from_another_season_cannot_be_official")),
    Rule("O11", "status", "section 5 condition 9",
         "The model artifact was created at or before issued_at.",
         "model_artifact_created_after_issue", PROVISIONAL,
         ("nflpred/predictions/status.py::decide_status", "nflpred/serving/ledger.py::Ledger"),
         (G + "test_every_status_rule_has_a_negative_control_that_blocks_official", E + "test_artifact_creation_after_issue_downgrades")),
    Rule("O12", "status", "section 5 information rule; no-leak training",
         "The model was trained only on results whose availability time is strictly before as_of; otherwise the combination is impossible.",
         None, IMPOSSIBLE,
         ("nflpred/predictions/status.py::decide_status", "nflpred/models/live_b0.py::fit_artifact"),
         (G + "test_every_status_rule_has_a_negative_control_that_blocks_official", E + "test_a_model_trained_on_results_known_at_or_after_as_of_is_refused")),
    # ------------------------------------------------------------------ write time (section 9.2; D10)
    Rule("W1", "write", "decision D10 / the G2 hold",
         "Official issuance is enabled (config/serving.toml [issuance] official_enabled). While false, an official-eligible game is HELD: reported, never written.",
         None, REFUSED,
         ("nflpred/serving/ledger.py::Ledger", "nflpred/serving/issue.py::issue_role", "nflpred/serving_config.py::load_serving_config"),
         (L + "test_official_entries_need_the_g2_switch_a_witness_and_are_unique", I + "test_official_eligible_games_are_held_while_closed_and_issued_when_open")),
    Rule("W2", "write", "section 9.2: no backdating",
         "issued_at is within 120 seconds of the real system clock, and only the real clock may write to the repository ledger. The command line has no clock or time option.",
         None, REFUSED,
         ("nflpred/serving/ledger.py::Ledger", "nflpred/serving/ledger.py::SystemClock", "nflpred/cli_predict.py::register"),
         (L + "test_a_backdated_or_forward_dated_entry_is_refused", L + "test_only_the_real_clock_may_write_to_the_repository_ledger_directory",
          L + "test_the_command_line_has_no_way_to_set_the_time")),
    Rule("W3", "write", "section 9.2: missed windows stay missing",
         "The real clock is before kickoff when the entry is written; nothing is recorded for a started game and nothing is filled in afterwards.",
         None, REFUSED,
         ("nflpred/serving/ledger.py::Ledger", "nflpred/serving/issue.py::issue_role", "nflpred/serving/audit.py::audit_role"),
         (G + "test_a_missed_window_stays_missing", L + "test_nothing_is_written_for_a_game_that_has_started")),
    Rule("W7", "write", "decision D12",
         "An official entry's input extract is version 2: it carries the availability block that identifies every estimated-time record and its upper bound. A version 1 "
         "extract (written before D12) is read for the provisional entries already in the ledgers and can never be written as official.",
         None, REFUSED,
         ("nflpred/serving/ledger.py::Ledger", "nflpred/predictions/engine.py::legacy_extract", "nflpred/serving/audit.py::audit_role"),
         (X + "test_a_version_1_extract_is_still_read_for_legacy_provisional_entries_but_never_written_as_official",
          X + "test_the_ledger_refuses_a_stored_extract_whose_bound_was_moved_after_the_prediction_was_made")),
    Rule("W8", "write", "decisions D13 (2026-12-11) and D15 (2026-12-14): the persistent record of MISSED windows, and only missed ones",
         "When an EXPECTED production window (rollout active before its cutoff, slate armed before it) ends at kickoff with no official entry, the role's ledger records a "
         "`window_closed` entry: written only by the real clock, only at or after kickoff, only while official issuance is enabled, never for a game that has an official "
         "entry for that kickoff, idempotent, hash-chained like every entry, and not a prediction (no probabilities, no status, no extract). A HELD window (issuance held, "
         "no rollout marker, opened before the rollout, or never armed) is refused: it is never recorded as missed. Once a closure exists the ledger refuses every later "
         "prediction for that game and kickoff, official or provisional, whatever the clock then says, so a missed window can never be filled in, backdated or turned "
         "into an official entry.",
         None, REFUSED,
         ("nflpred/serving/ledger.py::Ledger", "nflpred/serving/windows.py::close_due", "nflpred/cli_predict.py::cmd_close_windows", "nflpred/serving/rollout.py::classify"),
         (W + "test_a_window_cannot_be_closed_while_it_is_still_open", W + "test_closing_is_idempotent_and_leaves_the_file_untouched",
          W + "test_a_game_with_an_official_entry_has_no_missed_window_to_record",
          W + "test_after_the_closure_nothing_more_can_be_recorded_for_that_game_and_kickoff_even_if_the_clock_is_wound_back",
          W + "test_the_close_command_has_no_way_to_set_a_time", W + "test_only_the_real_clock_may_write_a_closure_to_the_repository_ledger_directory",
          W + "test_closures_never_count_as_predictions_or_official_games",
          R + "test_close_window_is_refused_while_official_issuance_is_held_and_nothing_is_written",
          R + "test_a_window_with_no_rollout_marker_is_held_even_when_the_flag_is_on",
          R + "test_close_due_reports_held_windows_identically_in_a_dry_run_and_a_real_run",
          R + "test_a_game_that_kicked_off_before_the_rollout_stays_held_after_issuance_is_enabled",
          R + "test_an_unarmed_window_is_held_and_creates_no_record_no_warning_and_no_error")),
    Rule("W9", "write", "decision D15: official entries exist only in expected, armed windows",
         "An official entry is written only if the role's ledger holds a valid rollout marker whose activation time is before the game's final cutoff and the (game, kickoff) "
         "was armed strictly before that cutoff and not disarmed. With issuance held, no marker, a window that opened before the rollout, or an unarmed game, the official "
         "entry is refused (and `issue` reports the game as held, with the reason, instead of writing it).",
         None, REFUSED,
         ("nflpred/serving/ledger.py::Ledger", "nflpred/serving/issue.py::official_hold_reason", "nflpred/serving/rollout.py::classify"),
         (R + "test_official_entries_need_the_marker_and_an_armed_game", R + "test_official_issuance_is_held_back_for_every_non_expected_window",
          R + "test_a_game_flexed_to_a_new_kickoff_is_not_expected_until_it_is_armed_again",
          W + "test_a_rescheduled_game_gets_a_fresh_window_for_its_new_kickoff_only_and_it_must_be_armed_again")),
    Rule("W10", "write", "decision D15: the hash-chained rollout marker",
         "`rollout_started` records the moment official issuance actually became active: real clock only (no time argument), refused while official_enabled is false and "
         "with no registered model, names the commit and the sha256 of the committed config/serving.toml it started under, written once (a second start returns the "
         "first and moves nothing). Every window whose final cutoff is at or before it is a historical held window for ever.",
         None, REFUSED,
         ("nflpred/serving/ledger.py::Ledger", "nflpred/cli_predict.py::cmd_start_rollout", "nflpred/serving/rollout.py::marker"),
         (R + "test_start_rollout_is_refused_while_issuance_is_held_and_without_a_registered_model",
          R + "test_the_marker_is_stamped_by_the_real_clock_names_its_config_and_is_written_once",
          R + "test_neither_start_rollout_nor_arm_slate_can_be_given_a_time",
          R + "test_a_game_that_kicked_off_before_the_rollout_stays_held_after_issuance_is_enabled")),
    Rule("W11", "write", "decision D15: only explicitly armed slates are expected",
         "`slate_armed` declares (arm) or withdraws (disarm) the expectation for explicit (game, kickoff) pairs. Real clock only; refused before the marker and at or after "
         "the slate's EARLIEST final cutoff, so an expectation can never be created or removed after the window opened (a later pause does not erase it). ARMING is "
         "also refused while official issuance is held; DISARMING is allowed under the hold (owner decision 2026-12-14), strictly before that cutoff, because it can only "
         "make fewer windows expected. Idempotent, whole-slate only, one kickoff per game; a game whose kickoff moves is not expected until it is armed again.",
         None, REFUSED,
         ("nflpred/serving/ledger.py::Ledger", "nflpred/cli_predict.py::cmd_arm_slate", "nflpred/serving/rollout.py::armed_by"),
         (R + "test_arming_and_disarming_only_before_the_first_window_opens", R + "test_disarming_before_the_cutoff_removes_the_expectation",
          R + "test_arming_is_idempotent_whole_slate_only_and_one_kickoff_per_game", R + "test_a_historical_window_cannot_be_armed_retroactively",
          R + "test_a_slate_can_be_disarmed_while_issuance_is_held_but_new_arming_is_still_refused",
          R + "test_a_disarm_under_the_hold_is_refused_at_or_after_the_earliest_cutoff",
          R + "test_a_disarm_under_the_hold_still_needs_a_marker_and_something_armed",
          R + "test_disarming_under_the_hold_must_be_done_in_both_roles_or_the_audit_says_so",
          R + "test_the_arm_slate_command_disarms_under_the_hold_and_refuses_to_arm_there",
          R + "test_a_slate_armed_before_a_pause_stays_expected_after_it_and_disarming_is_the_only_remedy",
          R + "test_arming_is_what_turns_a_held_window_into_an_expected_one")),
    Rule("A1", "audit-only", "decisions D13 and D15: tamper evidence for the missed-window record",
         "The audit re-derives every closure from the ledger: recorded at or after kickoff, the cutoff arithmetic, the entry counts, a reason that never says the window was "
         "merely held, no official entry for that kickoff, no prediction after it, no duplicate, entry times never going backwards, that it points at the marker and the "
         "arming entry that made it an expected window, and that it WAS an expected window (a closure of a held window is an error however the chain is repaired). Given a "
         "schedule it finds games that kicked off with neither an official entry nor a closure: an expected one is a warning while issuance is held and an error once it "
         "is enabled. Removing the last closure is caught against the committed file; editing, deleting or reordering any closure breaks the chain.",
         None, REFUSED,
         ("nflpred/serving/audit.py::audit_windows", "nflpred/serving/audit.py::_committed_prefix", "nflpred/serving/ledger.py::read_entries"),
         (W + "test_editing_deleting_or_reordering_a_closure_breaks_the_chain", W + "test_dropping_the_last_closure_is_caught_against_the_committed_version",
          W + "test_a_closure_forged_before_kickoff_is_an_audit_error",
          W + "test_an_official_entry_smuggled_in_after_a_closure_is_an_audit_error_even_with_a_valid_chain",
          W + "test_entries_dated_out_of_order_are_an_audit_error", W + "test_a_closure_whose_counts_or_reason_do_not_match_the_ledger_is_an_audit_error",
          W + "test_an_unrecorded_missed_window_is_a_warning_while_issuance_is_held_and_an_error_once_it_is_enabled",
          W + "test_a_game_with_no_entries_at_all_is_found_through_the_schedule",
          R + "test_a_forged_closure_of_a_historical_held_window_is_an_audit_error_even_with_a_valid_chain",
          R + "test_a_closure_recorded_with_the_held_reason_is_an_audit_error", R + "test_a_closure_must_point_at_its_marker_and_arming_entry")),
    Rule("A2", "audit-only", "decision D15: tamper evidence for the rollout marker and the armed slates",
         "The audit errors on a marker that is not enabled/supervised, has no activation time, is dated in the future, precedes the first registration, goes backwards "
         "against earlier entries, is a second marker, or names a commit whose config/serving.toml does not have the recorded sha256 and official_enabled = true (checked "
         "against git; unverifiable is a warning). It errors on an arming entry written at or after its slate's earliest cutoff, before the marker, with wrong cutoff "
         "arithmetic or not by the command, and on an official entry in a window that was not expected. Arming recorded too late arms nothing. The two role ledgers must "
         "agree on the marker and on what is armed.",
         None, REFUSED,
         ("nflpred/serving/audit.py::audit_windows", "nflpred/serving/audit.py::marker_config_problems", "nflpred/serving/audit.py::audit_cross",
          "nflpred/serving/rollout.py::classify"),
         (R + "test_a_forged_rollout_marker_is_an_audit_error", R + "test_a_second_marker_never_moves_the_activation_time",
          R + "test_a_marker_backdated_before_earlier_entries_or_before_the_first_registration_is_an_audit_error",
          R + "test_a_marker_placed_before_the_registration_is_an_audit_error", R + "test_a_forged_arming_entry_is_an_audit_error",
          R + "test_an_arming_forged_after_the_cutoff_arms_nothing", R + "test_an_arming_before_the_marker_arms_nothing",
          R + "test_an_official_entry_in_a_held_window_is_an_audit_error_even_with_a_valid_chain",
          R + "test_deleting_the_marker_or_an_arming_entry_breaks_the_chain_and_the_committed_prefix",
          R + "test_the_marker_is_checked_against_the_committed_config_it_names", R + "test_the_two_roles_must_agree_on_the_marker_and_on_what_is_armed",
          R + "test_audit_role_reads_a_ledger_with_a_marker_arming_and_closure_without_choking")),
    Rule("A3", "audit-only", "decision D15: held windows are reported as held, never as missed",
         "A game that kicked off with no official entry in a window that was held (issuance held, no marker, opened before the rollout, unarmed) is reported at information "
         "level as an intentional held window and never as a warning, an error or a miss; the classification is re-derived from the ledger entries alone, so flipping "
         "today's official_enabled flag or auditing years later cannot reclassify history.",
         None, REFUSED,
         ("nflpred/serving/audit.py::audit_windows", "nflpred/serving/rollout.py::classify"),
         (R + "test_the_audit_reports_a_held_window_as_information_and_never_as_a_warning_or_an_error",
          R + "test_flipping_the_audits_issuance_flag_never_reclassifies_history",
          R + "test_the_real_clock_is_not_consulted_by_the_audit_to_classify_a_window",
          R + "test_an_unarmed_window_is_held_and_creates_no_record_no_warning_and_no_error")),
    Rule("W4", "write", "section 9.2: at most one official per game per role",
         "At most one official entry per (game, role), immutable; nothing provisional after the official entry.",
         None, REFUSED,
         ("nflpred/serving/ledger.py::Ledger", "nflpred/serving/audit.py::audit_role"),
         (L + "test_official_entries_need_the_g2_switch_a_witness_and_are_unique",)),
    Rule("W5", "write", "section 9.2 / P7: reproducibility",
         "The prediction rebuilds identically from its stored extract, the registered artifact and the horizon basis the entry records, and the model is registered "
         "in that role's ledger with the same parameters and artifact file hash.",
         None, REFUSED,
         ("nflpred/serving/ledger.py::recompute", "nflpred/serving/ledger.py::Ledger", "nflpred/serving/audit.py::audit_role"),
         (L + "test_an_entry_that_does_not_follow_from_its_extract_is_refused", L + "test_registration_rules")),
    Rule("W6", "write", "owner condition 4 (S2): separate roles",
         "B0 (primary) and the frozen F1 shadow have separate ledgers, ids, genesis hashes and registrations; a shadow entry can never be written to the primary ledger.",
         None, REFUSED,
         ("nflpred/serving/ledger.py::Ledger", "nflpred/serving/audit.py::audit_cross"),
         (L + "test_a_shadow_prediction_cannot_enter_the_primary_ledger", L + "test_the_two_ledgers_have_separate_genesis_hashes")),
)

BY_ID = {r.id: r for r in RULES}
STATUS_REASONS = tuple(r.reason for r in RULES if r.reason)


def render() -> str:
    """The table as plain text (for `nflpred predict rules` and the review report)."""
    out = []
    for r in RULES:
        out.append(f"{r.id:<4} [{r.kind}] {r.origin}")
        out.append(f"     {r.text}")
        out.append(f"     if not met: {r.unmet}" + (f"  (reason code: {r.reason})" if r.reason else ""))
        out.append("     enforced in: " + "; ".join(r.enforced_in))
        out.append("     proven by:   " + "; ".join(t.split("/")[-1] for t in r.tests))
        out.append("")
    return "\n".join(out)
