"""Decisions D13 and D15: a persistent, tamper-evident record of every EXPECTED production window that ended without an official entry. The record is written
only by the real clock, only after kickoff, never as a prediction, and once it exists nothing more can be recorded for that game and kickoff. Held windows are
never recorded (tests/test_phase3_rollout.py). Here: how an expected window is closed, tampering, and missed-window handling, each with negative controls."""
import inspect
import json
import subprocess

import pandas as pd
import pytest

from nflpred.predictions import engine as E
from nflpred.predictions.types import canonical_json
from nflpred.serving import audit as au
from nflpred.serving import ledger as lg
from nflpred.serving import shadow_status, windows
from test_phase3_artifact import fit, synth
from test_phase3_engine import CUT, K, MIN
from test_phase3_ledger import R0, VERIFIED, FakeClock, activate, extract, make, policy, pred_for

H = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)
GAME = "2026_15_DET_KC"


@pytest.fixture(scope="module")
def art():
    return fit(synth(), target=2026)                          # serves the season of the games in these tests


def close(led, clock, at=K + 3 * MIN, **kw):
    clock.t = pd.Timestamp(at)
    return led.close_window(GAME, K, season=2026, week=15, schedule_snapshot_id="snap-sched", **kw)


OTHER = "2026_15_AAA_BBB"


def two(tmp_path, art, *, other_kickoff=K + H, **kw):
    """A rolled-out ledger in which GAME and OTHER are both armed."""
    return make(tmp_path, art, armed=[(GAME, K), (OTHER, other_kickoff)], **kw)


def audit(led, *, now, enabled=True, schedule=None, pol=None):
    F: list[au.Finding] = []
    au.audit_windows(F, "primary", led.entries(), pol or policy("primary", enabled), pd.Timestamp(now).to_pydatetime(), enabled, schedule)
    return F


def errors(F):
    return [f for f in F if f.level == "error"]


# ------------------------------------------------------------------ writing the record
def test_a_window_cannot_be_closed_while_it_is_still_open(tmp_path, art):
    led, clock = make(tmp_path, art)
    for t in (CUT + 5 * MIN, K - MIN):
        clock.t = t
        with pytest.raises(lg.LedgerError, match="still open"):
            led.close_window(GAME, K, season=2026, week=15, schedule_snapshot_id="s")
    assert [e["kind"] for e in led.entries()] == ["registration", "rollout_started", "slate_armed"]
    entry, new = close(led, clock, at=K)                                  # control: at kickoff the window is over
    assert new and entry["kind"] == "window_closed"


def test_the_closure_records_what_the_ledger_knew_and_is_never_a_prediction(tmp_path, art):
    led, clock = make(tmp_path, art)
    e, new = close(led, clock)
    assert new and e["game_id"] == GAME and e["kickoff_utc"] == E.iso(K.to_pydatetime()) and e["final_cutoff_utc"] == E.iso(CUT.to_pydatetime())
    assert e["recorded_at"] == E.iso(clock.now()) and e["outcome"] == "no_official_entry" and e["official_enabled"] is True
    assert e["reason"] == "no_official_entry_issued" and e["n_entries_for_game"] == 0 and e["last_entry_seq"] is None
    assert e["expected_window"] == {"rollout_seq": 1, "armed_seq": 2}          # the marker and the arming entry that make it an expected window
    assert "prediction" not in e and "input_extract" not in e and "p_home_win" not in e
    assert led.predictions() == [] and led.window_closures() == [e]
    assert lg.read_entries(led.path, "primary")[-1]["kind"] == "window_closed"


def test_closing_is_idempotent_and_leaves_the_file_untouched(tmp_path, art):
    led, clock = make(tmp_path, art)
    first, new1 = close(led, clock)
    before = led.path.read_bytes()
    again, new2 = close(led, clock, at=K + 2 * H)
    assert (new1, new2) == (True, False) and again == first and led.path.read_bytes() == before


def test_a_game_with_an_official_entry_has_no_missed_window_to_record(tmp_path, art):
    led, clock = make(tmp_path, art, enabled=True)
    led.append_prediction(pred_for(art, extract(), clock.now()), extract(), art, horizon_basis=VERIFIED)
    with pytest.raises(lg.LedgerError, match="official"):
        close(led, clock)
    assert led.window_closures() == []


def test_a_game_that_kicked_off_before_the_ledger_began_never_had_a_window_here(tmp_path, art):
    led, clock = make(tmp_path, art, now=CUT + 5 * MIN)
    clock.t = K + 3 * DAY
    with pytest.raises(lg.LedgerError, match="before this ledger began"):
        led.close_window("2026_01_OLD_GAME", CUT - 60 * DAY, season=2026, week=1, schedule_snapshot_id="s")
    entry, _ = led.close_window(GAME, K, season=2026, week=15, schedule_snapshot_id="s")      # control: a game after the ledger began
    assert entry["game_id"] == GAME


def test_the_close_command_has_no_way_to_set_a_time():
    names = set(inspect.signature(lg.Ledger.close_window).parameters)
    assert names == {"self", "game_id", "kickoff_utc", "season", "week", "schedule_snapshot_id"}, "the closure time must come from the real clock only"
    import nflpred.cli_predict as cp
    src = inspect.getsource(cp.cmd_close_windows) + inspect.getsource(windows.close_due)
    assert "add_argument" not in src and "recorded_at" not in src and "datetime.now" not in src
    parser_src = inspect.getsource(cp.register)
    block = parser_src[parser_src.index('"close-windows"'):parser_src.index('"start-rollout"')]
    assert "--snapshot" in block and "--dry-run" in block
    for flag in ("--now", "--time", "--clock", "--at", "--as-of", "--date", "--recorded"):
        assert flag not in block


def test_only_the_real_clock_may_write_a_closure_to_the_repository_ledger_directory(art):
    with pytest.raises(lg.LedgerError, match="real system clock"):
        lg.Ledger(lg.REAL_LEDGER_ROOT / "primary.jsonl", policy(), FakeClock(K + 5 * MIN))


# ------------------------------------------------------------------ nothing can be filled in afterwards
def test_after_the_closure_nothing_more_can_be_recorded_for_that_game_and_kickoff_even_if_the_clock_is_wound_back(tmp_path, art):
    led, clock = make(tmp_path, art, enabled=True)
    close(led, clock)
    clock.t = CUT + 10 * MIN                                              # simulated backdating: the real clock says the window is open again
    for status_ex in (extract(), extract(CUT - 30 * MIN)):
        pred = pred_for(art, status_ex, clock.now(), horizon=CUT + MIN) if status_ex["as_of"] == extract()["as_of"] else \
            pred_for(art, status_ex, clock.now(), horizon=CUT - 30 * MIN)
        with pytest.raises(lg.LedgerError, match="was closed"):
            led.append_prediction(pred, status_ex, art, horizon_basis=VERIFIED)
    assert led.predictions() == []


def test_a_rescheduled_game_gets_a_fresh_window_for_its_new_kickoff_only_and_it_must_be_armed_again(tmp_path, art):
    led, clock = make(tmp_path, art, enabled=True)
    close(led, clock)
    k2 = K + 2 * DAY
    cut2 = k2 - 90 * MIN
    ex = extract(cut2, kickoff=k2)
    clock.t = cut2 + 5 * MIN
    with pytest.raises(lg.LedgerError, match="held window"):               # the old arming covers the OLD kickoff only
        led.append_prediction(pred_for(art, ex, clock.now()), ex, art, horizon_basis=VERIFIED)
    led2, c2 = make(tmp_path, art, enabled=True, name="rearmed.jsonl")
    c2.t = R0 + 10 * MIN
    led2.arm_slate([(GAME, k2)], season=2026, week=15, slate="sunday", schedule_snapshot_id="s")      # re-armed before the new cutoff
    close(led2, c2)
    c2.t = cut2 + 5 * MIN
    e = led2.append_prediction(pred_for(art, ex, c2.now()), ex, art, horizon_basis=VERIFIED)
    assert e["prediction"]["status"] == "official" and led2.closure_for(GAME, K) is not None and led2.closure_for(GAME, k2) is None
    F = audit(led2, now=k2 + H, enabled=True)
    assert not errors(F), F                                               # the old closure and the new official entry are about different kickoffs


# ------------------------------------------------------------------ tampering
def _ledger_with_closure(tmp_path, art, enabled=True):
    led, clock = make(tmp_path, art, enabled=enabled)
    e, _ = close(led, clock)
    return led, clock, e


def test_editing_deleting_or_reordering_a_closure_breaks_the_chain(tmp_path, art):
    led, clock = two(tmp_path, art)
    close(led, clock)
    clock.t = K + 5 * H
    led.close_window(OTHER, K + H, season=2026, week=15, schedule_snapshot_id="s")
    lines = led.path.read_text().split("\n")[:-1]
    pre, c1, c2 = lines[:3], lines[3], lines[4]
    assert len(lg.read_entries(led.path, "primary")) == 5                 # control

    def fails(new_lines, match):
        led.path.write_text("\n".join(new_lines) + "\n")
        with pytest.raises(lg.LedgerError, match=match):
            lg.read_entries(led.path, "primary")
    fails(pre + [c1.replace("no_official_entry", "official_issued", 1), c2], "canonical|hash|JSON")
    fails(pre + [c1.replace(GAME, "2026_15_XXX_YYY", 1), c2], "canonical|hash|JSON")
    fails(pre + [c2], "seq|prev_hash")                                    # the first closure deleted
    fails(pre + [c2, c1], "seq|prev_hash")                                # reordered
    e1 = json.loads(c1)
    e1["kickoff_utc"] = E.iso((K + 5 * DAY).to_pydatetime())              # edited AND re-hashed: the next line no longer follows it
    e1["entry_hash"] = lg.entry_hash(e1)
    fails(pre + [canonical_json(e1), c2], "prev_hash")


def test_dropping_the_last_closure_is_caught_against_the_committed_version(tmp_path, art):
    led, clock, _ = _ledger_with_closure(tmp_path, art)
    run = lambda *a: subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)           # noqa: E731
    run("init", "-q")
    run("config", "user.email", "t@example.com")
    run("config", "user.name", "t")
    run("add", led.path.name)
    run("commit", "-q", "-m", "ledger")
    assert au._committed_prefix(led.path, tmp_path)[0] == "ok"
    lines = led.path.read_text().split("\n")[:-1]
    led.path.write_text("\n".join(lines[:-1]) + "\n")                    # the missed window is quietly un-recorded: the chain alone is still valid
    assert len(lg.read_entries(led.path, "primary")) == len(lines) - 1
    assert au._committed_prefix(led.path, tmp_path)[0] == "diverged"


def _forged_closure(**over):
    body = {"kind": "window_closed", "ledger_version": 1, "game_id": GAME, "season": 2026, "week": 15, "kickoff_utc": E.iso(K.to_pydatetime()),
            "final_cutoff_utc": E.iso(CUT.to_pydatetime()), "recorded_at": E.iso((K + 3 * MIN).to_pydatetime()), "outcome": "no_official_entry",
            "reason": "no_official_entry_issued", "official_enabled": True, "n_entries_for_game": 0, "n_entries_in_window": 0, "last_entry_seq": None,
            "last_entry_issued_at": None, "expected_window": {"rollout_seq": 1, "armed_seq": 2}, "schedule_snapshot_id": "s",
            "closed_by": "nflpred predict close-windows"}
    return {**body, **over}


def test_a_closure_forged_before_kickoff_is_an_audit_error(tmp_path, art):
    led, clock = make(tmp_path, art)
    led._append(_forged_closure(recorded_at=E.iso((K - 20 * MIN).to_pydatetime())))      # a tamperer who re-computes every hash: the chain verifies, the content does not
    F = audit(led, now=K + 5 * MIN)
    assert any("before its kickoff" in f.message for f in errors(F)), F
    led2, c2 = make(tmp_path, art, name="honest.jsonl")                    # control: the same record written honestly passes
    close(led2, c2)
    assert not errors(audit(led2, now=K + 5 * MIN))
    led3, c3 = make(tmp_path, art, name="control.jsonl")
    led3._append(_forged_closure())                                       # control: a forged record with consistent fields is the same as an honest one
    assert not errors(audit(led3, now=K + 5 * MIN))


def test_an_official_entry_smuggled_in_after_a_closure_is_an_audit_error_even_with_a_valid_chain(tmp_path, art):
    # take a legitimate official entry from a COPY of the ledger, then splice it in after the closure with fresh hashes
    donor, dclock = make(tmp_path, art, enabled=True, name="donor.jsonl")
    official = donor.append_prediction(pred_for(art, extract(), dclock.now()), extract(), art, horizon_basis=VERIFIED)
    led, clock, _ = _ledger_with_closure(tmp_path, art, enabled=True)
    body = {k: v for k, v in official.items() if k not in ("seq", "role", "prev_hash", "entry_hash")}
    led._append(body)
    assert len(lg.read_entries(led.path, "primary")) == 5                 # the forged ledger verifies as a chain
    F = audit(led, now=K + H, enabled=True)
    msgs = " | ".join(f.message for f in errors(F))
    assert "AFTER its window was closed" in msgs and "holds an official entry" in msgs, msgs


def test_a_window_recorded_as_closed_twice_is_an_audit_error(tmp_path, art):
    led, clock, e = _ledger_with_closure(tmp_path, art)
    assert not errors(audit(led, now=K + H))                                   # control: one closure is clean
    again = {k: v for k, v in e.items() if k not in ("seq", "role", "prev_hash", "entry_hash")}
    led._append(again)                                                         # a second closure of the same game and kickoff, with a valid chain
    assert any("closed twice" in f.message for f in errors(audit(led, now=K + H)))


def test_entries_dated_out_of_order_are_an_audit_error(tmp_path, art):
    led, clock = two(tmp_path, art, other_kickoff=K + 5 * MIN)
    clock.t = K + 2 * H
    led.close_window(GAME, K, season=2026, week=15, schedule_snapshot_id="s")
    clock.t = K + 1 * H                                                   # the clock goes backwards between two entries
    led.close_window(OTHER, K + 5 * MIN, season=2026, week=15, schedule_snapshot_id="s")
    assert any("backwards" in f.message for f in errors(audit(led, now=K + 3 * H)))


def test_a_closure_whose_counts_or_reason_do_not_match_the_ledger_is_an_audit_error(tmp_path, art):
    led, clock, e = _ledger_with_closure(tmp_path, art)
    bad = {k: v for k, v in e.items() if k not in ("seq", "role", "prev_hash", "entry_hash")}
    bad.update(game_id=OTHER, n_entries_for_game=4, reason="official_issuance_held")           # claims entries that are not there, and says the window was merely held
    led._append(bad)
    msgs = " | ".join(f.message for f in errors(audit(led, now=K + H)))
    assert "do not match the ledger entries" in msgs and "held" in msgs


# ------------------------------------------------------------------ the audit finds expected windows nobody recorded
def _with_provisional(tmp_path, art, enabled=True, **kw):
    led, clock = make(tmp_path, art, enabled=enabled, now=CUT - 4 * H, **kw)
    horizon = CUT - 4 * H - 5 * MIN
    ex = extract(horizon)
    led.append_prediction(pred_for(art, ex, clock.now(), horizon=horizon), ex, art, horizon_basis=VERIFIED)
    return led, clock


def test_an_unrecorded_missed_window_is_a_warning_while_issuance_is_held_and_an_error_once_it_is_enabled(tmp_path, art):
    led, _ = _with_provisional(tmp_path, art)
    assert [f for f in audit(led, now=K - H) if "EXPECTED" in f.message] == []                          # control: not kicked off yet
    held = [f for f in audit(led, now=K + 5 * MIN, enabled=False) if "EXPECTED" in f.message]
    live = [f for f in audit(led, now=K + 5 * MIN, enabled=True) if "EXPECTED" in f.message]
    assert [f.level for f in held] == ["warn"] and [f.level for f in live] == ["error"] and GAME in held[0].message


def test_recording_the_closure_clears_the_finding(tmp_path, art):
    led, clock = _with_provisional(tmp_path, art)
    e, _ = close(led, clock)
    assert e["n_entries_for_game"] == 1 and e["last_entry_seq"] == 3 and e["n_entries_in_window"] == 0
    F = audit(led, now=K + H, enabled=True)
    assert not [f for f in F if "EXPECTED" in f.message] and not errors(F)


def test_a_game_with_no_entries_at_all_is_found_through_the_schedule(tmp_path, art):
    led, _ = _with_provisional(tmp_path, art, armed=[(GAME, K), ("2026_15_NOP_NOP", K + 3 * H)])
    sched = pd.DataFrame({"game_id": [GAME, "2026_15_NOP_NOP"], "season": [2026, 2026], "week": [15, 15],
                          "kickoff_utc": [K, K + 3 * H]})
    now = K + 4 * H
    without = [f for f in audit(led, now=now) if "EXPECTED" in f.message]
    with_s = [f for f in audit(led, now=now, schedule=sched) if "EXPECTED" in f.message]
    assert "2026_15_NOP_NOP" not in without[0].message and "2026_15_NOP_NOP" in with_s[0].message


def test_games_that_kicked_off_before_the_ledger_began_are_not_reported(tmp_path, art):
    led, _ = _with_provisional(tmp_path, art)
    old = pd.DataFrame({"game_id": ["2026_01_OLD_OLD"], "season": [2026], "week": [1], "kickoff_utc": [CUT - 30 * DAY]})
    assert not [f for f in audit(led, now=K + DAY, schedule=old) if "2026_01_OLD_OLD" in f.message]


# ------------------------------------------------------------------ close_due (the command's engine)
def schedule(*games):
    return pd.DataFrame([{"game_id": g, "season": 2026, "week": 15, "kickoff_utc": k} for g, k in games])


def test_close_due_records_exactly_the_expected_games_that_have_started_and_have_no_official_entry(tmp_path, art):
    armed = [(GAME, K), ("2026_15_A_B", K + 2 * H), ("2026_15_C_D", K + 3 * H), ("2026_15_E_F", K + 2 * DAY)]
    led, clock = make(tmp_path, art, enabled=True, now=CUT - 4 * H, armed=armed)
    # an official entry exists for GAME; two other armed games started; one armed game is still in the future; one game started before the ledger began
    ex = extract(CUT)
    clock.t = CUT + 5 * MIN
    led.append_prediction(pred_for(art, ex, clock.now()), ex, art, horizon_basis=VERIFIED)
    sched = schedule((GAME, K), ("2026_15_A_B", K + 2 * H), ("2026_15_C_D", K + 3 * H), ("2026_15_E_F", K + 2 * DAY), ("2026_01_OLD_OLD", CUT - 30 * DAY))
    clock.t = K + 4 * H
    n_before = len(led.entries())
    dry = windows.close_due(led, sched, "snap-x", dry_run=True)
    assert dry.closed == ["2026_15_A_B", "2026_15_C_D"] and len(led.entries()) == n_before              # nothing written by a dry run
    rep = windows.close_due(led, sched, "snap-x")
    assert rep.closed == ["2026_15_A_B", "2026_15_C_D"] and rep.has_official == [GAME] and not rep.refused and not rep.held
    again = windows.close_due(led, sched, "snap-x")
    assert again.closed == [] and again.already_closed == ["2026_15_A_B", "2026_15_C_D"]
    assert [e["game_id"] for e in led.window_closures()] == ["2026_15_A_B", "2026_15_C_D"]
    assert not errors(audit(led, now=K + 4 * H, enabled=True, schedule=sched))


def test_close_due_before_any_model_is_registered_does_nothing(tmp_path):
    led = lg.Ledger(tmp_path / "p.jsonl", policy(), FakeClock(K + H))
    rep = windows.close_due(led, schedule((GAME, K)), "s")
    assert rep.none_due and rep.closed == [] and not led.path.exists()


def test_closures_never_count_as_predictions_or_official_games(tmp_path, art):
    led, clock, _ = _ledger_with_closure(tmp_path, art)
    st = shadow_status.shadow_status(led.entries(), [], required=1770)
    assert st["official_primary"] == 0 and st["provisional_primary"] == 0 and st["windows_closed_without_official_primary"] == 1
    assert st["paired_official_games"] == 0
    from nflpred.predictions.types import OfficialPrediction
    entry = led.window_closures()[0]
    with pytest.raises(Exception):
        OfficialPrediction.from_dict(entry)                               # a closure is not, and cannot be parsed as, a prediction
