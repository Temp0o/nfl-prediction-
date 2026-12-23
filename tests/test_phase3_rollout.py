"""Decision D15 (owner-approved 2026-12-14): held windows are not missed windows.

A window passed under the hold, before official issuance became active, or in a slate nobody armed is a HELD window: intended, never recorded as missed, never an
alert. Only a window that was armed (strictly before its cutoff) after the rollout marker is an EXPECTED production window. Everything here runs on temporary
ledgers with a fake clock; no test touches `experiments/ledger`. Each refusal has a control showing the same call succeeding when the condition is met."""
import inspect
import json
import subprocess

import pandas as pd
import pytest

from nflpred.predictions import engine as E
from nflpred.predictions.types import canonical_json
from nflpred.serving import audit as au
from nflpred.serving import issue, rollout, windows
from nflpred.serving import ledger as lg
from test_phase3_artifact import fit, synth
from test_phase3_engine import CUT, K, MIN
from test_phase3_ledger import R0, VERIFIED, FakeClock, activate, extract, make, policy, pred_for

H = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)
GAME = "2026_15_DET_KC"
OLD = "2026_14_OLD_HLD"
OLD_K = pd.Timestamp("2026-12-12T06:00:00Z")           # a game that kicked off BEFORE the rollout began (final cutoff 04:30Z)
SNAP = "snap-sched"


@pytest.fixture(scope="module")
def art():
    return fit(synth(), target=2026)                          # serves the season of the games in these tests


def iso(t):
    return E.iso(pd.Timestamp(t).to_pydatetime())


def audit(led, *, now, enabled=True, schedule=None):
    F: list[au.Finding] = []
    au.audit_windows(F, "primary", led.entries(), policy("primary", enabled), pd.Timestamp(now).to_pydatetime(), enabled, schedule)
    return F


def errors(F):
    return [f for f in F if f.level == "error"]


def bad(F):
    return [f for f in F if f.level in ("error", "warn")]


def sched(*games):
    return pd.DataFrame([{"game_id": g, "season": 2026, "week": 15, "kickoff_utc": k} for g, k in games])


def close(led, clock, game=GAME, kickoff=K, at=None):
    if at is not None:
        clock.t = pd.Timestamp(at)
    return led.close_window(game, kickoff, season=2026, week=15, schedule_snapshot_id=SNAP)


def body_of(entry):
    return {k: v for k, v in entry.items() if k not in ("seq", "role", "prev_hash", "entry_hash")}


# ================================================================== 1. closing is refused while issuance is held (owner requirement 1)
def test_close_window_is_refused_while_official_issuance_is_held_and_nothing_is_written(tmp_path, art):
    led, clock = make(tmp_path, art, enabled=False)
    clock.t = K + 3 * MIN
    before = led.path.read_bytes()
    with pytest.raises(lg.LedgerError, match="held window"):
        close(led, clock)
    assert led.path.read_bytes() == before and led.window_closures() == []
    ok, c2 = make(tmp_path, art, enabled=True, name="control.jsonl")        # control: issuance enabled, rollout active, slate armed
    assert close(ok, c2, at=K + 3 * MIN)[1] is True


def test_a_window_with_no_rollout_marker_is_held_even_when_the_flag_is_on(tmp_path, art):
    led, clock = make(tmp_path, art, enabled=True, rollout=False)
    clock.t = K + 3 * MIN
    with pytest.raises(lg.LedgerError, match="held window.*no rollout_started"):
        close(led, clock)
    assert led.window_closures() == [] and [e["kind"] for e in led.entries()] == ["registration"]


@pytest.mark.parametrize("dry_run", [True, False])
def test_close_due_reports_held_windows_identically_in_a_dry_run_and_a_real_run(tmp_path, art, dry_run):
    led, clock = make(tmp_path, art, enabled=False)
    clock.t = K + 4 * H
    before = led.path.read_bytes()
    rep = windows.close_due(led, sched((GAME, K)), SNAP, dry_run=dry_run)
    assert rep.closed == [] and [g for g, _ in rep.held] == [GAME] and rep.issuance_held and "held" in rep.held[0][1]
    assert led.path.read_bytes() == before                                   # nothing written either way
    flagged, c2 = make(tmp_path, art, enabled=True, rollout=False, name="norollout.jsonl")
    c2.t = K + 4 * H
    r2 = windows.close_due(flagged, sched((GAME, K)), SNAP, dry_run=dry_run)
    assert r2.closed == [] and [g for g, _ in r2.held] == [GAME] and not r2.issuance_held
    live, c3 = make(tmp_path, art, enabled=True, name="live.jsonl")          # control: an expected window IS closed, and the dry run says so first
    c3.t = K + 4 * H
    r3 = windows.close_due(live, sched((GAME, K)), SNAP, dry_run=dry_run)
    assert r3.closed == [GAME] and r3.held == [] and (len(live.window_closures()) == (0 if dry_run else 1))


# ================================================================== 2. the audit calls held windows held, not missed (owner requirement 2)
def _held_ledger(tmp_path, art, name="held.jsonl"):
    led, clock = make(tmp_path, art, enabled=False, now=CUT - 4 * H, name=name)
    horizon = CUT - 4 * H - 5 * MIN
    ex = extract(horizon)
    led.append_prediction(pred_for(art, ex, clock.now(), horizon=horizon), ex, art, horizon_basis=VERIFIED)
    return led, clock


def test_the_audit_reports_a_held_window_as_information_and_never_as_a_warning_or_an_error(tmp_path, art):
    led, _ = _held_ledger(tmp_path, art)
    F = audit(led, now=K + 5 * MIN, enabled=False)
    held = [f for f in F if "held window" in f.message and f.level == "info"]
    assert held and GAME in held[0].message and "intentional" in held[0].message and "never recorded as missed" in held[0].message
    assert bad(F) == []
    assert not any("EXPECTED" in f.message for f in F)


def test_flipping_the_audits_issuance_flag_never_reclassifies_history(tmp_path, art):
    """The day official_enabled becomes true, every game that already kicked off under the hold stays a held window (no marker covers it)."""
    led, _ = _held_ledger(tmp_path, art)
    off = audit(led, now=K + 5 * MIN, enabled=False)
    on = audit(led, now=K + 5 * MIN, enabled=True)
    assert [(f.level, f.message) for f in off if "held window" in f.message] == [(f.level, f.message) for f in on if "held window" in f.message]
    assert bad(on) == []


def test_the_real_clock_is_not_consulted_by_the_audit_to_classify_a_window(tmp_path, art):
    """Auditing later (even years later) classifies the same way: held and expected come from the entries alone."""
    led, _ = _held_ledger(tmp_path, art)
    assert bad(audit(led, now=K + 5 * MIN)) == [] and bad(audit(led, now=K + 900 * DAY)) == []


# ================================================================== 3. the rollout marker (owner requirement 3)
def test_start_rollout_is_refused_while_issuance_is_held_and_without_a_registered_model(tmp_path, art):
    held, clock = make(tmp_path, art, enabled=False)
    with pytest.raises(lg.LedgerError, match="held"):
        held.start_rollout(code_commit="c" * 40, serving_config_sha256="d" * 64)
    empty = lg.Ledger(tmp_path / "empty.jsonl", policy("primary", True), FakeClock(R0))
    with pytest.raises(lg.LedgerError, match="no model is registered"):
        empty.start_rollout(code_commit="c" * 40, serving_config_sha256="d" * 64)
    on, c2 = make(tmp_path, art, enabled=True, rollout=False, name="on.jsonl")
    for args in (dict(code_commit="", serving_config_sha256="d" * 64), dict(code_commit="c" * 40, serving_config_sha256="")):
        with pytest.raises(lg.LedgerError, match="must name"):
            on.start_rollout(**args)
    assert [e["kind"] for e in on.entries()] == ["registration"]
    e, new = on.start_rollout(code_commit="c" * 40, serving_config_sha256="d" * 64)       # control
    assert new and e["kind"] == "rollout_started"


def test_the_marker_is_stamped_by_the_real_clock_names_its_config_and_is_written_once(tmp_path, art):
    led, clock = make(tmp_path, art, enabled=True, rollout=False)
    clock.t = R0 + 7 * MIN
    e, new = led.start_rollout(code_commit="a" * 40, serving_config_sha256="b" * 64)
    assert new and e["activated_at"] == iso(clock.now()) and e["mode"] == "supervised" and e["official_enabled"] is True
    assert e["code_commit"] == "a" * 40 and e["serving_config_sha256"] == "b" * 64 and e["started_by"] == "nflpred predict start-rollout"
    before = led.path.read_bytes()
    clock.t = R0 + 9 * MIN
    again, new2 = led.start_rollout(code_commit="z" * 40, serving_config_sha256="y" * 64)
    assert not new2 and again == e and led.path.read_bytes() == before                    # a second start neither moves the activation time nor adds a line


def test_neither_start_rollout_nor_arm_slate_can_be_given_a_time():
    for fn in (lg.Ledger.start_rollout, lg.Ledger.arm_slate):
        names = set(inspect.signature(fn).parameters)
        assert not names & {"now", "time", "at", "recorded_at", "activated_at", "clock", "date"}, (fn.__name__, names)
    import nflpred.cli_predict as cp
    parser_src = inspect.getsource(cp.register)
    block = parser_src[parser_src.index('"start-rollout"'):parser_src.index('"window-snapshot"')]
    for flag in ("--now", "--time", "--clock", "--at", "--as-of", "--date", "--recorded", "--activated"):
        assert flag not in block
    src = inspect.getsource(cp.cmd_start_rollout) + inspect.getsource(cp.cmd_arm_slate)
    assert "datetime.now" not in src and "recorded_at=" not in src and "activated_at=" not in src and "clock" not in src


def test_official_entries_need_the_marker_and_an_armed_game(tmp_path, art):
    ex = extract()
    cases = {"no marker": dict(rollout=False), "marker but the slate was never armed": dict(armed=())}
    for label, kw in cases.items():
        led, clock = make(tmp_path, art, enabled=True, name=f"{abs(hash(label))}.jsonl", **kw)
        if "armed" in kw:                                                                  # the marker was written, nothing was armed
            assert [e["kind"] for e in led.entries()] == ["registration", "rollout_started"]
        with pytest.raises(lg.LedgerError, match="held window"):
            led.append_prediction(pred_for(art, ex, clock.now()), ex, art, horizon_basis=VERIFIED)
        assert led.predictions() == []
    ok, c2 = make(tmp_path, art, enabled=True, name="ok.jsonl")                              # control: marker and arming
    assert ok.append_prediction(pred_for(art, ex, c2.now()), ex, art, horizon_basis=VERIFIED)["prediction"]["status"] == "official"


# ================================================================== 4. historical held windows never become missed (owner requirement 4)
def _rolled_out_after_a_held_window(tmp_path, art):
    """The ledger starts under the hold. OLD kicks off while issuance is held. Later the owner enables issuance, the rollout starts and GAME is armed."""
    off, clock = make(tmp_path, art, enabled=False, now=R0)
    clock.t = OLD_K + H                                                                   # OLD has kicked off, under the hold: a held window
    led = lg.Ledger(off.path, policy("primary", True), clock)                            # the owner flips the flag in a commit and restarts the ledger object
    clock.t = OLD_K + 2 * H
    activate(led, clock)                                                                   # marker, then the arming of GAME's slate (days before its window)
    return led, clock


def test_a_game_that_kicked_off_before_the_rollout_stays_held_after_issuance_is_enabled(tmp_path, art):
    led, clock = _rolled_out_after_a_held_window(tmp_path, art)
    clock.t = K + 3 * MIN
    s = sched((OLD, OLD_K), (GAME, K))
    with pytest.raises(lg.LedgerError, match="held window.*opened at or before"):
        close(led, clock, OLD, OLD_K)                                                      # the ledger refuses to close it
    dry = windows.close_due(led, s, SNAP, dry_run=True)
    assert dry.closed == [GAME] and [g for g, _ in dry.held] == [OLD]
    real = windows.close_due(led, s, SNAP)
    assert real.closed == [GAME] and [g for g, _ in real.held] == [OLD] and not real.refused
    assert led.closure_for(OLD, OLD_K) is None and led.closure_for(GAME, K) is not None
    F = audit(led, now=K + H, enabled=True, schedule=s)
    assert errors(F) == [] and bad(F) == []                                                # the flag is now on and the old game is still only information
    assert any("held window" in f.message and OLD in f.message and f.level == "info" for f in F)


def test_a_historical_window_cannot_be_armed_retroactively(tmp_path, art):
    led, clock = _rolled_out_after_a_held_window(tmp_path, art)
    clock.t = OLD_K + 3 * H                                                                # OLD's window opened at 04:30Z and closed at 06:00Z
    with pytest.raises(lg.LedgerError, match="already opened"):
        led.arm_slate([(OLD, OLD_K)], season=2026, week=14, slate="saturday", schedule_snapshot_id=SNAP)
    assert rollout.armed_by(led.entries(), OLD, iso(OLD_K), OLD_K - 90 * MIN) is None
    clock.t = OLD_K - 3 * H + 5 * MIN                                                      # the same call before the cutoff WOULD arm it, but that moment has passed and the clock only moves forward
    assert [e["kind"] for e in led.entries()].count("slate_armed") == 1


def test_a_forged_closure_of_a_historical_held_window_is_an_audit_error_even_with_a_valid_chain(tmp_path, art):
    led, clock = _rolled_out_after_a_held_window(tmp_path, art)
    clock.t = K + 3 * MIN
    close(led, clock)                                                                      # control: the expected window is closed honestly
    assert not errors(audit(led, now=K + H))
    forged = {"kind": "window_closed", "ledger_version": 1, "game_id": OLD, "season": 2026, "week": 14, "kickoff_utc": iso(OLD_K),
              "final_cutoff_utc": iso(OLD_K - 90 * MIN), "recorded_at": iso(K + 5 * MIN), "outcome": "no_official_entry", "reason": "no_official_entry_issued",
              "official_enabled": True, "n_entries_for_game": 0, "n_entries_in_window": 0, "last_entry_seq": None, "last_entry_issued_at": None,
              "expected_window": {"rollout_seq": 1, "armed_seq": 2}, "schedule_snapshot_id": SNAP, "closed_by": "nflpred predict close-windows"}
    led._append(forged)                                                                    # a tamperer re-hashing the chain, to turn history into a miss
    msgs = " | ".join(f.message for f in errors(audit(led, now=K + H)))
    assert "MISSED window but it was a held window" in msgs and OLD in msgs


def test_a_closure_recorded_with_the_held_reason_is_an_audit_error(tmp_path, art):
    """Closures written by the code of G2c could carry reason official_issuance_held: that value is now invalid for any record."""
    led, clock = make(tmp_path, art)
    e, _ = close(led, clock, at=K + 3 * MIN)
    led2, c2 = make(tmp_path, art, name="two.jsonl")
    led2._append({**body_of(e), "reason": "official_issuance_held", "official_enabled": False})
    assert any("held window is never recorded as missed" in f.message for f in errors(audit(led2, now=K + H)))
    assert not errors(audit(led, now=K + H))                                               # control


# ================================================================== 5. only armed slates are expected (owner requirement 5)
def test_an_unarmed_window_is_held_and_creates_no_record_no_warning_and_no_error(tmp_path, art):
    unarmed = "2026_15_UNA_RMD"
    led, clock = make(tmp_path, art, enabled=True, armed=[(GAME, K)])
    clock.t = K + 2 * H
    s = sched((GAME, K), (unarmed, K + H))
    rep = windows.close_due(led, s, SNAP)
    assert rep.closed == [GAME] and [g for g, _ in rep.held] == [unarmed] and "not armed" in rep.held[0][1]
    with pytest.raises(lg.LedgerError, match="held window.*not armed"):
        led.close_window(unarmed, K + H, season=2026, week=15, schedule_snapshot_id=SNAP)
    assert led.closure_for(unarmed, K + H) is None
    F = audit(led, now=K + 3 * H, enabled=True, schedule=s)
    assert bad(F) == [] and any(unarmed in f.message and f.level == "info" and "held window" in f.message for f in F)


def test_arming_is_what_turns_a_held_window_into_an_expected_one(tmp_path, art):
    unarmed_led, c1 = make(tmp_path, art, enabled=True, armed=[], name="unarmed.jsonl")
    armed_led, c2 = make(tmp_path, art, enabled=True, armed=[(GAME, K)], name="armed.jsonl")
    for led, c in ((unarmed_led, c1), (armed_led, c2)):
        c.t = K + 3 * MIN
    assert [g for g, _ in windows.close_due(unarmed_led, sched((GAME, K)), SNAP, dry_run=True).held] == [GAME]
    assert windows.close_due(armed_led, sched((GAME, K)), SNAP, dry_run=True).closed == [GAME]
    # and the audit: the unarmed ledger has nothing to report, the armed ledger has an expected window to record
    assert bad(audit(unarmed_led, now=K + H, schedule=sched((GAME, K)))) == []
    assert [f.level for f in audit(armed_led, now=K + H, schedule=sched((GAME, K))) if "EXPECTED" in f.message] == ["error"]


def test_arming_and_disarming_only_before_the_first_window_opens(tmp_path, art):
    led, clock = make(tmp_path, art, enabled=True, rollout=False)
    clock.t = R0 + MIN
    with pytest.raises(lg.LedgerError, match="no valid rollout_started"):
        led.arm_slate([(GAME, K)], season=2026, week=15, slate="sunday", schedule_snapshot_id=SNAP)        # before the marker
    led.start_rollout(code_commit="c" * 40, serving_config_sha256="d" * 64)
    clock.t = CUT          # exactly the cutoff: the window is open
    with pytest.raises(lg.LedgerError, match="already opened"):
        led.arm_slate([(GAME, K)], season=2026, week=15, slate="sunday", schedule_snapshot_id=SNAP)
    clock.t = CUT - pd.Timedelta(seconds=1)
    e, new = led.arm_slate([(GAME, K)], season=2026, week=15, slate="sunday", schedule_snapshot_id=SNAP)        # control: one second earlier is fine
    assert new and e["games"] == [{"game_id": GAME, "kickoff_utc": iso(K), "final_cutoff_utc": iso(CUT)}] and e["earliest_cutoff_utc"] == iso(CUT)
    clock.t = CUT
    with pytest.raises(lg.LedgerError, match="already opened"):
        led.arm_slate([(GAME, K)], season=2026, week=15, slate="sunday", schedule_snapshot_id=SNAP, action="disarm")      # nor can it be un-armed later
    assert rollout.armed_by(led.entries(), GAME, iso(K), CUT) is not None


def test_disarming_before_the_cutoff_removes_the_expectation(tmp_path, art):
    led, clock = make(tmp_path, art, enabled=True)
    clock.t = CUT - H
    e, new = led.arm_slate([(GAME, K)], season=2026, week=15, slate="sunday", schedule_snapshot_id=SNAP, action="disarm")
    assert new and e["action"] == "disarm"
    clock.t = K + 3 * MIN
    with pytest.raises(lg.LedgerError, match="held window.*not armed"):
        close(led, clock)
    assert bad(audit(led, now=K + H, schedule=sched((GAME, K)))) == []
    with pytest.raises(lg.LedgerError):                                                    # disarming what is not armed is refused
        clock.t = CUT - H
        led.arm_slate([(GAME, K)], season=2026, week=15, slate="sunday", schedule_snapshot_id=SNAP, action="disarm")


def test_a_slate_armed_before_a_pause_stays_expected_after_it_and_disarming_is_the_only_remedy(tmp_path, art):
    """KNOWN, DOCUMENTED LIMIT (D15 report, remaining risks). Arming is a hash-chained ledger entry, so the expectation outlives a pause: if official issuance is switched
    off after a slate was armed and switched back on after that slate kicked off, those windows are still EXPECTED and a closure becomes legal (a real miss: the
    operator had promised the slate and did not deliver). Nothing in the ledger says 'halted'. The remedy that exists is `arm-slate --disarm`, and only before the
    slate's earliest final cutoff. This test pins the behaviour so a future change to it is a deliberate decision."""
    led, clock = make(tmp_path, art, enabled=True)                                         # rolled out and armed long before the cutoff
    paused = lg.Ledger(led.path, policy("primary", False), clock)                          # the operator switches issuance off for the slate...
    clock.t = K + 3 * MIN
    with pytest.raises(lg.LedgerError, match="official issuance is held.*held window"):     # ...and while it is off nothing can be recorded
        close(paused, clock)
    resumed = lg.Ledger(led.path, policy("primary", True), clock)                          # ...then switches it back on after kickoff
    assert rollout.classify(resumed.entries(), GAME, iso(K), CUT) == rollout.EXPECTED
    e, new = close(resumed, clock)
    assert new and e["expected_window"]["armed_seq"] == 2
    # the remedy: disarm before the cutoff (control in test_disarming_before_the_cutoff_removes_the_expectation) leaves the window held
    other, c2 = make(tmp_path, art, enabled=True, name="disarmed.jsonl")
    c2.t = CUT - H
    other.arm_slate([(GAME, K)], season=2026, week=15, slate="sunday", schedule_snapshot_id=SNAP, action="disarm")
    c2.t = K + 3 * MIN
    with pytest.raises(lg.LedgerError, match="held window.*not armed"):
        close(lg.Ledger(other.path, policy("primary", True), c2), c2)


def _paused(led, clock, role="primary"):
    """The same ledger file seen by an operator who has switched official issuance off (config/serving.toml official_enabled = false)."""
    return lg.Ledger(led.path, policy(role, False), clock)


def test_a_slate_can_be_disarmed_while_issuance_is_held_but_new_arming_is_still_refused(tmp_path, art):
    """Owner decision 2026-12-14: pausing issuance must not remove the owner's only remedy. Disarming (which can only make FEWER windows expected) works under
    the hold, strictly before the slate's earliest final cutoff; arming (which creates an expectation) stays refused under the hold."""
    led, clock = make(tmp_path, art, enabled=True)                                          # rolled out, GAME armed long ago
    clock.t = CUT - H
    paused = _paused(led, clock)
    e, new = paused.arm_slate([(GAME, K)], season=2026, week=15, slate="sunday", schedule_snapshot_id=SNAP, action="disarm")
    assert new and e["action"] == "disarm" and e["recorded_at"] == iso(CUT - H) and e["written_by"] == "nflpred predict arm-slate"
    assert [x["kind"] for x in led.entries()] == ["registration", "rollout_started", "slate_armed", "slate_armed"]          # still one intact hash chain
    assert rollout.classify(led.entries(), GAME, iso(K), CUT) == rollout.HELD_NOT_ARMED
    assert bad(audit(led, now=K + H, enabled=False, schedule=sched((GAME, K)))) == []        # the audit has nothing to say against a disarm under a pause
    clock.t = K + 3 * MIN
    with pytest.raises(lg.LedgerError, match="held window.*not armed"):                        # and the window it withdrew can never be closed, paused or not
        close(lg.Ledger(led.path, policy("primary", True), clock), clock)
    assert led.window_closures() == []
    # arming under the same pause is still refused, and writes nothing
    fresh, c2 = make(tmp_path, art, enabled=True, armed=[], name="fresh.jsonl")
    c2.t = CUT - H
    before = fresh.path.read_bytes()
    with pytest.raises(lg.LedgerError, match="official issuance is held.*nothing can be armed"):
        _paused(fresh, c2).arm_slate([(GAME, K)], season=2026, week=15, slate="sunday", schedule_snapshot_id=SNAP)
    assert fresh.path.read_bytes() == before
    ok, _ = fresh.arm_slate([(GAME, K)], season=2026, week=15, slate="sunday", schedule_snapshot_id=SNAP)      # control: the same call with issuance enabled
    assert ok["action"] == "arm"
    # a pause also cannot re-arm what was just disarmed
    with pytest.raises(lg.LedgerError, match="nothing can be armed"):
        _paused(led, clock_at(clock, CUT - 10 * MIN)).arm_slate([(GAME, K)], season=2026, week=15, slate="sunday", schedule_snapshot_id=SNAP)


def clock_at(clock, t):
    clock.t = pd.Timestamp(t)
    return clock


def test_a_disarm_under_the_hold_is_refused_at_or_after_the_earliest_cutoff(tmp_path, art):
    led, clock = make(tmp_path, art, enabled=True)
    paused = _paused(led, clock)
    before = led.path.read_bytes()
    for t in (CUT, CUT + MIN, K - MIN, K + 3 * MIN):                                           # the window is open (or over): the expectation is committed
        clock.t = t
        with pytest.raises(lg.LedgerError, match="already opened"):
            paused.arm_slate([(GAME, K)], season=2026, week=15, slate="sunday", schedule_snapshot_id=SNAP, action="disarm")
    assert led.path.read_bytes() == before
    assert rollout.classify(led.entries(), GAME, iso(K), CUT) == rollout.EXPECTED
    clock.t = CUT - pd.Timedelta(seconds=1)                                                    # control: one second earlier succeeds
    assert paused.arm_slate([(GAME, K)], season=2026, week=15, slate="sunday", schedule_snapshot_id=SNAP, action="disarm")[1] is True


def test_a_disarm_under_the_hold_still_needs_a_marker_and_something_armed(tmp_path, art):
    bare, clock = make(tmp_path, art, enabled=True, rollout=False)                              # no marker: nothing can be disarmed
    clock.t = CUT - H
    with pytest.raises(lg.LedgerError, match="no valid rollout_started"):
        _paused(bare, clock).arm_slate([(GAME, K)], season=2026, week=15, slate="sunday", schedule_snapshot_id=SNAP, action="disarm")
    unarmed, c2 = make(tmp_path, art, enabled=True, armed=[], name="unarmed.jsonl")             # marker but nothing armed: nothing to disarm
    c2.t = CUT - H
    with pytest.raises(lg.LedgerError, match="nothing"):
        _paused(unarmed, c2).arm_slate([(GAME, K)], season=2026, week=15, slate="sunday", schedule_snapshot_id=SNAP, action="disarm")
    assert [e["kind"] for e in bare.entries()] == ["registration"] and [e["kind"] for e in unarmed.entries()] == ["registration", "rollout_started"]


def test_disarming_under_the_hold_must_be_done_in_both_roles_or_the_audit_says_so(tmp_path, art):
    p, cp = make(tmp_path, art, enabled=True, name="p.jsonl")
    s, cs = make(tmp_path, art, enabled=True, name="s.jsonl")
    cp.t = cs.t = CUT - H
    _paused(p, cp).arm_slate([(GAME, K)], season=2026, week=15, slate="sunday", schedule_snapshot_id=SNAP, action="disarm")
    msgs = [f.message for f in au.audit_cross(p.entries(), s.entries())]
    assert any("do not arm the same windows" in m for m in msgs)                                # one role disarmed, the other not: reported, never silent
    _paused(s, cs).arm_slate([(GAME, K)], season=2026, week=15, slate="sunday", schedule_snapshot_id=SNAP, action="disarm")
    assert [f for f in au.audit_cross(p.entries(), s.entries()) if "rollout" in f.message or "arm" in f.message] == []


def _run_arm_slate(monkeypatch, led, clock, *, enabled, disarm=False, dry_run=False, capsys=None):
    """Drive the real `arm-slate` command function against a temporary ledger: only the schedule, the clock and the config are stubbed."""
    import argparse
    import types

    from nflpred import cli_predict as cli
    from nflpred.data import settings as ds
    from nflpred.data import snapshot as sn
    from nflpred.serving import runner
    dim = pd.DataFrame([{"game_id": GAME, "season": 2026, "week": 15, "kickoff_utc": K}])
    run = types.SimpleNamespace(dim_game=dim, info=types.SimpleNamespace(snapshot_id=SNAP))
    monkeypatch.setattr(cli, "_ctx", lambda cfg: (types.SimpleNamespace(official_enabled=enabled), types.SimpleNamespace(final_minutes_before_kickoff=90),
                                                  {"primary": led}, None))
    monkeypatch.setattr(runner, "load_run_inputs", lambda *a, **k: run)
    monkeypatch.setattr(runner, "utc_now", lambda: pd.Timestamp(clock.now()).to_pydatetime())
    monkeypatch.setattr(sn, "SnapshotStore", lambda *a, **k: None)
    monkeypatch.setattr(ds, "load_data_cfg", lambda cfg: types.SimpleNamespace(raw_dir=None))
    cfg = types.SimpleNamespace(paths=types.SimpleNamespace(store=None, manifests=None))
    args = argparse.Namespace(snapshot=SNAP, week=15, slate="sunday", disarm=disarm, dry_run=dry_run)
    rc = cli.cmd_arm_slate(args, cfg)
    return rc, capsys.readouterr().out


def test_the_arm_slate_command_disarms_under_the_hold_and_refuses_to_arm_there(tmp_path, art, monkeypatch, capsys):
    unarmed, c1 = make(tmp_path, art, enabled=True, armed=[], name="u.jsonl")
    c1.t = CUT - H
    paused_unarmed = _paused(unarmed, c1)
    before = unarmed.path.read_bytes()
    for dry in (True, False):                                                                   # arming under the hold: refused, in a dry run and for real
        rc, out = _run_arm_slate(monkeypatch, paused_unarmed, c1, enabled=False, dry_run=dry, capsys=capsys)
        assert rc == 1 and "REFUSED" in out and "official issuance is held" in out and unarmed.path.read_bytes() == before
    rc, out = _run_arm_slate(monkeypatch, unarmed, c1, enabled=True, dry_run=True, capsys=capsys)     # control: enabled dry run would arm and still writes nothing
    assert rc == 0 and "would arm" in out and unarmed.path.read_bytes() == before
    armed, c2 = make(tmp_path, art, enabled=True, name="a.jsonl")
    c2.t = CUT - H
    paused = _paused(armed, c2)
    before = armed.path.read_bytes()
    rc, out = _run_arm_slate(monkeypatch, paused, c2, enabled=False, disarm=True, dry_run=True, capsys=capsys)
    assert rc == 0 and "would disarm" in out and armed.path.read_bytes() == before
    rc, out = _run_arm_slate(monkeypatch, paused, c2, enabled=False, disarm=True, capsys=capsys)
    assert rc == 0 and "disarmed" in out and [e["kind"] for e in armed.entries()][-1] == "slate_armed" and armed.entries()[-1]["action"] == "disarm"
    c2.t = CUT                                                                                   # after the cutoff the command refuses as well
    stuck, c3 = make(tmp_path, art, enabled=True, name="s.jsonl")
    c3.t = CUT
    rc, out = _run_arm_slate(monkeypatch, _paused(stuck, c3), c3, enabled=False, disarm=True, capsys=capsys)
    assert rc == 1 and "REFUSED" in out and "already opened" in out and rollout.classify(stuck.entries(), GAME, iso(K), CUT) == rollout.EXPECTED


def test_arming_is_idempotent_whole_slate_only_and_one_kickoff_per_game(tmp_path, art):
    led, clock = make(tmp_path, art, enabled=True, rollout=False)
    clock.t = R0 + MIN
    led.start_rollout(code_commit="c" * 40, serving_config_sha256="d" * 64)
    clock.t = R0 + 2 * MIN
    a, new1 = led.arm_slate([(GAME, K), ("2026_15_X_Y", K + H)], season=2026, week=15, slate="sunday", schedule_snapshot_id=SNAP)
    before = led.path.read_bytes()
    again, new2 = led.arm_slate([("2026_15_X_Y", K + H), (GAME, K)], season=2026, week=15, slate="sunday", schedule_snapshot_id=SNAP)
    assert new1 and not new2 and again == a and led.path.read_bytes() == before
    with pytest.raises(lg.LedgerError, match="some of these games are already armed"):
        led.arm_slate([(GAME, K), ("2026_15_Z_Z", K + 2 * H)], season=2026, week=15, slate="sunday", schedule_snapshot_id=SNAP)
    with pytest.raises(lg.LedgerError, match="two different kickoffs"):
        led.arm_slate([("2026_15_Q_Q", K), ("2026_15_Q_Q", K + DAY)], season=2026, week=15, slate="sunday", schedule_snapshot_id=SNAP)
    with pytest.raises(lg.LedgerError, match="no games"):
        led.arm_slate([], season=2026, week=15, slate="sunday", schedule_snapshot_id=SNAP)
    held, c2 = make(tmp_path, art, enabled=False, name="held.jsonl")
    with pytest.raises(lg.LedgerError, match="held"):
        held.arm_slate([(GAME, K)], season=2026, week=15, slate="sunday", schedule_snapshot_id=SNAP)


def test_a_game_flexed_to_a_new_kickoff_is_not_expected_until_it_is_armed_again(tmp_path, art):
    led, clock = make(tmp_path, art, enabled=True)
    k2 = K + DAY
    assert rollout.classify(led.entries(), GAME, iso(K), CUT) == rollout.EXPECTED
    assert rollout.classify(led.entries(), GAME, iso(k2), k2 - 90 * MIN) == rollout.HELD_NOT_ARMED


def test_official_issuance_is_held_back_for_every_non_expected_window(tmp_path, art):
    """`issue` and the ledger use the same classification: the hold reason names why, and only an expected window may be written."""
    class P:
        game_id, kickoff_utc = GAME, K
    off, _ = make(tmp_path, art, enabled=False)
    norollout, _ = make(tmp_path, art, enabled=True, rollout=False, name="n.jsonl")
    unarmed, _ = make(tmp_path, art, enabled=True, armed=[], name="u.jsonl")
    live, _ = make(tmp_path, art, enabled=True, name="l.jsonl")
    why = {n: issue.official_hold_reason(led, led.entries(), P) for n, led in (("off", off), ("norollout", norollout), ("unarmed", unarmed), ("live", live))}
    assert "official_enabled = false" in why["off"] and "not been activated" in why["norollout"] and "not armed" in why["unarmed"] and why["live"] is None


# ================================================================== 6. forged markers and arming entries are audit errors
def _honest(tmp_path, art, name="honest.jsonl"):
    led, clock = make(tmp_path, art, enabled=True, now=CUT - 4 * H, name=name)
    return led, clock


def _marker_body(**over):
    return {"kind": "rollout_started", "ledger_version": 1, "mode": "supervised", "activated_at": iso(R0 + MIN), "official_enabled": True,
            "serving_config_sha256": "d" * 64, "code_commit": "c" * 40, "started_by": "nflpred predict start-rollout", **over}


def _arm_body(**over):
    return {"kind": "slate_armed", "ledger_version": 1, "action": "arm", "season": 2026, "week": 15, "slate": "sunday",
            "games": [{"game_id": GAME, "kickoff_utc": iso(K), "final_cutoff_utc": iso(CUT)}], "earliest_cutoff_utc": iso(CUT),
            "recorded_at": iso(R0 + 2 * MIN), "schedule_snapshot_id": SNAP, "written_by": "nflpred predict arm-slate", **over}


@pytest.mark.parametrize("label, over, needle", [
    ("issuance not enabled", dict(official_enabled=False), "not usable"),
    ("unknown mode", dict(mode="unsupervised"), "not usable"),
    ("no code commit", dict(code_commit=""), "does not name its config hash"),
    ("not written by the command", dict(started_by="somebody"), "does not name its config hash"),
    ("dated in the future", dict(activated_at="2027-06-01T00:00:00.000000Z"), "in the future"),
    ("no activation time", dict(activated_at=None), "not usable"),
])
def test_a_forged_rollout_marker_is_an_audit_error(tmp_path, art, label, over, needle):
    led, clock = make(tmp_path, art, enabled=True, rollout=False, name=f"{abs(hash(label))}.jsonl")
    led._append(_marker_body(**{"activated_at": iso(R0 + MIN), **over}))
    msgs = " | ".join(f.message for f in errors(audit(led, now=CUT)))
    assert needle in msgs, (label, msgs)
    ok, _ = make(tmp_path, art, enabled=True, rollout=False, name=f"ok{abs(hash(label))}.jsonl")              # control: the same record, honest
    ok._append(_marker_body())
    assert not errors(audit(ok, now=CUT))


def test_a_second_marker_never_moves_the_activation_time(tmp_path, art):
    led, clock = _honest(tmp_path, art)
    first = rollout.marker(led.entries())
    led._append(_marker_body(activated_at=iso(CUT - 3 * H)))
    assert rollout.marker(led.entries()) == first
    assert any("second rollout marker" in f.message for f in errors(audit(led, now=CUT)))


def test_a_marker_backdated_before_earlier_entries_or_before_the_first_registration_is_an_audit_error(tmp_path, art):
    led, clock = make(tmp_path, art, enabled=True, rollout=False)                            # registered at R0
    led._append(_marker_body(activated_at=iso(R0 - 3 * H)))                                    # backdated to before the ledger even began
    msgs = " | ".join(f.message for f in errors(audit(led, now=CUT)))
    assert "goes backwards" in msgs
    # a marker slipped in AFTER later entries, dated to cover a window that had already passed
    led2, c2 = _honest(tmp_path, art, name="late.jsonl")
    horizon = CUT - 4 * H - 5 * MIN
    ex = extract(horizon)
    led2.append_prediction(pred_for(art, ex, c2.now(), horizon=horizon), ex, art, horizon_basis=VERIFIED)
    led2._append(_marker_body(activated_at=iso(R0 + MIN)))                                   # a second marker AND out of order
    msgs2 = " | ".join(f.message for f in errors(audit(led2, now=CUT)))
    assert "goes backwards" in msgs2 and "second rollout marker" in msgs2


def test_a_marker_placed_before_the_registration_is_an_audit_error(tmp_path, art):
    led = lg.Ledger(tmp_path / "pre.jsonl", policy("primary", True), FakeClock(R0))
    led._append(_marker_body())                                                                # a marker as the very first line
    led.register(art, "a" * 64)
    assert any("precedes the first model registration" in f.message for f in errors(audit(led, now=CUT)))


@pytest.mark.parametrize("label, over, needle", [
    ("armed at or after the earliest cutoff", dict(recorded_at=iso(CUT)), "at or after its earliest final cutoff"),
    ("armed long after the window", dict(recorded_at=iso(K + H)), "at or after its earliest final cutoff"),
    ("armed before the marker", dict(recorded_at=iso(R0)), "before the rollout marker"),
    ("wrong cutoff arithmetic", dict(games=[{"game_id": GAME, "kickoff_utc": iso(K), "final_cutoff_utc": iso(CUT - H)}], earliest_cutoff_utc=iso(CUT - H)), "cutoffs in the slate record"),
    ("not the arm-slate command", dict(written_by="by hand"), "written by the arm-slate command"),
    ("unknown action", dict(action="pre-arm"), "arm/disarm"),
    ("no games", dict(games=[]), "malformed|arm/disarm"),
    ("dated in the future", dict(recorded_at="2027-06-01T00:00:00.000000Z"), "in the future|at or after"),
])
def test_a_forged_arming_entry_is_an_audit_error(tmp_path, art, label, over, needle):
    import re
    led, clock = make(tmp_path, art, enabled=True, rollout=False, name=f"{abs(hash(label))}.jsonl")
    led._append(_marker_body())
    led._append(_arm_body(**over))
    msgs = " | ".join(f.message for f in errors(audit(led, now=CUT + 5 * MIN)))
    assert re.search(needle, msgs), (label, msgs)
    ok, _ = make(tmp_path, art, enabled=True, rollout=False, name=f"ok{abs(hash(label))}.jsonl")                     # control: honest
    ok._append(_marker_body())
    ok._append(_arm_body())
    assert not errors(audit(ok, now=CUT + 5 * MIN))


def test_an_arming_forged_after_the_cutoff_arms_nothing(tmp_path, art):
    """Even if a tamperer appends a late arming with a valid chain, classification ignores it: the window stays held, so a closure for it is also an error."""
    led, clock = make(tmp_path, art, enabled=True, rollout=False)
    led._append(_marker_body())
    led._append(_arm_body(recorded_at=iso(K + H)))
    assert rollout.classify(led.entries(), GAME, iso(K), CUT) == rollout.HELD_NOT_ARMED
    led._append({"kind": "window_closed", "ledger_version": 1, "game_id": GAME, "season": 2026, "week": 15, "kickoff_utc": iso(K), "final_cutoff_utc": iso(CUT),
                 "recorded_at": iso(K + 2 * H), "outcome": "no_official_entry", "reason": "no_official_entry_issued", "official_enabled": True,
                 "n_entries_for_game": 0, "n_entries_in_window": 0, "last_entry_seq": None, "last_entry_issued_at": None,
                 "expected_window": {"rollout_seq": 1, "armed_seq": 2}, "schedule_snapshot_id": SNAP, "closed_by": "nflpred predict close-windows"})
    msgs = " | ".join(f.message for f in errors(audit(led, now=K + 3 * H)))
    assert "MISSED window but it was a held window" in msgs and "at or after its earliest final cutoff" in msgs


def test_an_arming_before_the_marker_arms_nothing(tmp_path, art):
    led, _ = make(tmp_path, art, enabled=True, rollout=False)
    led._append(_arm_body(recorded_at=iso(R0)))                                                # armed with no marker at all
    led._append(_marker_body(activated_at=iso(R0 + MIN)))
    assert rollout.classify(led.entries(), GAME, iso(K), CUT) == rollout.HELD_NOT_ARMED
    assert any("no valid rollout marker" in f.message for f in errors(audit(led, now=CUT)))


def test_an_official_entry_in_a_held_window_is_an_audit_error_even_with_a_valid_chain(tmp_path, art):
    donor, d = make(tmp_path, art, enabled=True, name="donor.jsonl")
    official = donor.append_prediction(pred_for(art, extract(), d.now()), extract(), art, horizon_basis=VERIFIED)
    led, _ = make(tmp_path, art, enabled=True, armed=[], name="victim.jsonl")                   # marker but the slate was never armed
    led._append(body_of(official))
    msgs = " | ".join(f.message for f in errors(audit(led, now=K + H)))
    assert "official entry" in msgs and "held window" in msgs and "not armed" in msgs
    assert not errors(audit(donor, now=K + H))                                                  # control


def test_a_closure_must_point_at_its_marker_and_arming_entry(tmp_path, art):
    led, clock = make(tmp_path, art, enabled=True)
    e, _ = close(led, clock, at=K + 3 * MIN)
    led2, c2 = make(tmp_path, art, enabled=True, name="wrong.jsonl")
    led2._append({**body_of(e), "expected_window": {"rollout_seq": 0, "armed_seq": 2}})
    assert any("point at the rollout marker" in f.message for f in errors(audit(led2, now=K + H)))
    assert not errors(audit(led, now=K + H))                                                    # control


def test_deleting_the_marker_or_an_arming_entry_breaks_the_chain_and_the_committed_prefix(tmp_path, art):
    led, clock = make(tmp_path, art, enabled=True)
    close(led, clock, at=K + 3 * MIN)
    lines = led.path.read_text().split("\n")[:-1]
    assert [json.loads(x)["kind"] for x in lines] == ["registration", "rollout_started", "slate_armed", "window_closed"]
    run = lambda *a: subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)           # noqa: E731
    run("init", "-q")
    run("config", "user.email", "t@example.com")
    run("config", "user.name", "t")
    run("add", led.path.name)
    run("commit", "-q", "-m", "ledger")
    for drop in (1, 2):                                                                          # the marker; the arming
        led.path.write_text("\n".join(l for i, l in enumerate(lines) if i != drop) + "\n")
        with pytest.raises(lg.LedgerError, match="seq|prev_hash"):
            lg.read_entries(led.path, "primary")
        assert au._committed_prefix(led.path, tmp_path)[0] == "diverged"
    led.path.write_text("\n".join(lines[:3]) + "\n")                                             # quietly dropping the LAST line (the closure) keeps a valid chain: git catches it
    assert len(lg.read_entries(led.path, "primary")) == 3 and au._committed_prefix(led.path, tmp_path)[0] == "diverged"


# ------------------------------------------------------------------ the marker against git
def _git_repo(tmp_path, official_enabled=True):
    repo = tmp_path / "repo"
    (repo / "config").mkdir(parents=True)
    cfg = repo / "config" / "serving.toml"
    cfg.write_text(f"[issuance]\nofficial_enabled = {'true' if official_enabled else 'false'}\n")
    run = lambda *a: subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True, text=True)    # noqa: E731
    run("init", "-q")
    run("config", "user.email", "t@example.com")
    run("config", "user.name", "t")
    run("add", ".")
    run("commit", "-q", "-m", "enable")
    return repo, run("rev-parse", "HEAD").stdout.strip(), cfg


def test_the_marker_is_checked_against_the_committed_config_it_names(tmp_path):
    import hashlib
    repo, commit, cfg = _git_repo(tmp_path)
    sha = hashlib.sha256(cfg.read_bytes()).hexdigest()
    now = pd.Timestamp.now(tz="UTC")
    good = _marker_body(code_commit=commit, serving_config_sha256=sha, activated_at=iso(now + 2 * MIN))
    assert au.marker_config_problems(good, repo) == []                                             # control
    msgs = lambda m: " | ".join(f.message for f in au.marker_config_problems(m, repo))             # noqa: E731
    assert "does not match the sha256" in msgs({**good, "serving_config_sha256": "0" * 64})
    assert "does not exist" in msgs({**good, "code_commit": "f" * 40})
    assert "newer than the marker" in msgs({**good, "activated_at": iso(now - 5 * DAY)})
    off, off_commit, off_cfg = _git_repo(tmp_path / "off", official_enabled=False)
    held = _marker_body(code_commit=off_commit, serving_config_sha256=hashlib.sha256(off_cfg.read_bytes()).hexdigest(), activated_at=iso(now + 2 * MIN))
    assert "official_enabled = true" in " | ".join(f.message for f in au.marker_config_problems(held, off))
    notgit = tmp_path / "plain"
    notgit.mkdir()
    assert [f.level for f in au.marker_config_problems(good, notgit)] == ["warn"]                 # unverifiable is a warning, never silence


# ------------------------------------------------------------------ both roles
def test_the_two_roles_must_agree_on_the_marker_and_on_what_is_armed(tmp_path, art):
    p, _ = make(tmp_path, art, enabled=True, name="p.jsonl")
    s, _ = make(tmp_path, art, enabled=True, name="s.jsonl")
    assert [f for f in au.audit_cross(p.entries(), s.entries()) if "rollout" in f.message or "arm" in f.message] == []
    bare, _ = make(tmp_path, art, enabled=True, rollout=False, name="bare.jsonl")
    assert any("one ledger only" in f.message for f in au.audit_cross(p.entries(), bare.entries()))
    other, _ = make(tmp_path, art, enabled=True, armed=[(GAME, K), ("2026_15_Z_Z", K + H)], name="o.jsonl")
    assert any("do not arm the same windows" in f.message for f in au.audit_cross(p.entries(), other.entries()))


# ------------------------------------------------------------------ the full per-role audit copes with the new entry kinds
def test_audit_role_reads_a_ledger_with_a_marker_arming_and_closure_without_choking(tmp_path, art):
    from test_phase3_official_gate import _audit
    led, clock = make(tmp_path, art, enabled=True)
    close(led, clock, at=K + 3 * MIN)
    assert [e["kind"] for e in led.entries()] == ["registration", "rollout_started", "slate_armed", "window_closed"]
    msgs = _audit(led.path, art, tmp_path)
    assert [m for m in msgs if "SHA-256 recorded at registration" not in m] == []                  # the fixture registers a placeholder file hash; nothing else is wrong and nothing raised
    led2, _ = make(tmp_path, art, enabled=True, name="unk.jsonl")
    led2._append({"kind": "mystery", "ledger_version": 1})
    assert any("unknown entry kind" in m for m in _audit(led2.path, art, tmp_path))             # control: an entry kind nobody defined is reported, not skipped


@pytest.mark.parametrize("day", ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"])
def test_a_slate_of_any_weekday_can_be_armed(day):
    import argparse

    from nflpred import cli_predict as cli
    p = argparse.ArgumentParser()
    cli.register(p.add_subparsers())
    assert p.parse_args(["predict", "arm-slate", "--snapshot", "s", "--week", "16", "--slate", day]).slate == day
    assert p.parse_args(["predict", "eligibility", "--snapshot", "s", "--slate", day]).slate == day
