"""Ledger rules (synthetic data): hash chain, registration, real-clock-only writes, official gating, shadow/primary separation, truncation."""
import dataclasses
import json
import subprocess

import pandas as pd
import pytest

from nflpred.data.asof import LeakageError
from nflpred.predictions import engine as E
from nflpred.predictions.types import canonical_json
from nflpred.serving import audit as au
from nflpred.serving import horizon as H
from nflpred.serving import ledger as lg
from test_phase3_artifact import CREATED, fit, synth
from test_phase3_engine import CUT, FEATS, K, MIN, extract as _extract, issue as _issue

VERIFIED = H.BASIS_ALL_VERIFIED
PRIMARY = ("B0",)
SHADOW = ("B0+F1_score_ridge",)


class FakeClock:
    def __init__(self, t):
        self.t = pd.Timestamp(t)

    def now(self):
        return self.t.to_pydatetime()


def policy(role="primary", enabled=True, names=None):
    return lg.LedgerPolicy(role, names or (PRIMARY if role == "primary" else SHADOW), enabled, 120, 90)


def extract(as_of=CUT, **kw):
    ex = _extract(as_of, **kw)
    ex["schedule"] = {"season": 2026, "week": 15}
    return ex


@pytest.fixture(scope="module")
def art():
    return fit(synth(), target=2026)                          # serves the season of the games in these tests


@pytest.fixture(scope="module")
def shadow_art():
    return fit(synth(), target=2026, name="B0+F1_score_ridge")


def pred_for(art, ex, issued, *, created=None, horizon=None, role="primary", witness="snap-witness", verified=True):
    issued = pd.Timestamp(issued)
    created = pd.Timestamp(created) if created is not None else issued - 2 * MIN
    horizon = pd.Timestamp(horizon) if horizon is not None else created - MIN
    iss = dataclasses.replace(_issue(issued=issued, created=created, horizon=horizon, witness=witness), role=role, horizon_verified=verified)
    return E.build_prediction(art, ex, iss).prediction


GAME_ID = "2026_15_DET_KC"
R0 = pd.Timestamp("2026-12-11T00:00:00Z")           # the ledger starts, the rollout begins and the slate is armed days before the window opens


def activate(led, clock, games=((GAME_ID, K),), *, season=2026, week=15, slate="sunday"):
    """Decision D15: official issuance becomes active (marker) and the slate is armed, each at the real time the clock shows, one minute apart.
    The clock must be before the earliest final cutoff of `games`. Leaves the clock one minute later."""
    clock.t = clock.t + MIN
    led.start_rollout(code_commit="c" * 40, serving_config_sha256="d" * 64)
    clock.t = clock.t + MIN
    if games:
        led.arm_slate(list(games), season=season, week=week, slate=slate, schedule_snapshot_id="snap-sched")


def make(tmp_path, art, *, role="primary", enabled=True, now=CUT + 5 * MIN, name="primary.jsonl", rollout=None, armed=((GAME_ID, K),)):
    """A ledger with one registered model. With issuance enabled it is also rolled out and `armed` is armed (decision D15), all long before `now`,
    so a test can write an official entry in the window; pass rollout=False for the bare ledger. The clock ends at `now`."""
    now = pd.Timestamp(now)
    clock = FakeClock(min(now, R0))
    led = lg.Ledger(tmp_path / name, policy(role, enabled), clock)
    led.register(art, "a" * 64)
    if enabled and rollout is not False:
        activate(led, clock, armed)
    clock.t = now
    return led, clock


# ------------------------------------------------------------------ chain
def test_a_registered_model_can_write_an_official_entry_and_the_chain_verifies(tmp_path, art):
    led, clock = make(tmp_path, art)
    pred = pred_for(art, extract(), clock.now())
    e = led.append_prediction(pred, extract(), art, horizon_basis=VERIFIED)
    ents = led.entries()
    assert [x["kind"] for x in ents] == ["registration", "rollout_started", "slate_armed", "prediction"] and e["seq"] == 3 and e["prev_hash"] == ents[2]["entry_hash"]
    assert ents[0]["prev_hash"] == lg.genesis_hash("primary") and e["prediction"]["status"] == "official"
    assert e["outputs"]["total"] is None and "not yet approved" in e["outputs"]["not_released_reason"]
    assert e["written_at"] == E.iso(clock.now())


def test_any_edit_deletion_or_reordering_breaks_the_chain(tmp_path, art):
    led, clock = make(tmp_path, art, enabled=False)
    prov_ex = extract(witnessed=False)
    led.append_prediction(pred_for(art, prov_ex, clock.now(), witness=None), prov_ex, art, horizon_basis=VERIFIED)
    lines = led.path.read_text().split("\n")[:-1]
    # control: untouched file verifies
    assert len(lg.read_entries(led.path, "primary")) == 2
    def fails(new_lines, match):
        led.path.write_text("\n".join(new_lines) + ("\n" if new_lines else ""))
        with pytest.raises(lg.LedgerError, match=match):
            lg.read_entries(led.path, "primary")
    fails([lines[0], lines[1].replace('"p_home_win":', '"p_home_win":0.5,"x":', 1)], "canonical|hash|JSON")          # content edit
    fails([lines[1]], "seq")                                                                                       # first entry removed
    fails([lines[1], lines[0]], "seq")                                                                             # reordered
    fails([lines[0], lines[1][:-5]], "JSON")                                                                       # truncated mid-line
    led.path.write_text("\n".join(lines))                                                                          # missing trailing newline
    with pytest.raises(lg.LedgerError, match="incomplete"):
        lg.read_entries(led.path, "primary")
    led.path.write_text("\n".join(lines) + "\n")
    # an entry whose hash was recomputed after editing still breaks the NEXT entry's prev_hash
    e0 = json.loads(lines[0])
    e0["params_hash"] = "0" * 16
    e0["entry_hash"] = lg.entry_hash(e0)
    fails([canonical_json(e0), lines[1]], "prev_hash")
    # an entry from another role does not belong here
    other = json.loads(lines[0])
    other["role"] = "shadow"
    other["entry_hash"] = lg.entry_hash(other)
    fails([canonical_json(other)], "role")


def test_truncating_the_file_is_caught_against_the_committed_version(tmp_path, art):
    led, clock = make(tmp_path, art)
    led.append_prediction(pred_for(art, extract(), clock.now()), extract(), art, horizon_basis=VERIFIED)
    run = lambda *a: subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)           # noqa: E731
    run("init", "-q")
    run("config", "user.email", "t@example.com")
    run("config", "user.name", "t")
    run("add", led.path.name)
    run("commit", "-q", "-m", "ledger")
    assert au._committed_prefix(led.path, tmp_path)[0] == "ok"
    lines = led.path.read_text().split("\n")[:-1]
    led.path.write_text(lines[0] + "\n")                                      # drop the last entry: the chain alone cannot see this
    assert len(lg.read_entries(led.path, "primary")) == 1
    state, detail = au._committed_prefix(led.path, tmp_path)
    assert state == "diverged" and "committed bytes" in detail
    led.path.write_text("\n".join(lines) + "\n")                              # restoring the committed bytes (plus more) is fine
    assert au._committed_prefix(led.path, tmp_path)[0] == "ok"


# ------------------------------------------------------------------ the clock and the write rules
def test_only_the_real_clock_may_write_to_the_repository_ledger_directory(tmp_path):
    with pytest.raises(lg.LedgerError, match="real system clock"):
        lg.Ledger(lg.REAL_LEDGER_ROOT / "primary.jsonl", policy(), FakeClock(CUT))
    lg.Ledger(lg.REAL_LEDGER_ROOT / "primary.jsonl", policy())                       # the default clock is the real one
    lg.Ledger(tmp_path / "x.jsonl", policy(), FakeClock(CUT))                       # tests may simulate time elsewhere


def test_the_command_line_has_no_way_to_set_the_time():
    import inspect

    import nflpred.cli_predict as cp
    src = inspect.getsource(cp).lower()
    assert "clock" not in src.replace("`", "") or "no clock or time option" in src
    for flag in ("--now", "--time", "--clock", "--issued", "--as-of", "--date"):
        assert flag not in src


def test_a_backdated_or_forward_dated_entry_is_refused(tmp_path, art):
    led, clock = make(tmp_path, art, now=CUT + 30 * MIN)
    ex = extract()
    now = pd.Timestamp(clock.now())
    late = pred_for(art, ex, now - 10 * MIN, created=now - 20 * MIN, horizon=now - 21 * MIN)       # claims it was issued 10 minutes ago
    with pytest.raises(lg.LedgerError, match="within"):
        led.append_prediction(late, ex, art, horizon_basis=VERIFIED)
    ahead = pred_for(art, ex, now + 10 * MIN, created=now + 5 * MIN, horizon=now)                  # claims a future issue time
    with pytest.raises(lg.LedgerError, match="within"):
        led.append_prediction(ahead, ex, art, horizon_basis=VERIFIED)
    ok = pred_for(art, ex, now - pd.Timedelta(seconds=60), created=now - 5 * MIN, horizon=now - 6 * MIN)
    led.append_prediction(ok, ex, art, horizon_basis=VERIFIED)                                                              # within the 120 s tolerance


def test_nothing_is_written_for_a_game_that_has_started(tmp_path, art):
    led, clock = make(tmp_path, art)
    ex = extract()
    pred = pred_for(art, ex, K - MIN, created=K - 2 * MIN, horizon=K - 3 * MIN)
    clock.t = K + MIN                                                                           # the entry is offered after kickoff
    with pytest.raises(lg.LedgerError):
        led.append_prediction(pred, ex, art, horizon_basis=VERIFIED)
    clock.t = K                                                                                  # exactly at kickoff
    with pytest.raises(lg.LedgerError):
        led.append_prediction(pred_for(art, ex, K - MIN, created=K - 2 * MIN, horizon=K - 3 * MIN), ex, art, horizon_basis=VERIFIED)
    with pytest.raises(LeakageError):                                                            # and the prediction itself cannot be built
        pred_for(art, ex, K, created=K - MIN, horizon=K - 2 * MIN)


def test_official_entries_need_the_g2_switch_a_witness_and_are_unique(tmp_path, art):
    led, clock = make(tmp_path, art, enabled=False)
    ex = extract()
    off = pred_for(art, ex, clock.now())
    assert off.status == "official"
    with pytest.raises(lg.LedgerError, match="G2 hold"):
        led.append_prediction(off, ex, art, horizon_basis=VERIFIED)                                                      # switch off: refused by the ledger itself
    on = lg.Ledger(led.path, policy("primary", True), clock)
    with pytest.raises(lg.LedgerError, match="held window"):
        on.append_prediction(off, ex, art, horizon_basis=VERIFIED)                                                       # switch on, but no rollout marker and no arming: still held (D15)
    clock.t = R0 + 10 * MIN
    activate(on, clock)                                                                                                  # the rollout starts and the slate is armed, days earlier
    clock.t = CUT + 5 * MIN
    on.append_prediction(off, ex, art, horizon_basis=VERIFIED)
    clock.t = CUT + 6 * MIN
    with pytest.raises(lg.LedgerError, match="already"):
        on.append_prediction(pred_for(art, ex, clock.now()), ex, art, horizon_basis=VERIFIED)                           # a second official entry for the same game
    prov_ex = extract(witnessed=False)
    p2 = pred_for(art, prov_ex, clock.now(), witness=None)
    assert p2.status == "provisional"
    with pytest.raises(lg.LedgerError, match="already has an official"):
        on.append_prediction(p2, prov_ex, art, horizon_basis=VERIFIED)                                                    # nothing provisional after the official one


def test_provisional_entries_are_allowed_while_issuance_is_held(tmp_path, art):
    led, clock = make(tmp_path, art, enabled=False)
    ex = extract(witnessed=False)
    p = pred_for(art, ex, clock.now(), witness=None)
    assert p.status == "provisional"
    led.append_prediction(p, ex, art, horizon_basis=VERIFIED)
    with pytest.raises(lg.LedgerError, match="already recorded"):
        led.append_prediction(p, ex, art, horizon_basis=VERIFIED)


def test_an_entry_that_does_not_follow_from_its_extract_is_refused(tmp_path, art):
    led, clock = make(tmp_path, art)
    ex = extract()
    pred = pred_for(art, ex, clock.now())
    changed = extract(features={**FEATS, "elo_diff": 99.0})
    with pytest.raises(lg.LedgerError, match="does not follow"):
        led.append_prediction(pred, changed, art, horizon_basis=VERIFIED)
    wrong_game = dict(ex, game_id="2026_15_OTHER")
    with pytest.raises(lg.LedgerError):
        led.append_prediction(pred, wrong_game, art, horizon_basis=VERIFIED)


# ------------------------------------------------------------------ registration and roles
def test_registration_rules(tmp_path, art, shadow_art):
    clock = FakeClock(CUT + 5 * MIN)
    pri = lg.Ledger(tmp_path / "p.jsonl", policy("primary"), clock)
    sha = "b" * 64
    r = pri.register(art, sha)
    assert pri.register(art, sha) == r                                              # idempotent
    with pytest.raises(lg.LedgerError, match="different file hash"):
        pri.register(art, "c" * 64)
    with pytest.raises(lg.LedgerError, match="not configured for the primary role"):
        pri.register(shadow_art, sha)                                               # a shadow model can never be registered as primary
    shd = lg.Ledger(tmp_path / "s.jsonl", policy("shadow"), clock)
    with pytest.raises(lg.LedgerError, match="not configured for the shadow role"):
        shd.register(art, sha)                                                      # and B0 never as a shadow
    shd.register(shadow_art, sha)
    wide = lg.Ledger(tmp_path / "w.jsonl", lg.LedgerPolicy("shadow", (PRIMARY + SHADOW), True, 120, 90), clock)
    with pytest.raises(lg.LedgerError, match="holds two roles|other role"):
        wide.register(art, sha, other_ledger_model_ids={r["model_id"]})
    other = fit(synth(seed=1), target=2026)                                                     # a different B0 fit for the same target season
    with pytest.raises(lg.LedgerError, match="fixed all season"):
        pri.register(other, sha)
    with pytest.raises(lg.LedgerError, match="not registered"):
        lg.Ledger(tmp_path / "q.jsonl", policy("primary"), clock).append_prediction(pred_for(art, extract(), clock.now()), extract(), art, horizon_basis=VERIFIED)


def test_a_shadow_prediction_cannot_enter_the_primary_ledger(tmp_path, art, shadow_art):
    led, clock = make(tmp_path, art)
    ex = extract()
    sp = pred_for(shadow_art, ex, clock.now(), role="shadow")
    with pytest.raises(lg.LedgerError, match="shadow prediction cannot be written to the primary"):
        led.append_prediction(sp, ex, shadow_art, horizon_basis=VERIFIED)
    # and a primary prediction cannot enter the shadow ledger
    sled, sclock = make(tmp_path, shadow_art, role="shadow", name="shadow.jsonl")
    with pytest.raises(lg.LedgerError, match="primary prediction cannot be written to the shadow"):
        sled.append_prediction(pred_for(art, ex, sclock.now()), ex, art, horizon_basis=VERIFIED)


def test_the_two_ledgers_have_separate_genesis_hashes():
    assert lg.genesis_hash("primary") != lg.genesis_hash("shadow")


def test_audit_cross_flags_a_model_in_both_ledgers(tmp_path, art):
    led, clock = make(tmp_path, art, enabled=False)
    prov_ex = extract(witnessed=False)
    led.append_prediction(pred_for(art, prov_ex, clock.now(), witness=None), prov_ex, art, horizon_basis=VERIFIED)
    both = led.entries()
    assert au.audit_cross(both, []) == []
    shadowish = [dict(e, role="shadow") for e in both]
    msgs = [f.message for f in au.audit_cross(both, shadowish)]
    assert any("both ledgers" in m for m in msgs) and any("prediction id appears in both" in m for m in msgs) and any("other ledger's role" in m for m in msgs)


def test_an_official_entry_needs_a_horizon_verified_for_every_source(tmp_path, art):
    """A prediction that claims official status cannot be written on a legacy (latest-fetch) horizon: the ledger rebuilds it with that basis and
    it comes out provisional, so it does not follow. A genuinely provisional one is written and records its basis; an unknown basis is refused."""
    led, clock = make(tmp_path, art)
    ex = extract()
    official = pred_for(art, ex, clock.now())
    assert official.status == "official"
    with pytest.raises(lg.LedgerError, match="does not follow"):
        led.append_prediction(official, ex, art, horizon_basis=H.BASIS_LATEST_FETCH)
    with pytest.raises(lg.LedgerError, match="unknown data-horizon basis"):
        led.append_prediction(official, ex, art, horizon_basis="made_up")
    assert led.predictions() == []
    prov = pred_for(art, ex, clock.now(), verified=False)
    assert prov.status == "provisional"
    e = led.append_prediction(prov, ex, art, horizon_basis=H.BASIS_LATEST_FETCH)
    assert e["data_horizon_basis"] == "latest_fetch" and e["prediction"]["status"] == "provisional"
    assert lg.read_entries(led.path, "primary")[-1]["data_horizon_basis"] == "latest_fetch"
