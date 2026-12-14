"""Issuing and auditing on the real snapshot (clock simulated, ledgers in a temporary directory): B0 and the frozen shadow stay independent,
re-runs are idempotent, official-eligible games are held while G2 is closed, and a clean ledger audits clean while tampering does not."""
import dataclasses
import json

import pandas as pd
import pytest

from nflpred.config import load_config
from nflpred.data.settings import load_data_cfg
from nflpred.data.snapshot import SnapshotStore
from nflpred.phase3_config import load_phase3_config
from nflpred.serving import audit as au
from nflpred.serving import horizon as hz
from nflpred.serving import issue as iss
from nflpred.serving import ledger as lg
from nflpred.serving import registry, runner, shadow_f1
from nflpred.serving import snapshot as snap
from nflpred.serving.extract import build_extracts
from nflpred.serving.shadow_f1 import build_f1_extracts
from test_phase3_ledger import FakeClock, activate, policy

SNAP = "snap-55b02cb76ac5a6f5"
B0_ID = "mdl-af84bea4ab0af6973ade"
REAL = load_data_cfg(load_config())
needs_data = pytest.mark.skipif(not (REAL.core_dir / "dim_game.csv.gz").exists(), reason="Phase 1 data not built")
pytestmark = [needs_data, pytest.mark.data]
T_PROV = pd.Timestamp("2026-12-10T16:00:00Z")                 # after the snapshot (2026-12-09T19:31Z), before the Thursday kickoff (2026-12-11T01:15Z)
COMMIT = "a" * 40


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def store(cfg):
    s = SnapshotStore(cfg.paths.store, cfg.paths.manifests)
    if not s.exists(SNAP):
        pytest.skip(f"{SNAP} is not in the local store")
    return s


@pytest.fixture(scope="module")
def run(cfg, store):
    return runner.load_run_inputs(cfg, store, SNAP, REAL.raw_dir)


@pytest.fixture(scope="module")
def p3():
    return load_phase3_config()


@pytest.fixture(scope="module")
def b0(cfg):
    return registry.load_artifact(cfg.paths.experiments / "models", B0_ID)


@pytest.fixture(scope="module")
def f1(cfg, p3, run):
    return shadow_f1.fit_live_f1(cfg, p3, run, target_season=2026, created_at=pd.Timestamp("2026-12-10T12:00:00Z").to_pydatetime(), commit=COMMIT)


THURSDAY = ("2026_14_MIN_NE", pd.Timestamp("2026-12-11T01:15:00Z"))        # final cutoff 2026-12-10T23:45Z
T_ROLLOUT = pd.Timestamp("2026-12-10T20:00:00Z")                           # with issuance enabled, the ledgers begin, the rollout starts and the Thursday slate is armed before the cutoff


def setup_ledgers(tmp_path, b0, f1, *, now=T_PROV, enabled=False, shadow=True, armed=(THURSDAY,)):
    models = tmp_path / "models"
    registry.save_artifact(models, b0)
    registry.save_artifact(models, f1)
    clock = FakeClock(min(pd.Timestamp(now), T_ROLLOUT) if enabled else now)
    led = {"primary": lg.Ledger(tmp_path / "primary.jsonl", policy("primary", enabled), clock)}
    led["primary"].register(b0, lg.file_sha256(registry.artifact_path(models, b0.model_id)))
    if shadow:
        led["shadow"] = lg.Ledger(tmp_path / "shadow.jsonl", policy("shadow", enabled), clock)
        led["shadow"].register(f1, lg.file_sha256(registry.artifact_path(models, f1.model_id)))
    if enabled and armed:
        for role in led:                                                   # decision D15: no official entry without the marker and an armed slate, in each ledger
            clock.t = T_ROLLOUT
            activate(led[role], clock, armed, season=2026, week=14, slate="thursday")
    clock.t = pd.Timestamp(now)
    return led, clock, models


def issue_everything(cfg, p3, run, store, led, b0, f1, *, builders=None, scope="all"):
    arts = {"primary": b0, "shadow": f1}
    builders = builders or {"primary": build_extracts, "shadow": build_f1_extracts}
    if "shadow" not in led:
        return {"primary": iss.issue_role(cfg, p3, run, store, led["primary"], b0, builders["primary"], commit=COMMIT, scope=scope)}
    return iss.issue_all(cfg, p3, run, store, led, arts, builders, commit=COMMIT, scope=scope)


@pytest.fixture(scope="module")
def issued(cfg, p3, run, store, b0, f1, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("both")
    led, clock, models = setup_ledgers(tmp, b0, f1)
    res = issue_everything(cfg, p3, run, store, led, b0, f1)
    return tmp, led, res, models


# ------------------------------------------------------------------ what gets written
def test_every_unplayed_game_gets_a_provisional_entry_in_each_ledger_and_the_g2_hold_blocks_official(issued):
    tmp, led, res, _ = issued
    for role in ("primary", "shadow"):
        r = res[role]
        assert r.error is None and len(r.written) == 79 and not r.withheld and not r.held_official and not r.started
        assert {s for _, s, _ in r.written} == {"provisional"}
        ents = led[role].predictions()
        assert len(ents) == 79 and all(e["prediction"]["status"] == "provisional" and e["prediction"]["role"] == role for e in ents)
        assert {e["prediction"]["model_id"] for e in ents} == {led[role].active_registration()["model_id"]}
        assert all(e["prediction"]["prediction_id"].startswith("prv-") and e["prediction"]["witness_snapshot_id"] is None for e in ents)
    # separate identities: the two ledgers share no model id, no prediction id, no genesis
    pm, sm = {e["prediction"]["model_id"] for e in led["primary"].predictions()}, {e["prediction"]["model_id"] for e in led["shadow"].predictions()}
    assert not pm & sm
    pids = lambda role: {e["prediction"]["prediction_id"] for e in led[role].predictions()}       # noqa: E731
    assert not pids("primary") & pids("shadow")


def test_the_shadow_extracts_carry_the_rating_account_and_b0_extracts_do_not(issued):
    _, led, _, _ = issued
    e0 = led["primary"].predictions()[0]["input_extract"]
    e1 = next(e for e in led["shadow"].predictions() if e["game_id"] == led["primary"].predictions()[0]["game_id"])["input_extract"]
    assert "ratings" not in e0 and "score_margin_edge" not in e0["features"]
    assert "score_margin_edge" in e1["features"] and e1["ratings"]["provenance"]["n_games"] > 500
    assert {f: e1["features"][f] for f in e0["features"]} == e0["features"]                         # the shared B0 inputs are the same numbers


def test_a_clean_ledger_audits_clean(cfg, issued, store, tmp_path):
    tmp, led, _, models = issued
    for role in ("primary", "shadow"):
        findings, entries = au.audit_role(policy(role, False), led[role].path, models, runner.horizon_dir(cfg), store, tmp)
        assert [f for f in findings if f.level == "error"] == [], findings
        assert sum(e["kind"] == "prediction" for e in entries) == 79
    assert au.audit_cross(led["primary"].entries(), led["shadow"].entries()) == []


def test_rerunning_the_same_snapshot_writes_nothing_new(cfg, p3, run, store, b0, f1, issued):
    _, led, _, _ = issued
    before = {r: led[r].path.read_bytes() for r in led}
    res = issue_everything(cfg, p3, run, store, led, b0, f1)
    assert all(not r.written and len(r.already_recorded) == 79 for r in res.values())
    assert {r: led[r].path.read_bytes() for r in led} == before


def test_scope_next_writes_only_games_without_games_ahead(cfg, p3, run, store, b0, f1, tmp_path):
    led, _, _ = setup_ledgers(tmp_path, b0, f1, shadow=False)
    r = issue_everything(cfg, p3, run, store, led, b0, f1, scope="next")["primary"]
    ents = led["primary"].predictions()
    assert 10 <= len(ents) < 79 and all(not e["prediction"]["projection"] for e in ents) and r.skipped_scope == 79 - len(ents)


# ------------------------------------------------------------------ B0 does not depend on the shadow
def test_b0_entries_are_byte_identical_with_or_without_the_shadow(cfg, p3, run, store, b0, f1, issued, tmp_path):
    _, both, _, _ = issued
    led, _, _ = setup_ledgers(tmp_path, b0, f1, shadow=False)
    issue_everything(cfg, p3, run, store, led, b0, f1)
    assert led["primary"].path.read_bytes() == both["primary"].path.read_bytes()


def test_a_shadow_failure_is_contained_and_leaves_b0_exactly_as_it_would_have_been(cfg, p3, run, store, b0, f1, issued, tmp_path):
    _, both, _, _ = issued

    def boom(ctx, features, witness):
        raise RuntimeError("shadow exploded")
    led, _, _ = setup_ledgers(tmp_path, b0, f1)
    res = issue_everything(cfg, p3, run, store, led, b0, f1, builders={"primary": build_extracts, "shadow": boom})
    assert res["shadow"].error and "shadow exploded" in res["shadow"].error and not res["shadow"].written
    assert res["primary"].error is None and len(res["primary"].written) == 79
    assert led["primary"].path.read_bytes() == both["primary"].path.read_bytes()
    assert not led["shadow"].predictions()


def test_the_show_command_reads_only_the_primary_ledger():
    import inspect

    import nflpred.cli_predict as cp
    src = inspect.getsource(cp.cmd_show)
    assert "shadow" not in src.lower() and 'ledger_file("primary")' in src


# ------------------------------------------------------------------ tampering is found by the audit even when the chain is repaired
def _rechain(path, edit):
    lines = [json.loads(x) for x in path.read_text().split("\n")[:-1]]
    prev = lg.genesis_hash("primary")
    out = []
    for i, e in enumerate(lines):
        edit(i, e)
        e["prev_hash"] = prev
        e["entry_hash"] = lg.entry_hash(e)
        prev = e["entry_hash"]
        out.append(e)
    path.write_text("".join(lg.canonical_json(e) + "\n" for e in out))


def test_edits_with_a_repaired_hash_chain_are_still_caught(cfg, issued, store, tmp_path):
    import shutil
    _, led, _, models = issued
    work = tmp_path / "primary.jsonl"
    shutil.copy(led["primary"].path, work)
    pol = policy("primary", False)

    def errors():
        f, _ = au.audit_role(pol, work, models, runner.horizon_dir(cfg), store, tmp_path)
        return [x.message for x in f if x.level == "error"]
    assert errors() == []

    def change_feature(i, e):
        if i == 5:
            e["input_extract"]["features"]["elo_diff"] += 25.0
    _rechain(work, change_feature)
    assert any("rebuild" in m or "does not rebuild" in m or "differs" in m for m in errors())
    shutil.copy(led["primary"].path, work)

    def backdate(i, e):
        if i == 5:
            e["written_at"] = "2026-12-01T00:00:00.000000Z"
    _rechain(work, backdate)
    assert any("write tolerance" in m or "backdated" in m for m in errors())
    shutil.copy(led["primary"].path, work)

    def late_input(i, e):
        if i == 5:
            e["input_extract"]["elo"]["home"]["known_at"] = "2026-12-09T20:00:00.000000Z"            # known after as_of
    _rechain(work, late_input)
    assert any("not strictly before as_of" in m or "max_input_known_at" in m for m in errors())
    shutil.copy(led["primary"].path, work)

    def swap_artifact(i, e):
        if e["kind"] == "registration":
            e["artifact_sha256"] = "0" * 64
    _rechain(work, swap_artifact)
    assert any("SHA-256" in m for m in errors())
    shutil.copy(led["primary"].path, work)

    def claim_a_verified_horizon(i, e):
        if i == 5:
            e["data_horizon_basis"] = hz.BASIS_ALL_VERIFIED                      # the snapshot's committed horizon file is a legacy one
    _rechain(work, claim_a_verified_horizon)
    assert any("horizon basis" in m for m in errors())


# ------------------------------------------------------------------ official eligibility end to end (claimed snapshot, patched witness)
def test_official_eligible_games_are_held_while_closed_and_issued_when_open(cfg, p3, run, store, b0, f1, tmp_path, monkeypatch):
    """The Thursday game's final cutoff is 2026-12-10T23:45Z. With a (simulated) snapshot completed after it and an earlier witness snapshot, the game is
    official-eligible: the closed G2 switch holds it back, the open switch writes it. Every other game stays provisional."""
    created = pd.Timestamp("2026-12-10T23:49:00Z")
    info = dataclasses.replace(run.info, created_at=created.to_pydatetime(), data_horizon=(created - pd.Timedelta(minutes=1)).to_pydatetime(),
                               horizon_basis=hz.BASIS_ALL_VERIFIED)                 # a claimed version 2 snapshot: every source verified after the cutoff
    run2 = dataclasses.replace(run, info=info)
    monkeypatch.setattr(snap, "find_witness", lambda s, cur, as_of: ("snap-test-witness", run.dim_game, "found"))
    now = created + pd.Timedelta(minutes=2)
    held, _, _ = setup_ledgers(tmp_path / "held", b0, f1, now=now, enabled=False, shadow=False)
    r = issue_everything(cfg, p3, run2, store, held, b0, f1)["primary"]
    assert r.held_official == ["2026_14_MIN_NE"] and len(r.written) == 78 and {s for _, s, _ in r.written} == {"provisional"}
    opened, _, _ = setup_ledgers(tmp_path / "open", b0, f1, now=now, enabled=True, shadow=False)
    r2 = issue_everything(cfg, p3, run2, store, opened, b0, f1)["primary"]
    off = [e for e in opened["primary"].predictions() if e["prediction"]["status"] == "official"]
    assert [e["game_id"] for e in off] == ["2026_14_MIN_NE"] and not r2.held_official
    p = off[0]["prediction"]
    assert p["prediction_id"].startswith("off-") and p["witness_snapshot_id"] == "snap-test-witness" and p["projection"] is False
    assert pd.Timestamp(p["as_of"]) == pd.Timestamp("2026-12-10T23:45:00Z") == pd.Timestamp(p["cutoff_utc"]) < pd.Timestamp(p["issued_at"]) < pd.Timestamp(p["kickoff_utc"])
    assert pd.Timestamp(off[0]["input_extract"]["max_input_known_at"]) < pd.Timestamp(p["as_of"])


def test_no_witness_means_no_official_even_with_everything_else_in_place(cfg, p3, run, store, b0, f1, tmp_path, monkeypatch):
    monkeypatch.setattr(snap, "find_witness", lambda s, cur, as_of: (None, None, "no_earlier_phase1_snapshot"))     # as on 2026-12-09, before a second snapshot existed
    created = pd.Timestamp("2026-12-10T23:49:00Z")
    run2 = dataclasses.replace(run, info=dataclasses.replace(run.info, created_at=created.to_pydatetime(),
                                                             data_horizon=(created - pd.Timedelta(minutes=1)).to_pydatetime(),
                                                             horizon_basis=hz.BASIS_ALL_VERIFIED))
    led, _, _ = setup_ledgers(tmp_path, b0, f1, now=created + pd.Timedelta(minutes=2), enabled=True, shadow=False)
    r = issue_everything(cfg, p3, run2, store, led, b0, f1)["primary"]
    assert not r.held_official and all(s == "provisional" for _, s, _ in r.written)
    thursday = next(e for e in led["primary"].predictions() if e["game_id"] == "2026_14_MIN_NE")
    assert thursday["prediction"]["status"] == "provisional" and thursday["input_extract"]["schedule_witnessed"] is False


def test_a_legacy_latest_fetch_horizon_is_never_enough_for_official(cfg, p3, run, store, b0, f1, tmp_path, monkeypatch):
    """Everything else is in place (snapshot completed after the cutoff, a witness, the switch open) but the snapshot's horizon is only its latest
    fetch time: a version 1 horizon cannot show that every source was current, so the game stays provisional and the entry says why."""
    monkeypatch.setattr(snap, "find_witness", lambda s, cur, as_of: ("snap-test-witness", run.dim_game, "found"))
    created = pd.Timestamp("2026-12-10T23:49:00Z")
    run2 = dataclasses.replace(run, info=dataclasses.replace(run.info, created_at=created.to_pydatetime(),
                                                             data_horizon=(created - pd.Timedelta(minutes=1)).to_pydatetime(),
                                                             horizon_basis=hz.BASIS_LATEST_FETCH))
    led, _, _ = setup_ledgers(tmp_path, b0, f1, now=created + pd.Timedelta(minutes=2), enabled=True, shadow=False)
    r = issue_everything(cfg, p3, run2, store, led, b0, f1)["primary"]
    assert not r.held_official and all(s == "provisional" for _, s, _ in r.written)
    thursday = next(e for e in led["primary"].predictions() if e["game_id"] == "2026_14_MIN_NE")
    assert thursday["prediction"]["status"] == "provisional" and thursday["data_horizon_basis"] == hz.BASIS_LATEST_FETCH
    assert thursday["input_extract"]["schedule_witnessed"] is True            # the witness was fine: the horizon basis alone kept it provisional


# ------------------------------------------------------------------ condition 5: no 2026 outcome reaches any model
def test_every_saved_artifact_was_trained_before_its_target_season_and_before_it_was_created(cfg):
    paths = sorted((cfg.paths.experiments / "models").glob("mdl-*.json"))
    assert paths
    for p in paths:
        a = registry.load_artifact(cfg.paths.experiments / "models", p.stem)
        assert a.train["last_season"] == a.train["target_season"] - 1 and max(a.train_seasons) < a.train["target_season"]
        assert pd.Timestamp(a.train["max_known_at"]) < pd.Timestamp(a.train["as_of_fit"]) <= pd.Timestamp(a.created_at)
