"""The read-only eligibility check (G2b dry run): it cannot write, its named scenarios give the outcomes they claim on the real schedule, and the
negative scenarios (sweep before the cutoff, partial sweep, snapshot before the cutoff, legacy horizon, no witness, issue before the snapshot or after
kickoff) never come out official."""
import ast
from pathlib import Path

import pandas as pd
import pytest

from nflpred.config import load_config
from nflpred.data.settings import load_data_cfg
from nflpred.data.snapshot import SnapshotStore
from nflpred.phase3_config import load_phase3_config
from nflpred.serving import eligibility as el
from nflpred.serving import registry, runner
from nflpred.serving.extract import build_extracts

ROOT = Path(__file__).resolve().parent.parent
SNAP = "snap-55b02cb76ac5a6f5"
B0_ID = "mdl-af84bea4ab0af6973ade"
REAL = load_data_cfg(load_config())
NOW = pd.Timestamp("2026-12-10T16:00:00Z")          # after snapshot A, before the Thursday kickoff
COMMIT = "a" * 40
needs_data = pytest.mark.skipif(not (REAL.core_dir / "dim_game.csv.gz").exists(), reason="Phase 1 data not built")


def test_the_eligibility_module_can_only_read():
    """It imports no ledger/issue/audit module, calls no write, register or append-to-ledger operation and never opens a file (list.append on its own
    in-memory lists is fine)."""
    p = ROOT / "nflpred" / "serving" / "eligibility.py"
    tree = ast.parse(p.read_text())
    imported = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            imported |= {(n.module or "") + "." + a.name for a in n.names}
        elif isinstance(n, ast.Import):
            imported |= {a.name for a in n.names}
    assert not [i for i in imported if any(w in i for w in ("ledger", ".issue", "audit", "registry", "shutil", "tempfile", "os.", "pathlib", "json"))], imported
    called = {c.func.attr if isinstance(c.func, ast.Attribute) else getattr(c.func, "id", "") for c in ast.walk(tree) if isinstance(c, ast.Call)}
    assert not called & {"open", "write_text", "write_bytes", "register", "append_prediction", "_append", "mkdir", "unlink", "rename", "touch", "dump"}, called
    assert "print" not in called


def test_slates_follow_the_us_eastern_day():
    assert el.slate_of(pd.Timestamp("2026-12-14T01:20:00Z").to_pydatetime()) == "sunday"          # Sunday night, after midnight UTC
    assert el.slate_of(pd.Timestamp("2026-12-11T01:15:00Z").to_pydatetime()) == "thursday"
    assert el.slate_of(pd.Timestamp("2026-12-13T18:00:00Z").to_pydatetime()) == "sunday"
    assert el.slate_of(pd.Timestamp("2026-12-15T01:15:00Z").to_pydatetime()) == "monday"
    assert el.window_state(pd.Timestamp("2026-12-13T16:29:00Z").to_pydatetime(), pd.Timestamp("2026-12-13T18:00:00Z").to_pydatetime(), 90) == "before"
    assert el.window_state(pd.Timestamp("2026-12-13T16:30:00Z").to_pydatetime(), pd.Timestamp("2026-12-13T18:00:00Z").to_pydatetime(), 90) == "open"
    assert el.window_state(pd.Timestamp("2026-12-13T18:00:00Z").to_pydatetime(), pd.Timestamp("2026-12-13T18:00:00Z").to_pydatetime(), 90) == "closed"


def test_scenario_table_has_exactly_the_negative_controls_the_review_asked_for():
    names = {s.name for s in el.SCENARIOS}
    assert {"on_time", "sweep_before_cutoff", "partial_sweep", "snapshot_before_cutoff", "issued_before_snapshot", "issued_after_kickoff",
            "legacy_horizon", "no_witness"} <= names
    assert [s.name for s in el.SCENARIOS if s.expect == el.ELIGIBLE] == ["on_time", "late_in_window"]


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


@needs_data
@pytest.mark.data
def test_each_scenario_gives_the_outcome_it_claims_on_the_real_sunday_slate_and_nothing_is_written(cfg, p3, run, store, b0):
    ledger_dir = cfg.paths.experiments / "ledger"
    before = {f.name: f.read_bytes() for f in ledger_dir.glob("*.jsonl")}
    games = el.upcoming(run, NOW.to_pydatetime(), slate="sunday")
    assert len(games) >= 10 and set(games["week"]) == {14}
    ids = list(games["game_id"])[:6] + ["2026_14_MIN_NE"]            # a spread of Sunday slots plus the Thursday game
    for sc in el.SCENARIOS:
        checks = el.simulate(cfg, p3, run, store, b0, build_extracts, role="primary", scenario=sc, game_ids=ids, commit=COMMIT)
        assert len(checks) == len(ids) and {c.outcome for c in checks} == {sc.expect}, (sc.name, [(c.game_id, c.outcome, c.reasons, c.detail) for c in checks])
        if sc.expect == el.PROVISIONAL:
            assert all(c.reasons for c in checks)
        if sc.name == "sweep_before_cutoff":
            assert all("data_horizon_before_final_cutoff" in c.reasons for c in checks)
        if sc.name == "partial_sweep":
            assert all("data_horizon_before_final_cutoff" in c.reasons for c in checks)
        if sc.name == "snapshot_before_cutoff":
            assert all({"data_horizon_before_final_cutoff", "as_of_is_not_the_final_cutoff"} <= set(c.reasons) for c in checks)
        if sc.name == "legacy_horizon":
            assert all(c.reasons == ("data_horizon_not_all_sources_verified",) for c in checks)
        if sc.name == "no_witness":
            assert all(c.reasons == ("schedule_not_witnessed",) for c in checks)
        if sc.expect == el.ELIGIBLE:
            assert all(c.evidence["records_defensible"] and c.evidence["bases_allowed_flag"] for c in checks)
            assert all(b in ("rule_event_lag", "rule_event_lag_estimated") for c in checks for b, _ in c.evidence["elo"].values())
    after = {f.name: f.read_bytes() for f in ledger_dir.glob("*.jsonl")}
    assert after == before, "a dry run must not touch the ledgers"


@needs_data
@pytest.mark.data
def test_the_real_state_before_the_window_opens_is_not_official_and_says_why(cfg, p3, run, store, b0):
    games = el.upcoming(run, NOW.to_pydatetime(), slate="sunday")
    ids = list(games["game_id"])[:4]
    checks = el.check_games(cfg, p3, run, store, b0, build_extracts, role="primary", timeline_for=el.real_timeline(run, NOW.to_pydatetime()), game_ids=ids,
                            commit=COMMIT)
    assert all(c.window == "before" and c.outcome == el.PROVISIONAL for c in checks)
    assert all({"issued_before_final_cutoff", "data_horizon_before_final_cutoff", "as_of_is_not_the_final_cutoff"} <= set(c.reasons) for c in checks)
    assert all(c.rule_state["O2"] is False and c.rule_state["O4"] is False for c in checks)
    started = el.check_games(cfg, p3, run, store, b0, build_extracts, role="primary", game_ids=["2026_14_MIN_NE"], commit=COMMIT,
                             timeline_for=el.real_timeline(run, pd.Timestamp("2026-12-11T01:15:00Z").to_pydatetime()))
    assert [c.outcome for c in started] == [el.NOT_YET] and started[0].window == "closed"
