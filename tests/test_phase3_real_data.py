"""Phase 3 S1 on the real Phase 1 tables: the snapshot reader, as-of equivalence across 14 years, games_ahead on the live schedule,
and artifact parity with scikit-learn. Everything here is features and fitted values only: no outcome is scored."""
import numpy as np
import pandas as pd
import pytest

from nflpred.config import load_config
from nflpred.data.settings import load_data_cfg
from nflpred.data.snapshot import SnapshotStore
from nflpred.evaluation import phase2_suite
from nflpred.features import pit
from nflpred.features import provenance as prov
from nflpred.features.availability import PHASE1_RULE
from nflpred.features.config import load_phase2_config
from nflpred.models import game_model as G
from nflpred.phase3_config import load_phase3_config
from nflpred.serving import runner
from nflpred.serving import snapshot as snap

SNAP = "snap-55b02cb76ac5a6f5"
REAL = load_data_cfg(load_config())
B0 = ["elo", "context"]
needs_data = pytest.mark.skipif(not (REAL.core_dir / "dim_game.csv.gz").exists(), reason="Phase 1 data not built")
pytestmark = [needs_data, pytest.mark.data]


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def p2():
    return load_phase2_config()


@pytest.fixture(scope="module")
def store(cfg):
    s = SnapshotStore(cfg.paths.store, cfg.paths.manifests)
    if not s.exists(SNAP):
        pytest.skip(f"{SNAP} is not in the local store")
    return s


@pytest.fixture(scope="module")
def run(cfg, store):
    return runner.load_run_inputs(cfg, store, SNAP, REAL.raw_dir)


@pytest.fixture
def hdir(tmp_path):
    return tmp_path / "horizons"


def test_snapshot_info_states_creation_and_data_horizon(run):
    i = run.info
    assert i.snapshot_id == SNAP and i.created_at == pd.Timestamp("2026-12-09T19:31:25Z")
    assert i.data_horizon == pd.Timestamp("2026-12-09T18:45:42Z") and i.data_horizon <= i.created_at
    # every raw file in this snapshot is a first copy: its fetch time is a horizon, never evidence of when any record became available
    assert i.raw_fetch_kinds == {"initial_load": 116} and i.n_raw_files == 116


def test_tables_are_read_from_the_snapshot_blobs(run, store, tmp_path):
    from nflpred.data.schema import read_table
    from nflpred.data.tables.games import DIM_GAME
    blob = tmp_path / "dim_game.csv.gz"
    blob.write_bytes(store.path(SNAP, "core/dim_game.csv.gz").read_bytes())
    assert run.dim_game.equals(read_table(blob, DIM_GAME))
    now = run.dim_game[run.dim_game["season"] == 2026]                  # the snapshot's state, however often the data is refreshed later
    assert (len(run.dim_game), int(now["is_played"].sum()), int(now.loc[now["is_played"], "week"].max())) == (7548, 193, 13)
    assert store.verify(SNAP) == []


def _raw_copy(tmp_path):
    """Sidecars exactly as they were when SNAP was taken, rebuilt from its committed horizon file, so these tests do not depend on what the
    live raw directory looks like after later data refreshes."""
    import json
    doc = json.loads((load_config().paths.experiments / "serving" / "horizons" / f"{SNAP}.json").read_text())
    raw = tmp_path / "raw"
    for key, v in doc["raw"].items():
        p = raw / (key + ".meta.json")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"sha256": v["sha256"], "fetched_at": v["fetched_at"], "fetch_kind": v["fetch_kind"]}))
    return raw


NOW = pd.Timestamp("2026-12-10T12:00:00Z").to_pydatetime()


def test_a_snapshot_whose_raw_file_was_replaced_is_unusable(tmp_path, store, hdir):
    """A sidecar that no longer matches the manifest hash means the fetch time of the snapshot's copy is unknown: refuse, never guess."""
    import json
    raw = _raw_copy(tmp_path)
    first = sorted(raw.rglob("*.meta.json"))[0]
    meta = json.loads(first.read_text())
    meta["sha256"] = "0" * 64
    first.write_text(json.dumps(meta))
    with pytest.raises(snap.SnapshotUnusable, match="replaced"):
        snap.read_snapshot_info(store, SNAP, raw, hdir, now=NOW)
    with pytest.raises(snap.SnapshotUnusable, match="sidecar"):
        snap.read_snapshot_info(store, SNAP, tmp_path / "empty", hdir, now=NOW)
    assert not list(hdir.glob("*.json")), "a failed derivation must not leave a horizon file behind"


def test_the_horizon_file_keeps_an_old_snapshot_usable_after_a_data_refresh(tmp_path, store, hdir):
    """The first read freezes the horizon while the sidecars still match; afterwards the raw sidecars may change (a data refresh) and the
    snapshot still reads back the same horizon from the verified file."""
    import json
    raw = _raw_copy(tmp_path)
    first = snap.read_snapshot_info(store, SNAP, raw, hdir, now=NOW)
    assert (hdir / f"{SNAP}.json").is_file()
    for side in raw.rglob("*.meta.json"):                       # simulate a refresh: every raw file replaced
        m = json.loads(side.read_text())
        m["sha256"], m["fetched_at"], m["fetch_kind"] = "f" * 64, "2026-12-10T10:00:00Z", "refresh"
        side.write_text(json.dumps(m))
    again = snap.read_snapshot_info(store, SNAP, raw, hdir, now=NOW)
    # a horizon derived now is a version 2 one: the EARLIEST per-source time (18:45:23), with the latest fetch (18:45:42) kept for information
    assert again == first and again.data_horizon == pd.Timestamp("2026-12-09T18:45:23Z") and again.horizon_verified
    assert again.latest_fetch == pd.Timestamp("2026-12-09T18:45:42Z")


def test_the_committed_horizon_files_are_legacy_latest_fetch_ones_and_cannot_support_official(run, cfg):
    """Snapshots A and B were frozen before the source-check log existed: their committed horizon files are version 1 (data_horizon = the latest
    fetch). They stay readable and their ledger entries stay verifiable, but they are labelled `latest_fetch` and can only back provisional entries."""
    import json
    assert run.info.horizon_basis == "latest_fetch" and not run.info.horizon_verified
    for sid in (SNAP, "snap-fa85e67ad20b7f7b"):
        doc = json.loads((cfg.paths.experiments / "serving" / "horizons" / f"{sid}.json").read_text())
        assert doc["version"] == 1


def test_a_horizon_file_that_was_edited_is_refused(tmp_path, store, hdir):
    import json
    raw = _raw_copy(tmp_path)
    snap.read_snapshot_info(store, SNAP, raw, hdir, now=NOW)
    p = hdir / f"{SNAP}.json"
    doc = json.loads(p.read_text())
    doc["data_horizon"] = "2026-12-01T00:00:00.000000Z"            # pretend the data was older
    p.write_text(json.dumps(doc))
    with pytest.raises(snap.SnapshotUnusable, match="content hash"):
        snap.read_snapshot_info(store, SNAP, raw, hdir, now=NOW)
    doc = json.loads(p.read_text())                                 # re-hash after editing: the manifest binding still catches it
    some = sorted(doc["raw"])[0]
    doc["raw"][some]["sha256"] = "0" * 64
    from nflpred.serving import horizon
    doc["content_hash"] = horizon._content_hash(doc)
    p.write_text(json.dumps(doc))
    with pytest.raises(snap.SnapshotUnusable, match="manifest"):
        snap.read_snapshot_info(store, SNAP, raw, hdir, now=NOW)


def test_a_horizon_file_of_another_snapshot_is_refused(tmp_path, store, hdir):
    import json
    raw = _raw_copy(tmp_path)
    snap.read_snapshot_info(store, SNAP, raw, hdir, now=NOW)
    doc = json.loads((hdir / f"{SNAP}.json").read_text())
    other = hdir / "snap-0000000000000000.json"
    other.write_text(json.dumps(doc))
    from nflpred.serving import horizon
    with pytest.raises(horizon.HorizonError, match="does not describe"):
        horizon.verify(json.loads(other.read_text()), store, "snap-0000000000000000")


def test_no_earlier_snapshot_means_no_schedule_witness(store, run):
    wid, wdg, why = snap.find_witness(store, SNAP, run.info.data_horizon)
    assert wid is None and wdg is None and why == "no_earlier_phase1_snapshot"      # the v0 snapshot is not a Phase 1 snapshot


# ------------------------------------------------------------------ as-of equivalence across 14 years of later data
def trunc(dg, a):
    d = dg.copy()
    later = d["game_end_utc"].notna() & (d["game_end_utc"] >= a)
    for c in ("home_score", "away_score", "overtime", "pbp_n_plays"):
        d.loc[later, c] = pd.NA
    d.loc[later, ["game_end_utc", "result_available_at"]] = pd.NaT
    d.loc[later, ["is_played", "has_pbp", "has_snaps"]] = False
    d.loc[later, ["game_end_basis", "result_available_basis"]] = "not_played"
    return d


def test_a_2026_snapshot_gives_the_same_features_at_a_2012_as_of_as_data_that_stopped_there(run, cfg, p2):
    dg = run.dim_game
    a = pd.Timestamp(dg.loc[(dg["season"] == 2012) & (dg["week"] == 9), "cutoff_final_utc"].min())
    near = dg.loc[(dg["kickoff_utc"] > a) & (dg["kickoff_utc"] < a + pd.Timedelta(days=21)), "game_id"]
    assert len(near) > 30
    full = pit.make_asof_context(dg, a, p2, cfg.asof)
    cut = pit.make_asof_context(trunc(dg[dg["season"] <= 2013], a), a, p2, cfg.asof)
    assert full.history.shape == cut.history.shape and (full.history["game_end_utc"] < a).all()
    ff = pit.build_frame(full, B0).df.set_index("game_id").loc[near]
    fc = pit.build_frame(cut, B0).df.set_index("game_id").loc[near]
    cols = [c for c in ff.columns if c not in pit.ID_COLUMNS]
    assert np.allclose(ff[cols].to_numpy(float), fc[cols].to_numpy(float), atol=0, equal_nan=True)          # identical, not merely close
    pf, pc = prov.provenance_table(full).loc[near], prov.provenance_table(cut).loc[near]
    keep = [c for c in pf.columns if c != "n_snapshot_rows_after_as_of"]
    pd.testing.assert_frame_equal(pf[keep], pc[keep])
    assert (pf["n_snapshot_rows_after_as_of"] > 1000).all() and (pc["n_snapshot_rows_after_as_of"] == 0).all()
    assert (pf["max_input_known_at"] < a).all() and pf["bases_allowed"].all()
    # control: the same data at a LATER as_of gives different features
    later = pit.build_frame(pit.make_asof_context(dg, a + pd.Timedelta(days=14), p2, cfg.asof), B0).df.set_index("game_id")
    common = ff.index.intersection(later.index)
    assert len(common) > 10 and not np.allclose(ff.loc[common, "elo_diff"], later.loc[common, "elo_diff"])


def test_as_of_at_a_games_own_final_cutoff_reproduces_its_phase2_final_frame_row(run, cfg, p2):
    dg = run.dim_game[run.dim_game["season"] <= 2012].reset_index(drop=True)
    final = pit.build_frame(pit.make_context(dg, "final", p2, cfg.asof), B0).df.set_index("game_id")
    cols = [c for c in final.columns if c not in pit.ID_COLUMNS]
    sample = dg[dg["season"] == 2012].sort_values("kickoff_utc").iloc[[0, 20, 63, 130, 200, 260]]       # includes week 1, a bye-heavy and a late week
    for _, g in sample.iterrows():
        row = pit.build_frame(pit.make_asof_context(dg, g["cutoff_final_utc"], p2, cfg.asof), B0).df.set_index("game_id").loc[g["game_id"], cols]
        assert np.allclose(row.to_numpy(float), final.loc[g["game_id"], cols].to_numpy(float), atol=1e-12, equal_nan=True), g["game_id"]


# ------------------------------------------------------------------ the live schedule
def test_games_ahead_on_the_current_snapshot_matches_an_independent_count(run, cfg, p2):
    a = run.info.data_horizon
    ctx = pit.make_asof_context(run.dim_game, a, p2, cfg.asof, PHASE1_RULE, team_game=run.team_game)
    ga = prov.games_ahead(ctx)
    dg = run.dim_game
    played = dg[dg["is_played"].astype(bool) & (dg["game_end_utc"] < a)]
    sched = dg[dg["season"] == 2026].sort_values(["kickoff_utc", "game_id"])
    ended = set(played["game_id"])
    for gid in list(ga.index)[:: max(1, len(ga) // 25)]:
        g = dg[dg["game_id"] == gid].iloc[0]
        for side in ("home", "away"):
            team = g[f"{side}_team"]
            mine = sched[((sched["home_team"] == team) | (sched["away_team"] == team)) & (sched["kickoff_utc"] < g["kickoff_utc"])]
            assert ga.loc[gid, f"games_ahead_{side}"] == int((~mine["game_id"].isin(ended)).sum()), (gid, side)
    assert ga.max().max() >= 3 and (ga == 0).all(axis=1).any()
    nxt = ga[(ga == 0).all(axis=1)].index
    assert dg.set_index("game_id").loc[nxt, "week"].nunique() == 1          # only the next slate can be a non-projection


def test_current_snapshot_provenance_is_clean(run, cfg, p2):
    ctx = pit.make_asof_context(run.dim_game, run.info.data_horizon, p2, cfg.asof, PHASE1_RULE, team_game=run.team_game)
    pv = prov.provenance_table(ctx)
    assert (pv["max_input_known_at"] < run.info.data_horizon).all() and pv["bases_allowed"].all()
    assert (pv["n_snapshot_rows_after_as_of"] == 0).all()                    # the snapshot holds nothing from after its own horizon
    assert set(pv["elo_home_src_basis"]) <= {"rule_event_lag", "rule_event_lag_estimated"}


# ------------------------------------------------------------------ artifact parity on real tune-window data (predictions only)
def test_artifact_parity_with_scikit_learn_on_real_features(cfg, run, p2):
    p3 = load_phase3_config()
    created = pd.Timestamp("2026-12-10T12:00:00Z")
    a1 = runner.fit_live_artifact(cfg, p3, run, target_season=2010, created_at=created, commit="e" * 40)
    a2 = runner.fit_live_artifact(cfg, p3, run, target_season=2010, created_at=created, commit="e" * 40)
    assert a1.model_id == a2.model_id and a1.train_seasons == tuple(range(1999, 2010))                 # deterministic, trained strictly before 2010
    frame, _ = phase2_suite.build_frame(cfg, p2, run.dim_game, run.team_game, cutoff="final", last_season=2010, groups=B0)
    tr, te = frame[frame["season"] < 2010], frame[frame["season"] == 2010]
    spec = G.b0()
    c = tr[tr["tie"] == 0]
    clf = spec.classifier().build().fit(c[list(spec.features)], c["home_win"])
    reg = spec.regression().factory().fit(tr[list(spec.features)], tr["margin"])
    X = te[list(spec.features)].to_numpy(dtype=float)
    p, mu, sd = a1.predict_matrix(X)
    assert np.abs(p - clf.predict_proba(te[list(spec.features)])[:, 1]).max() < 1e-12
    assert np.abs(mu - reg.predict(te[list(spec.features)])).max() < 1e-12 and sd == pytest.approx(reg.predict_sigma(te[list(spec.features)])[0], abs=1e-12)
    a1.assert_scorable([2010, 2011])
    with pytest.raises(Exception, match="in-sample"):
        a1.assert_scorable([2009])


def test_every_estimated_record_in_the_real_history_has_a_bound_that_dominates_its_point_estimate_and_is_far_in_the_past(run):
    """Decision D12 on the real tables: the conservative upper bound is never earlier than the estimated availability it guards, and the real estimated records are
    old games (so every real upcoming prediction has its bound established). No outcome is read; only kickoff, game day, flags and availability times."""
    dg = run.dim_game
    played = dg[dg["is_played"].fillna(False).astype(bool)]
    est = played[prov.basis_of_result(played["result_available_basis"]) == prov.RULE_EVENT_LAG_ESTIMATED]
    assert len(est) == 1600
    rule = load_phase3_config().estimated_rule
    ub = prov.estimated_upper_bound(est["kickoff_utc"], est["kickoff_estimated"], est["gameday"], rule)
    assert ub.notna().all() and (ub >= pd.to_datetime(est["result_available_at"], utc=True)).all()
    assert ub.max() < pd.Timestamp("2019-01-01", tz="UTC") and (est["season"].astype(int) <= 2018).all()
    # a flagged-kickoff record is bounded by the end of its day anywhere on earth, not by the default time
    flagged = est["kickoff_estimated"].astype(bool)
    assert flagged.any() and (ub[flagged] > pd.to_datetime(est.loc[flagged, "kickoff_utc"], utc=True) + pd.Timedelta(hours=60)).all()


def test_the_real_upcoming_games_have_their_estimated_records_identified_and_every_bound_before_as_of(run, cfg, store):
    """The 2,250 estimated roof-history inputs behind the 79 upcoming games are listed by id, and none is unbounded."""
    from nflpred.serving.extract import build_extracts
    from nflpred.serving import registry
    b0 = registry.load_artifact(cfg.paths.experiments / "models", "mdl-af84bea4ab0af6973ade")
    prep = runner.prepare_asof(cfg, run, store, as_of=run.info.data_horizon)
    ex = build_extracts(prep.ctx, b0.features, prep.witness)
    assert len(ex) == 79
    n = sum(e["availability"]["estimated"]["n"] for e in ex.values())
    assert n == sum(e["n_estimated_inputs"] for e in ex.values()) == 2250
    assert all(e["availability"]["estimated"]["n_unbounded"] == 0 for e in ex.values())
    assert all(e["availability"]["estimated"]["records"]["elo_home"] == [] for e in ex.values())      # no Elo source of an upcoming game is estimated
    assert max(e["availability"]["estimated"]["max_upper_bound"] or "" for e in ex.values()) < "2019"
