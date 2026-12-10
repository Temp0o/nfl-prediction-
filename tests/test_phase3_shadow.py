"""The frozen shadow model B0 + F1 on the real Phase 1 tables: fit parity, as-of equivalence, rating provenance, and independence from B0.
Features and fitted values only: no outcome of any game is scored here."""
import copy
import json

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
from nflpred.models import live_f1
from nflpred.phase3_config import load_phase3_config
from nflpred.predictions.engine import predict_from_extract
from nflpred.predictions.types import canonical_json
from nflpred.serving import extract as b0_extract
from nflpred.serving import runner, shadow_f1

SNAP = "snap-55b02cb76ac5a6f5"
REAL = load_data_cfg(load_config())
needs_data = pytest.mark.skipif(not (REAL.core_dir / "dim_game.csv.gz").exists(), reason="Phase 1 data not built")
pytestmark = [needs_data, pytest.mark.data]
CREATED = pd.Timestamp("2026-12-10T12:00:00Z")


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


@pytest.fixture(scope="module")
def prep(cfg, run, store):
    return runner.prepare_asof(cfg, run, store)


@pytest.fixture(scope="module")
def p3():
    return load_phase3_config()


@pytest.fixture(scope="module")
def f1_art(cfg, p3, run):
    return shadow_f1.fit_live_f1(cfg, p3, run, target_season=2026, created_at=CREATED, commit="f" * 40)


# ------------------------------------------------------------------ the fitted shadow artifact
def test_the_shadow_is_b0_plus_exactly_one_feature_and_has_its_own_identity(cfg, p3, run, f1_art):
    b0 = runner.fit_live_artifact(cfg, p3, run, target_season=2026, created_at=CREATED, commit="f" * 40)
    assert f1_art.model_name == "B0+F1_score_ridge" and b0.model_name == "B0"
    assert f1_art.features == b0.features + ("score_margin_edge",)
    assert f1_art.model_id != b0.model_id and f1_art.params_hash() != b0.params_hash()
    assert f1_art.model_version == live_f1.MODEL_VERSION != b0.model_version
    assert f1_art.train_seasons == b0.train_seasons == tuple(range(1999, 2026))          # both trained strictly before 2026; no 2026 outcome
    assert f1_art.train["n_classifier"] == b0.train["n_classifier"] and f1_art.train["n_margin"] == b0.train["n_margin"]
    assert f1_art.verify() and b0.verify()


def test_the_shadow_artifact_reproduces_scikit_learn_on_real_features(cfg, p3, run, p2):
    art = shadow_f1.fit_live_f1(cfg, p3, run, target_season=2010, created_at=CREATED, commit="e" * 40)
    frame, _ = phase2_suite.build_frame(cfg, p2, run.dim_game, run.team_game, cutoff="final", last_season=2010, groups=live_f1.F1_GROUPS)
    tr, te = frame[frame["season"] < 2010], frame[frame["season"] == 2010]
    spec = live_f1.f1_spec()
    feats = list(spec.features)
    c = tr[tr["tie"] == 0]
    clf = spec.classifier().build().fit(c[feats], c["home_win"])
    reg = spec.regression().factory().fit(tr[feats], tr["margin"])
    p, mu, sd = art.predict_matrix(te[feats].to_numpy(dtype=float))
    assert np.abs(p - clf.predict_proba(te[feats])[:, 1]).max() < 1e-12
    assert np.abs(mu - reg.predict(te[feats])).max() < 1e-12 and sd == pytest.approx(reg.predict_sigma(te[feats])[0], abs=1e-12)
    assert "score_margin_edge" in art.modelled_missing                  # the first games of 1999 have no rating: the model was trained to see that


def test_refactoring_the_fit_left_b0_exactly_as_it_was(cfg, p3, run):
    """The live B0 artifact saved at G1 must be reproducible from the same frame by the generalised fitting function."""
    from nflpred.serving import registry
    saved = registry.load_artifact(cfg.paths.experiments / "models", "mdl-af84bea4ab0af6973ade")
    again = runner.fit_live_artifact(cfg, p3, run, target_season=2026, created_at=CREATED, commit="f" * 40)
    assert again.params_hash() == saved.params_hash() == "dcfa0ced619e9f7b"


# ------------------------------------------------------------------ extracts
def test_f1_extract_recomputes_bit_for_bit_and_accounts_for_the_rating_inputs(f1_art, prep):
    ex = shadow_f1.build_f1_extracts(prep.ctx, f1_art.features, prep.witness)
    assert len(ex) == len(prep.ctx.targets) == 79
    as_of = pd.Timestamp(prep.as_of)
    for gid, e in ex.items():
        r = e["ratings"]
        assert r["edge"] == e["features"]["score_margin_edge"] and r["provenance"]["n_games"] > 500
        assert pd.Timestamp(r["provenance"]["max_known_at"]) < as_of and pd.Timestamp(e["max_input_known_at"]) < as_of
        assert e["bases_allowed"] and r["provenance"]["bases_allowed"]
        assert (r["half_life_days"], r["season_carry"], r["lambda"]) == (180.0, 1.0, 2.0)          # the frozen constants, copied not tuned
        raw, fh = predict_from_extract(f1_art, e)
        assert 0 < raw.p_home_win < 1 and fh
        json.dumps(e)                                                                              # plain JSON


def test_building_the_shadow_extracts_cannot_change_the_b0_extracts(cfg, p3, run, prep):
    b0 = runner.fit_live_artifact(cfg, p3, run, target_season=2026, created_at=CREATED, commit="f" * 40)
    before = b0_extract.build_extracts(prep.ctx, b0.features, prep.witness)
    shadow_f1.build_f1_extracts(prep.ctx, live_f1.f1_spec().features, prep.witness)
    after = b0_extract.build_extracts(prep.ctx, b0.features, prep.witness)
    assert canonical_json(before) == canonical_json(after)
    ex = shadow_f1.build_f1_extracts(prep.ctx, live_f1.f1_spec().features, prep.witness)
    for gid, e in ex.items():                                 # the F1 extract carries B0's own inputs unchanged
        assert {f: e["features"][f] for f in b0.features} == before[gid]["features"]
        assert e["elo"] == before[gid]["elo"] and e["games_ahead"] == before[gid]["games_ahead"]


# ------------------------------------------------------------------ as-of discipline for the rating
def test_a_result_that_became_available_after_as_of_cannot_move_the_rating(cfg, run, p2):
    """The last results before as_of are not yet available under the 36-hour rule: flipping their scores must not change F1 for any target."""
    dg = run.dim_game
    a = pd.Timestamp("2026-12-09T10:00:00Z")           # Monday night's game ended 04:04 on Dec 8 but its result is only available (36 h rule) from 16:04 on Dec 9
    ctx = pit.make_asof_context(dg, a, p2, cfg.asof, PHASE1_RULE, team_game=run.team_game)
    late = ctx.history[ctx.history["score_available_at"] >= a]
    assert len(late) >= 1, "expected at least one game that ended before as_of but is not yet available"
    base = pit.build_frame(ctx, live_f1.F1_GROUPS).df.set_index("game_id")
    flipped = dg.copy()
    sel = flipped["game_id"].isin(late["game_id"])
    flipped.loc[sel, "home_score"], flipped.loc[sel, "away_score"] = 0, 70
    ctx2 = pit.make_asof_context(flipped, a, p2, cfg.asof, PHASE1_RULE, team_game=run.team_game)
    moved = pit.build_frame(ctx2, live_f1.F1_GROUPS).df.set_index("game_id")
    cols = [c for c in base.columns if c.startswith("score_margin_") or c in live_f1.f1_spec().features]
    assert np.array_equal(base[cols].to_numpy(float), moved[cols].to_numpy(float), equal_nan=True)
    # control: the same edit on a result that WAS available does move the rating
    ok = ctx.history[ctx.history["score_available_at"] < a].sort_values("kickoff_utc").iloc[-1]
    ch = dg.copy()
    m = ch["game_id"] == ok["game_id"]
    ch.loc[m, "home_score"], ch.loc[m, "away_score"] = 0, 70
    ctx3 = pit.make_asof_context(ch, a, p2, cfg.asof, PHASE1_RULE, team_game=run.team_game)
    ctrl = pit.build_frame(ctx3, live_f1.F1_GROUPS).df.set_index("game_id")
    assert not np.allclose(base["score_margin_edge"].to_numpy(float), ctrl["score_margin_edge"].to_numpy(float), equal_nan=True)


def test_f1_features_at_a_2012_as_of_equal_those_from_data_that_stopped_there(run, cfg, p2):
    from test_phase3_real_data import trunc
    dg = run.dim_game
    a = pd.Timestamp(dg.loc[(dg["season"] == 2012) & (dg["week"] == 9), "cutoff_final_utc"].min())
    near = dg.loc[(dg["kickoff_utc"] > a) & (dg["kickoff_utc"] < a + pd.Timedelta(days=21)), "game_id"]
    full = pit.make_asof_context(dg, a, p2, cfg.asof, PHASE1_RULE)
    cut = pit.make_asof_context(trunc(dg[dg["season"] <= 2013], a), a, p2, cfg.asof, PHASE1_RULE)
    ff = pit.build_frame(full, live_f1.F1_GROUPS).df.set_index("game_id").loc[near]
    fc = pit.build_frame(cut, live_f1.F1_GROUPS).df.set_index("game_id").loc[near]
    cols = [c for c in ff.columns if c not in pit.ID_COLUMNS]
    assert np.array_equal(ff[cols].to_numpy(float), fc[cols].to_numpy(float), equal_nan=True)
    assert shadow_f1.rating_provenance(full, 4) == shadow_f1.rating_provenance(cut, 4)
    later = pit.build_frame(pit.make_asof_context(dg, a + pd.Timedelta(days=14), p2, cfg.asof, PHASE1_RULE), live_f1.F1_GROUPS).df.set_index("game_id")
    common = ff.index.intersection(later.index)
    assert len(common) > 10 and not np.allclose(ff.loc[common, "score_margin_edge"], later.loc[common, "score_margin_edge"], equal_nan=True)


def test_a_rating_input_with_an_unusable_basis_blocks_official_eligibility(cfg, run, p2):
    """If any result the rating was fitted on has an availability basis outside the allowed set, `bases_allowed` turns False for every shadow
    extract (while B0's own bases are untouched), so the shadow can never reach `official` on the strength of an unproven record."""
    dg = run.dim_game.copy()
    a = pd.Timestamp(run.info.data_horizon)
    ctx0 = pit.make_asof_context(dg, a, p2, cfg.asof, PHASE1_RULE, team_game=run.team_game)
    used = ctx0.history[(ctx0.history["score_available_at"] < a) & (ctx0.history["season"] >= 2022)].sort_values("kickoff_utc").iloc[0]
    # a game from an early season that no team's latest Elo source depends on: only the rating (4 seasons back) reads it
    dg.loc[dg["game_id"] == used["game_id"], "result_available_basis"] = "initial_load_backfill_unknown"
    ctx = pit.make_asof_context(dg, a, p2, cfg.asof, PHASE1_RULE, team_game=run.team_game)
    rp = shadow_f1.rating_provenance(ctx, 4)
    assert rp["bases_allowed"] is False and rp["bases"].get("none", 0) >= 1
    pv = prov.provenance_table(ctx)
    # B0 is affected only where its own inputs used that record: its stadium's roof history (the Elo sources are later games). Elsewhere B0 is untouched.
    t = ctx.targets.set_index("game_id")
    at_stadium = (t["stadium_id"] == used["stadium_id"]).reindex(pv.index).fillna(False)
    assert not pv.loc[at_stadium, "bases_allowed"].any() and pv.loc[~at_stadium, "bases_allowed"].all()
