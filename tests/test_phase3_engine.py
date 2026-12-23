"""Status rules, the input guard, the version 2 prediction schema and the pure prediction engine (docs/PHASE3_PLAN.md section 9.1)."""
import dataclasses
import json

import pandas as pd
import pytest

from nflpred.config import load_config
from nflpred.data.asof import LeakageError
from nflpred.features import pit
from nflpred.features import provenance as prov
from nflpred.features.config import load_phase2_config
from nflpred.predictions import engine as E
from nflpred.predictions.guard import InputGuard, MissingInputError, UnseenTeamError
from nflpred.predictions.status import StatusInputs, choose_as_of, decide_status, final_cutoff, kickoff_listed_late, plausible_kickoff
from nflpred.predictions.types import ContractError, OfficialPrediction, require_official
from nflpred.serving.extract import build_extracts
from test_phase2_pit import league
from test_phase3_artifact import fit, synth

MIN = pd.Timedelta(minutes=1)
K = pd.Timestamp("2026-12-13T18:00:00Z")
CUT = K - 90 * MIN
FEATS = {"elo_diff": 31.5, "rest_diff": 0.0, "neutral_site": 0.0, "is_playoff": 0.0, "div_game": 1.0, "indoor_prior": 0.0}


@pytest.fixture(scope="module")
def art():
    return fit(synth(), target=2026)                          # serves the season of the games in these tests


def availability(n_est=0, *, max_ub="2004-10-01T00:00:00.000000Z", unbounded=0):
    """The version 2 `availability` block (decision D12): n_est estimated roof-history records, each with a stated latest upper bound."""
    ids = [f"2004_{i + 1:02d}_AAA_BBB" for i in range(n_est)]
    return {"rule": {"version": 1, "max_event_hours": 24.0, "lag_hours": 36.0, "kickoff_slack_hours": 36.0},
            "estimated": {"n": n_est, "records": {"elo_home": [], "elo_away": [], "indoor": ids, "rating": []}, "n_unbounded": unbounded,
                          "max_upper_bound": max_ub if n_est else None, "binding_game_id": "indoor roof history" if n_est else None}}


def extract(as_of=CUT, *, known=None, ahead=(0, 0), witnessed=True, features=None, home_src="2026_14_a", away_src="2026_14_b", allowed=True,
            n_est=0, stale=(0, 0), kickoff=K, avail=None, version=2):
    ex = {"version": version, "game_id": "2026_15_DET_KC", "home_team": "KC", "away_team": "DET", "kickoff_utc": E.iso(kickoff.to_pydatetime()),
            "as_of": E.iso(pd.Timestamp(as_of).to_pydatetime()), "features": dict(FEATS if features is None else features),
            "elo": {"home": {"rating": 1520.0, "src_game_id": home_src, "known_at": "2026-12-08T12:00:00.000000Z", "basis": "rule_event_lag", "stale": stale[0]},
                    "away": {"rating": 1490.0, "src_game_id": away_src, "known_at": "2026-12-08T12:00:00.000000Z", "basis": "rule_event_lag", "stale": stale[1]}},
            "indoor": {"n_avail": 12, "max_known_at": "2026-12-05T12:00:00.000000Z", "n_estimated": 0}, "history": {"n_games": 7500, "hash": "abc"},
            "schedule": {}, "schedule_hash": "h", "schedule_witnessed": witnessed, "schedule_witness_reason": "witnessed" if witnessed else "no_witness_snapshot",
            "games_ahead": {"home": ahead[0], "away": ahead[1]}, "bases_allowed": allowed, "n_estimated_inputs": n_est, "n_history_after_cutoff": 0,
            "max_input_known_at": E.iso((pd.Timestamp(as_of) - 1 * pd.Timedelta(days=1) if known is None else known).to_pydatetime())}
    if version >= 2:
        ex["availability"] = availability(n_est) if avail is None else avail
    return ex


def issue(issued=CUT + 5 * MIN, created=CUT + 2 * MIN, horizon=CUT + 1 * MIN, witness="snap-witness"):
    return E.IssueContext(issued_at=issued.to_pydatetime(), data_snapshot_id="snap-now", snapshot_created_at=created.to_pydatetime(),
                          data_horizon=horizon.to_pydatetime(), witness_snapshot_id=witness, final_minutes_before_kickoff=90, code_commit="d" * 40)


# ------------------------------------------------------------------ official and provisional
def test_the_happy_path_is_official_and_verifiable(art):
    o = E.build_prediction(art, extract(), issue())
    p = o.prediction
    assert o.status == "official" and o.reasons == () and p.is_official and p.prediction_id.startswith("off-") and p.cutoff == "final"
    assert require_official(p) is p and p.verify()
    assert p.issued_at > p.as_of == p.cutoff_utc and p.model_id == art.model_id and p.witness_snapshot_id == "snap-witness" and not p.projection
    assert p.max_input_known_at < p.as_of < p.kickoff_utc


def test_provisional_when_issued_before_the_final_cutoff(art):
    as_of = CUT - 4 * 60 * MIN
    o = E.build_prediction(art, extract(as_of), issue(issued=CUT - 3 * 60 * MIN, created=CUT - 210 * MIN, horizon=as_of))
    p = o.prediction
    assert o.status == "provisional" and p.prediction_id.startswith("prv-") and not p.is_official and p.cutoff == "asof"
    assert {"as_of_is_not_the_final_cutoff", "issued_before_final_cutoff", "data_horizon_before_final_cutoff"} <= set(o.reasons)
    with pytest.raises(ContractError, match="provisional"):
        require_official(p)


@pytest.mark.parametrize("kw,reason", [
    (dict(ahead=(1, 0)), "projection_games_ahead"), (dict(ahead=(0, 3)), "projection_games_ahead"),
    (dict(witnessed=False), "schedule_not_witnessed"), (dict(allowed=False), "provenance_not_established")])
def test_each_condition_alone_prevents_official(art, kw, reason):
    o = E.build_prediction(art, extract(**kw), issue())
    assert o.status == "provisional" and reason in o.reasons and o.prediction.prediction_id.startswith("prv-")
    assert not o.prediction.is_official


def test_a_horizon_that_is_only_the_latest_fetch_prevents_official(art):
    """Everything else official, but the snapshot's data horizon was not verified for every source (a legacy horizon): provisional, with the reason."""
    o = E.build_prediction(art, extract(), dataclasses.replace(issue(), horizon_verified=False))
    assert o.status == "provisional" and o.reasons == ("data_horizon_not_all_sources_verified",) and o.prediction.prediction_id.startswith("prv-")
    assert E.build_prediction(art, extract(), issue()).status == "official"            # the default (verified) context is unchanged


def test_artifact_creation_after_issue_downgrades(art):
    late = dataclasses.replace(art, created_at=(CUT + 30 * MIN).to_pydatetime())
    late = dataclasses.replace(late, model_id=late.expected_id())
    o = E.build_prediction(late, extract(), issue(issued=CUT + 5 * MIN))
    assert o.status == "provisional" and "model_artifact_created_after_issue" in o.reasons


# ------------------------------------------------------------------ impossible combinations raise (nothing is recorded)
@pytest.mark.parametrize("name,kw,ex", [
    ("issued_at_kickoff", dict(issued=K), {}),
    ("issued_after_kickoff", dict(issued=K + MIN, created=K, horizon=K - MIN), {}),
    ("snapshot_created_after_issue", dict(issued=CUT + 5 * MIN, created=CUT + 6 * MIN), {}),
    ("horizon_after_snapshot_creation", dict(created=CUT + 2 * MIN, horizon=CUT + 3 * MIN), {}),
    ("as_of_after_issued", dict(issued=CUT - MIN, created=CUT - 2 * MIN, horizon=CUT - 3 * MIN), {}),
    ("as_of_after_data_horizon", dict(issued=CUT + 5 * MIN, created=CUT + 2 * MIN, horizon=CUT - 10 * MIN), {}),
    ("input_known_at_as_of", {}, dict(known=CUT)),
    ("input_known_after_as_of", {}, dict(known=CUT + MIN)),
])
def test_impossible_combinations_raise(art, name, kw, ex):
    with pytest.raises(LeakageError):
        E.build_prediction(art, extract(**ex), issue(**kw))


def test_a_model_trained_on_results_known_at_or_after_as_of_is_refused(art):
    train = dict(art.train, max_known_at=E.iso(CUT.to_pydatetime()))
    bad = dataclasses.replace(art, train=train)
    bad = dataclasses.replace(bad, model_id=bad.expected_id())
    with pytest.raises(LeakageError, match="trained on a result"):
        E.build_prediction(bad, extract(), issue())


def test_a_tampered_artifact_is_refused(art):
    bad = dataclasses.replace(art, classifier={**art.classifier, "intercept": art.classifier["intercept"] + 0.1})
    with pytest.raises(Exception, match="content-hash"):
        E.build_prediction(bad, extract(), issue())


# ------------------------------------------------------------------ the input guard
def test_unmodelled_missing_input_is_refused_not_imputed(art):
    o = E.build_prediction(art, extract(features={**FEATS, "elo_diff": None}), issue())
    assert o.status == "withheld" and o.prediction is None and "MissingInputError" in o.reasons[0] and "elo_diff" in o.reasons[0]
    nan = E.build_prediction(art, extract(features={**FEATS, "rest_diff": float("nan")}), issue())
    assert nan.status == "withheld"


def test_a_modelled_missing_input_is_predicted_and_listed_as_degraded(art):
    o = E.build_prediction(art, extract(features={**FEATS, "indoor_prior": None}), issue())
    assert o.status == "official" and any("indoor_prior" in d and "indicator" in d for d in o.prediction.degraded)
    assert any(f.name == "missing:indoor_prior" for f in o.prediction.factors)


def test_a_team_without_an_earlier_game_is_withheld(art):
    for kw in (dict(home_src=None), dict(away_src=None), dict(home_src=None, away_src=None)):
        o = E.build_prediction(art, extract(**kw), issue())
        assert o.status == "withheld" and "UnseenTeamError" in o.reasons[0]


def test_guard_unit():
    g = InputGuard(tuple(FEATS), ("indoor_prior",))
    assert g.check(FEATS) == ()
    assert len(g.check({**FEATS, "indoor_prior": None})) == 1
    with pytest.raises(MissingInputError):
        g.check({**FEATS, "div_game": None})
    with pytest.raises(MissingInputError, match="needs"):
        g.check({k: v for k, v in FEATS.items() if k != "div_game"})
    with pytest.raises(MissingInputError):
        g.check({**FEATS, "surprise": 1.0})
    with pytest.raises(UnseenTeamError):
        g.check_teams("x", None)
    g.check_teams("x", "y")


def test_no_input_with_a_known_time_is_withheld(art):
    ex = extract()
    ex["max_input_known_at"] = None
    assert E.build_prediction(art, ex, issue()).status == "withheld"


def test_degraded_notes_report_estimated_and_stale_inputs(art):
    o = E.build_prediction(art, extract(n_est=29, stale=(1, 0)), issue())
    assert any("fallback (estimated)" in d for d in o.prediction.degraded) and any("home team's previous result" in d for d in o.prediction.degraded)


# ------------------------------------------------------------------ audit: recompute from the embedded extract alone
def test_the_extract_alone_reproduces_the_prediction_bit_for_bit(art):
    ex = extract()
    p = E.build_prediction(art, ex, issue()).prediction
    raw, fh = E.predict_from_extract(art, json.loads(json.dumps(ex)))          # through JSON, as a ledger line would be read
    assert raw.p_home_win == p.p_home_win and raw.margin_mean == p.margin_mean and raw.margin_sd == p.margin_sd and fh == p.feature_hash
    changed = dict(ex, features={**FEATS, "elo_diff": FEATS["elo_diff"] + 1e-9})
    assert E.predict_from_extract(art, changed)[1] != p.feature_hash


def test_editing_a_recorded_prediction_breaks_its_id(art):
    p = E.build_prediction(art, extract(), issue()).prediction
    assert dataclasses.replace(p, p_home_win=min(0.99, p.p_home_win + 0.01)).verify() is False
    assert dataclasses.replace(p, issued_at=p.issued_at + MIN).verify() is False
    d = p.to_dict()
    d["data_snapshot_id"] = "snap-other"
    with pytest.raises(ContractError, match="altered"):
        OfficialPrediction.from_dict(d)
    assert OfficialPrediction.from_dict(json.loads(json.dumps(p.to_dict()))) == p


def test_provenance_summary_is_small_and_complete(art):
    s = E.provenance_summary(extract(n_est=5))
    assert s["estimated_input_records"] == 5 and s["elo_bases"] == {"rule_event_lag": 2} and s["schedule_witnessed"] is True
    assert s["max_input_known_at"].startswith("2026-12-12")


# ------------------------------------------------------------------ the version 2 schema
def base_kw(**over):
    kw = dict(game_id="g", cutoff="final", cutoff_utc=CUT.to_pydatetime(), kickoff_utc=K.to_pydatetime(),
              max_input_known_at=(CUT - pd.Timedelta(days=1)).to_pydatetime(), model_name="B0", model_version="v", feature_hash="f", code_commit="c",
              p_home_win=0.6, margin_mean=2.0, margin_sd=13.0)
    kw.update(over)
    return kw


def v2_kw(**over):
    return base_kw(**dict(dict(schema_version=2, status="official", issued_at=(CUT + 5 * MIN).to_pydatetime(), as_of=CUT.to_pydatetime(), data_snapshot_id="s",
                               snapshot_created_at=(CUT + 2 * MIN).to_pydatetime(), data_horizon=(CUT + MIN).to_pydatetime(), witness_snapshot_id="w", model_id="mdl-x",
                               games_ahead_home=0, games_ahead_away=0, projection=False), **over))


def test_version_1_records_are_unchanged_and_cannot_carry_version_2_fields():
    p = OfficialPrediction.create(**base_kw())
    assert p.verify() and p.prediction_id.startswith("off-") and p.schema_version == 1 and "issued_at" not in p._payload()
    assert OfficialPrediction.from_dict(p.to_dict()) == p
    with pytest.raises(ContractError, match="version 1"):
        OfficialPrediction.create(**base_kw(issued_at=(CUT + MIN).to_pydatetime()))
    with pytest.raises(ContractError):
        OfficialPrediction.create(**base_kw(status="provisional"))               # a provisional record is a version 2 concept


def test_version_2_official_requirements_each_fail_closed():
    OfficialPrediction.create(**v2_kw())
    cases = {"issued before the cutoff": dict(issued_at=(CUT - MIN).to_pydatetime(), snapshot_created_at=(CUT - 2 * MIN).to_pydatetime(), data_horizon=(CUT - 3 * MIN).to_pydatetime()),
             "as_of is not the cutoff": dict(as_of=(CUT - MIN).to_pydatetime()),
             "data horizon before cutoff": dict(data_horizon=(CUT - MIN).to_pydatetime()),
             "projection": dict(games_ahead_home=1, projection=True),
             "no witness": dict(witness_snapshot_id=None),
             "not the final cutoff": dict(cutoff="early")}
    for name, over in cases.items():
        with pytest.raises((LeakageError, ContractError)):
            OfficialPrediction.create(**v2_kw(**over))
    with pytest.raises(LeakageError, match="snapshot was created"):
        OfficialPrediction.create(**v2_kw(snapshot_created_at=(CUT + 6 * MIN).to_pydatetime()))
    with pytest.raises(LeakageError, match="after issued_at"):
        OfficialPrediction.create(**v2_kw(as_of=(CUT + 6 * MIN).to_pydatetime(), cutoff_utc=(CUT + 6 * MIN).to_pydatetime(), max_input_known_at=CUT.to_pydatetime()))
    with pytest.raises(LeakageError, match="kickoff"):
        OfficialPrediction.create(**v2_kw(issued_at=(K + MIN).to_pydatetime()))
    with pytest.raises(ContractError, match="projection"):
        OfficialPrediction.create(**v2_kw(games_ahead_home=2))


def test_version_2_provisional_requirements():
    kw = v2_kw(status="provisional", cutoff="asof", witness_snapshot_id=None, cutoff_utc=(CUT - 60 * MIN).to_pydatetime(), as_of=(CUT - 60 * MIN).to_pydatetime(),
               max_input_known_at=(CUT - 3 * 60 * MIN).to_pydatetime(), data_horizon=(CUT - 60 * MIN).to_pydatetime())
    p = OfficialPrediction.create(**kw)
    assert p.prediction_id.startswith("prv-") and not p.is_official and p.verify()
    with pytest.raises(ContractError):
        OfficialPrediction.create(**{**kw, "cutoff": "final"})
    with pytest.raises(LeakageError, match="horizon"):
        OfficialPrediction.create(**{**kw, "data_horizon": (CUT - 61 * MIN).to_pydatetime()})
    with pytest.raises(ContractError, match="needs"):
        OfficialPrediction.create(**{**kw, "model_id": None})
    # an `off-` id cannot be attached to a provisional record and vice versa
    with pytest.raises(ContractError, match="prv-"):
        OfficialPrediction(prediction_id="off-" + "0" * 20, **kw)
    with pytest.raises(ContractError, match="off-"):
        OfficialPrediction(prediction_id="prv-" + "0" * 20, **v2_kw())


def test_is_official_flag_must_agree_with_status():
    d = OfficialPrediction.create(**v2_kw()).to_dict()
    d["is_official"] = False
    with pytest.raises(ContractError, match="disagrees"):
        OfficialPrediction.from_dict(d)


# ------------------------------------------------------------------ status helpers
def test_choose_as_of_prefers_the_final_cutoff_only_when_it_can_be_official():
    assert final_cutoff(K, 90) == CUT
    assert choose_as_of(CUT + 5 * MIN, CUT + MIN, K, 90) == CUT
    assert choose_as_of(CUT + 5 * MIN, CUT - 30 * MIN, K, 90) == CUT - 30 * MIN        # the data does not reach the cutoff: use the horizon
    assert choose_as_of(CUT - 5 * MIN, CUT + 10 * MIN, K, 90) == CUT - 5 * MIN         # not yet the cutoff: as of now, never in the future


def test_decide_status_returns_every_reason_at_once():
    x = StatusInputs(issued_at=CUT - 60 * MIN, as_of=CUT - 61 * MIN, snapshot_created_at=CUT - 61 * MIN + 30 * pd.Timedelta(seconds=1), data_horizon=CUT - 61 * MIN,
                     kickoff_utc=K, final_minutes_before_kickoff=90, games_ahead_home=2, games_ahead_away=0, schedule_witnessed=False,
                     provenance_ok=False, guard_ok=False, artifact_created_at=CUT, artifact_max_train_known_at=CUT - 100 * pd.Timedelta(days=1), horizon_verified=False)
    d = decide_status(x)
    assert d.status == "provisional" and len(d.reasons) == 9 and d.as_of == CUT - 61 * MIN


# ------------------------------------------------------------------ integration on the synthetic league (real as-of context and extracts)
@pytest.fixture(scope="module")
def league_dg(tmp_path_factory):
    return league(load_config(), tmp_path_factory.mktemp("lg"))


def test_extracts_from_a_real_asof_context_flow_through_the_engine(league_dg):
    art = fit(synth(), target=2023, created_at=pd.Timestamp("2023-01-01T00:00:00Z"), as_of_fit=pd.Timestamp("2023-01-02T00:00:00Z"))   # an artifact that existed in 2023
    cfg, p2 = load_config(), load_phase2_config()
    dg = league_dg
    g = dg[(dg["season"] == 2023) & (dg["week"] == 5)].sort_values("kickoff_utc").iloc[0]
    a = pd.Timestamp(g["cutoff_final_utc"])
    ctx = pit.make_asof_context(dg, a, p2, cfg.asof)
    wit = prov.schedule_witness(dg, dg, list(ctx.targets["game_id"]))
    ex = build_extracts(ctx, art.features, wit)
    assert set(ex) == set(ctx.targets["game_id"]) and all(e["as_of"] == E.iso(a.to_pydatetime()) for e in ex.values())
    e = ex[g["game_id"]]
    assert e["games_ahead"] == {"home": 0, "away": 0} and e["schedule_witnessed"] and e["bases_allowed"] and e["history"]["n_games"] > 0
    assert pd.Timestamp(e["max_input_known_at"]) < a and set(e["features"]) == set(art.features)
    json.dumps(e)                                                                    # an extract is plain JSON
    iss = E.IssueContext(issued_at=(a + 5 * MIN).to_pydatetime(), data_snapshot_id="s", snapshot_created_at=(a + 2 * MIN).to_pydatetime(),
                         data_horizon=(a + MIN).to_pydatetime(), witness_snapshot_id="w", final_minutes_before_kickoff=90, code_commit="c")
    out = {gid: E.build_prediction(art, x, iss) for gid, x in ex.items() if pd.Timestamp(x["kickoff_utc"]) > a + 5 * MIN}
    assert out[g["game_id"]].status == "official"
    same_slot = {gid for gid, x in ex.items() if x["kickoff_utc"] == ex[g["game_id"]]["kickoff_utc"]}          # games sharing this final cutoff
    assert all(out[gid].status == "official" for gid in same_slot)
    others = [o for gid, o in out.items() if gid not in same_slot]
    assert others and all(o.status == "provisional" and "as_of_is_not_the_final_cutoff" in o.reasons for o in others)
    assert any("projection_games_ahead" in o.reasons for o in others)               # later weeks: both teams have unplayed games ahead
    for o in out.values():
        assert o.prediction.max_input_known_at < o.prediction.as_of
        raw, fh = E.predict_from_extract(art, ex[o.game_id])
        assert raw.p_home_win == o.prediction.p_home_win and fh == o.prediction.feature_hash
    # the witness is what makes it official: the same inputs without one are only provisional
    nw = build_extracts(ctx, art.features, prov.schedule_witness(dg, None, list(ctx.targets["game_id"])))
    o = E.build_prediction(art, nw[g["game_id"]], dataclasses.replace(iss, witness_snapshot_id=None))
    assert o.status == "provisional" and o.reasons == ("schedule_not_witnessed",)


# ------------------------------------------------------------------ O14: the kickoff time
@pytest.mark.parametrize("stadium,kickoff,ok", [
    ("PHI00", "2026-12-13T18:00:00Z", True),       # 13:00 ET at home
    ("PHI00", "2026-12-13T14:30:00Z", False),      # 09:30 ET at a home stadium: the international-game venue error
    ("LON02", "2026-10-11T13:30:00Z", True),       # 09:30 ET in London
    ("LON00", "2018-10-15T01:30:00Z", False),      # 21:30 ET listed for a London game: the 12-hour source error
    ("GER00", "2026-11-15T14:30:00Z", True),
    ("MEX00", "2026-11-23T01:15:00Z", True),       # Monday night in Mexico City is a normal evening kickoff
    ("SAO00", "2026-09-06T00:15:00Z", True),       # 20:15 ET Friday
    (None, "2026-12-13T18:00:00Z", True),
    ("NYG00", "2004-10-04T13:00:00Z", False),      # Monday 09:00 ET: really 21:00
])
def test_the_kickoff_plausibility_rule(stadium, kickoff, ok):
    assert plausible_kickoff(pd.Timestamp(kickoff).to_pydatetime(), stadium) is ok


@pytest.mark.parametrize("stadium,kickoff,late", [
    ("LON00", "2018-10-15T01:30:00Z", True),       # 21:30 ET listed for a London game: really 09:30
    ("LON02", "2026-10-11T13:30:00Z", False),      # 09:30 ET in London
    ("LON02", "2007-10-28T17:00:00Z", False),      # 13:00 ET in London
    ("JAX00", "2026-10-11T13:30:00Z", False),      # an international game stored with a home stadium: the time is right
    ("PHI00", "2026-12-14T01:20:00Z", False),      # a Sunday night game at home
    ("MEL00", "2026-09-11T00:20:00Z", False),
    (None, "2026-12-13T18:00:00Z", False),
])
def test_only_a_kickoff_listed_too_late_blocks_official(stadium, kickoff, late):
    assert kickoff_listed_late(pd.Timestamp(kickoff).to_pydatetime(), stadium) is late


def test_a_london_game_listed_in_the_evening_cannot_be_official(art):
    late_k = K + 510 * MIN                                         # 21:30 ET
    cut = late_k - 90 * MIN
    i = issue(issued=cut + 5 * MIN, created=cut + 2 * MIN, horizon=cut + MIN)
    london = extract(cut, kickoff=late_k)
    london["schedule"] = {"stadium_id": "LON02"}
    o = E.build_prediction(art, london, i)
    assert o.status == "provisional" and "kickoff_listed_too_late" in o.reasons and not o.prediction.is_official
    assert E.build_prediction(art, extract(cut, kickoff=late_k), i).status == "official"     # negative control: the same time at a home stadium


def test_an_early_kickoff_at_a_home_stadium_can_still_be_official(art):
    early = K - 270 * MIN                                          # 08:30 ET: flagged by the preview, never blocked
    cut = early - 90 * MIN
    i = issue(issued=cut + 5 * MIN, created=cut + 2 * MIN, horizon=cut + MIN)
    assert E.build_prediction(art, extract(cut, kickoff=early), i).status == "official"


# ------------------------------------------------------------------ O15: the model's season
def test_a_model_from_another_season_cannot_be_official(art):
    stale = fit(synth(), target=2025)                              # last season's model, still registered
    o = E.build_prediction(stale, extract(), issue())
    assert o.status == "provisional" and "model_not_fitted_for_this_season" in o.reasons and not o.prediction.is_official
    assert E.build_prediction(art, extract(), issue()).status == "official"                  # negative control: the 2026 model
