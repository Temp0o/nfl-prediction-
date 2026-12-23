"""Decision D12: a record whose availability time is only ESTIMATED may reach a prediction only if a conservative UPPER BOUND on its availability is strictly
before as_of; the estimated point time alone is never enough, and if the bound is not established the affected prediction is withheld. Estimated provenance
stays explicitly identifiable. Every proof has a negative control."""
import copy

import pandas as pd
import pytest

from nflpred.config import load_config
from nflpred.features import pit
from nflpred.features import provenance as prov
from nflpred.features.config import load_phase2_config
from nflpred.phase3_config import EstimatedRule, load_phase3_config
from nflpred.predictions import engine as E
from nflpred.predictions.types import iso
from nflpred.serving import audit as au
from nflpred.serving import horizon as hz
from nflpred.serving import ledger as lg
from nflpred.serving.extract import build_extracts
from test_phase2_pit import league
from test_phase3_artifact import fit, synth
from test_phase3_engine import CUT, K, MIN, availability, extract, issue

H = pd.Timedelta(hours=1)
RULE = EstimatedRule(max_event_hours=24, lag_hours=36, kickoff_slack_hours=36)


@pytest.fixture(scope="module")
def art():
    return fit(synth(), target=2026)                          # serves the season of the games in these tests


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def p2():
    return load_phase2_config()


# ------------------------------------------------------------------ the rule itself
def _frame(kick, est, day):
    return (pd.Series(pd.to_datetime([kick], utc=True)), pd.Series([est], dtype="boolean"), pd.Series([day]))


def test_the_bound_is_latest_kickoff_plus_the_event_cap_plus_the_lag():
    k, e, d = _frame("2005-10-02T17:00:00Z", False, "2005-10-02")
    assert prov.estimated_upper_bound(k, e, d, RULE).iloc[0] == pd.Timestamp("2005-10-02T17:00:00Z") + 60 * H


def test_a_flagged_default_kickoff_is_bounded_by_the_end_of_the_day_anywhere_on_earth_not_by_the_default():
    # the default kickoff (13:00 ET = 17:00Z) is only a guess; the real kickoff can be as late as local midnight at UTC-12 = day 36:00 UTC
    k, e, d = _frame("1999-09-12T17:00:00Z", True, "1999-09-12")
    got = prov.estimated_upper_bound(k, e, d, RULE).iloc[0]
    assert got == pd.Timestamp("1999-09-12T00:00:00Z") + 36 * H + 60 * H and got > pd.Timestamp("1999-09-12T17:00:00Z") + 60 * H


def test_a_bound_that_cannot_be_computed_is_missing_not_zero():
    k, e, d = _frame("1999-09-12T17:00:00Z", True, None)
    assert pd.isna(prov.estimated_upper_bound(k, e, d, RULE).iloc[0])
    k2 = pd.Series(pd.to_datetime([None], utc=True))
    assert pd.isna(prov.estimated_upper_bound(k2, pd.Series([False], dtype="boolean"), pd.Series(["2005-10-02"]), RULE).iloc[0])
    # an unknown flag is treated as an estimated kickoff, never as an observed one
    k3, _, d3 = _frame("2005-10-02T17:00:00Z", False, "2005-10-02")
    assert prov.estimated_upper_bound(k3, pd.Series([pd.NA], dtype="boolean"), d3, RULE).iloc[0] > pd.Timestamp("2005-10-02T17:00:00Z") + 60 * H


def test_the_bound_is_never_earlier_than_the_phase_1_point_estimate_it_guards():
    """Phase 1 estimates a game end as kickoff + 6 h (or + 14 h for a flagged kickoff) and adds the 36-hour lag. The bound must dominate that estimate."""
    from nflpred.data.settings import load_data_cfg
    dc = load_data_cfg(load_config())
    rule = load_phase3_config().estimated_rule
    assert rule.lag_hours == dc.result_buffer_hours, "the bound's lag must be the Phase 1 availability lag"
    assert rule.max_event_hours >= dc.max_game_hours and rule.max_event_hours > dc.fallback_game_hours
    assert rule.max_event_hours >= dc.estimated_kickoff_fallback_hours - 12      # the flagged-kickoff slack already covers the default's 14 h guess
    k, e, d = _frame("2005-10-02T17:00:00Z", False, "2005-10-02")
    assert prov.estimated_upper_bound(k, e, d, rule).iloc[0] >= k.iloc[0] + (dc.fallback_game_hours + dc.result_buffer_hours) * H
    k, e, d = _frame("1999-09-12T17:00:00Z", True, "1999-09-12")
    assert prov.estimated_upper_bound(k, e, d, rule).iloc[0] >= k.iloc[0] + (dc.estimated_kickoff_fallback_hours + dc.result_buffer_hours) * H


def test_a_loosened_config_is_refused():
    from nflpred.config import ConfigError
    import tomllib
    from nflpred.phase3_config import PHASE3_CONFIG, Phase3Cfg, load_phase3_config as load
    raw = tomllib.loads(PHASE3_CONFIG.read_text())
    raw["availability"]["estimated"]["lag_hours"] = 12            # tighter than the approved 36-hour lag
    assert Phase3Cfg(raw).estimated_rule.lag_hours == 12
    import tempfile, pathlib
    d = pathlib.Path(tempfile.mkdtemp())
    (d / "p3.toml").write_text(PHASE3_CONFIG.read_text().replace("lag_hours = 36", "lag_hours = 12"))
    with pytest.raises(ConfigError, match="at least as loose"):
        load(d / "p3.toml")


# ------------------------------------------------------------------ the engine: withheld unless the bound is established
def test_estimated_records_with_a_bound_strictly_before_as_of_are_usable_and_stay_identifiable(art):
    o = E.build_prediction(art, extract(n_est=29), issue())
    assert o.status == "official" and o.prediction is not None
    assert any("29 input record(s) rely on a fallback (estimated) availability time" in d for d in o.prediction.degraded)
    assert E.provenance_summary(extract(n_est=29))["estimated_input_records"] == 29


@pytest.mark.parametrize("max_ub,why", [
    (iso(CUT.to_pydatetime()), "equal to as_of"),
    (iso((CUT + 1 * MIN).to_pydatetime()), "after as_of"),
    (None, "missing"),
])
def test_a_bound_not_strictly_before_as_of_withholds_the_prediction(art, max_ub, why):
    ex = extract(n_est=3)
    ex["availability"]["estimated"]["max_upper_bound"] = max_ub
    o = E.build_prediction(art, ex, issue())
    assert o.status == "withheld" and o.prediction is None and "EstimatedAvailabilityError" in o.reasons[0], why
    ok = extract(n_est=3)                                             # negative control: the same extract with a bound one microsecond earlier is usable
    ok["availability"]["estimated"]["max_upper_bound"] = iso((CUT - pd.Timedelta(microseconds=1)).to_pydatetime())
    assert E.build_prediction(art, ok, issue()).status == "official"


def test_a_record_counted_as_unbounded_withholds_even_if_the_stored_latest_bound_looks_fine(art):
    o = E.build_prediction(art, extract(n_est=3, avail=availability(3, unbounded=1)), issue())
    assert o.status == "withheld" and "EstimatedAvailabilityError" in o.reasons[0]


def test_counts_that_disagree_withhold(art):
    ex = extract(n_est=3)
    ex["availability"]["estimated"]["records"]["indoor"].pop()
    assert E.build_prediction(art, ex, issue()).status == "withheld"
    ex2 = extract(n_est=3)
    ex2["n_estimated_inputs"] = 4
    assert E.build_prediction(art, ex2, issue()).status == "withheld"


def test_without_estimated_records_nothing_changes_and_no_bound_is_needed(art):
    assert E.build_prediction(art, extract(n_est=0), issue()).status == "official"
    ex = extract(n_est=0)
    ex["availability"]["estimated"]["max_upper_bound"] = None
    assert E.estimated_bound_problem(ex, CUT.to_pydatetime()) is None


def test_the_withholding_applies_to_provisional_predictions_too(art):
    as_of = CUT - 4 * 60 * MIN
    ex = extract(as_of, n_est=2, avail=availability(2, max_ub=iso((as_of + 1 * H).to_pydatetime())))
    o = E.build_prediction(art, ex, issue(issued=CUT - 3 * 60 * MIN, created=CUT - 210 * MIN, horizon=as_of))
    assert o.status == "withheld" and o.prediction is None


def test_a_version_2_extract_must_carry_its_availability_block(art):
    ex = extract()
    del ex["availability"]
    with pytest.raises(Exception, match="availability"):
        E.build_prediction(art, ex, issue())


def test_a_version_1_extract_is_still_read_for_legacy_provisional_entries_but_never_written_as_official(art, tmp_path):
    ex1 = extract(n_est=29, version=1)
    assert E.legacy_extract(ex1) and not E.legacy_extract(extract())
    o = E.build_prediction(art, ex1, issue())                  # the pure engine reproduces what the legacy ledger entries recorded
    assert o.prediction is not None
    import test_phase3_ledger as tl
    led, clock = tl.make(tmp_path, art)
    legacy = tl.extract(version=1)
    pred = tl.pred_for(art, legacy, clock.now())
    assert pred.status == "official"
    with pytest.raises(lg.LedgerError, match="version 2 input extract"):
        led.append_prediction(pred, legacy, art, horizon_basis=hz.BASIS_ALL_VERIFIED)
    current = tl.extract()                                             # negative control: the same game with a version 2 extract is written
    assert led.append_prediction(tl.pred_for(art, current, clock.now()), current, art, horizon_basis=hz.BASIS_ALL_VERIFIED)["prediction"]["status"] == "official"


# ------------------------------------------------------------------ the builder: records are found, identified and bounded
def make_estimated(dg, game_id, *, flagged=False):
    """Make one real game of the league an ESTIMATED-end game exactly as Phase 1 does: end = kickoff + 6 h (+ the labelled basis), available 36 h later."""
    d = dg.copy()
    i = d.index[d["game_id"] == game_id][0]
    ko = d.loc[i, "kickoff_utc"]
    d.loc[i, "game_end_utc"] = ko + 6 * H
    d.loc[i, "result_available_at"] = ko + 42 * H
    d.loc[i, "game_end_basis"] = "fallback_estimated_kickoff" if flagged else "fallback_kickoff_plus_duration"
    d.loc[i, "result_available_basis"] = "rule_kickoff_plus_fallback"
    d.loc[i, "kickoff_estimated"] = flagged
    return d


def source_game(dg, as_of, cfg, p2):
    ctx = pit.make_asof_context(dg, as_of, p2, cfg.asof)
    pv = prov.provenance_table(ctx, RULE)
    gid = pv.index[0]
    return ctx, pv, gid, pv.loc[gid, "elo_home_src_game"]


def extracts_for(d, as_of, cfg, p2):
    ctx = pit.make_asof_context(d, as_of, p2, cfg.asof)
    wit = prov.schedule_witness(d, None, list(ctx.targets["game_id"]))
    return ctx, build_extracts(ctx, ("elo_diff", "rest_diff", "neutral_site", "is_playoff", "div_game", "indoor_prior"), wit)


def test_an_estimated_elo_source_is_identified_bounded_and_counted(cfg, p2, tmp_path):
    dg = league(cfg, tmp_path)
    a = pd.Timestamp(dg.loc[(dg["season"] == 2023) & (dg["week"] == 5), "cutoff_final_utc"].min())
    ctx0 = pit.make_asof_context(dg, a, p2, cfg.asof)
    base = prov.provenance_table(ctx0, RULE)
    gid = base.index[0]
    src = base.loc[gid, "elo_home_src_game"]
    d = make_estimated(dg, src)
    ctx, ex = extracts_for(d, a, cfg, p2)
    e = ex[gid]
    est = e["availability"]["estimated"]
    ko = pd.Timestamp(d.loc[d["game_id"] == src, "kickoff_utc"].iloc[0])
    assert e["elo"]["home"]["basis"] == "rule_event_lag_estimated" and src in est["records"]["elo_home"]
    assert est["n"] == e["n_estimated_inputs"] >= 1 and est["n_unbounded"] == 0
    assert pd.Timestamp(est["max_upper_bound"]) >= ko + 60 * H and est["binding_game_id"]
    assert pd.Timestamp(est["max_upper_bound"]) < a                      # a week later: comfortably bounded


def test_an_estimated_source_whose_bound_is_not_yet_before_as_of_is_counted_unbounded_and_the_prediction_is_withheld(cfg, p2, tmp_path, art):
    dg = league(cfg, tmp_path)
    a = pd.Timestamp(dg.loc[(dg["season"] == 2023) & (dg["week"] == 5), "cutoff_final_utc"].min())
    gid0 = prov.provenance_table(pit.make_asof_context(dg, a, p2, cfg.asof), RULE).index[0]
    src = prov.provenance_table(pit.make_asof_context(dg, a, p2, cfg.asof), RULE).loc[gid0, "elo_home_src_game"]
    d = make_estimated(dg, src)
    ko = pd.Timestamp(d.loc[d["game_id"] == src, "kickoff_utc"].iloc[0])
    # an as-of 50 h after that kickoff: the estimated point time (+42 h) is already past, the bound (+60 h) is not
    for as_of, usable in ((ko + 50 * H, False), (ko + 61 * H, True)):
        ctx, ex = extracts_for(d, as_of, cfg, p2)
        homes = [e for e in ex.values() if src in e["availability"]["estimated"]["records"]["elo_home"] + e["availability"]["estimated"]["records"]["elo_away"]]
        assert homes, "the estimated game should be a source for at least one upcoming game"
        for e in homes:
            assert (e["availability"]["estimated"]["n_unbounded"] == 0) is usable
            assert (E.estimated_bound_problem(e, as_of.to_pydatetime()) is None) is usable


def test_a_flagged_kickoff_is_bounded_by_the_end_of_its_game_day(cfg, p2, tmp_path):
    dg = league(cfg, tmp_path)
    a = pd.Timestamp(dg.loc[(dg["season"] == 2023) & (dg["week"] == 5), "cutoff_final_utc"].min())
    ctx0 = pit.make_asof_context(dg, a, p2, cfg.asof)
    src = prov.provenance_table(ctx0, RULE).iloc[0]["elo_home_src_game"]
    d = make_estimated(dg, src, flagged=True)
    ctx = pit.make_asof_context(d, a, p2, cfg.asof)
    pv = prov.provenance_table(ctx, RULE)
    row = d[d["game_id"] == src].iloc[0]
    day36 = pd.Timestamp(row["gameday"]).tz_localize("UTC") + 36 * H
    want = max(pd.Timestamp(row["kickoff_utc"]), day36) + 60 * H
    got = pv[pv["elo_home_src_game"] == src]["elo_home_src_upper_bound"].iloc[0]
    assert got == want


def test_roof_history_estimated_records_are_listed_with_their_ids(cfg, p2, tmp_path):
    dg = league(cfg, tmp_path)
    a = pd.Timestamp(dg.loc[(dg["season"] == 2023) & (dg["week"] == 6), "cutoff_final_utc"].min())
    ctx0 = pit.make_asof_context(dg, a, p2, cfg.asof)
    t = ctx0.targets.iloc[0]
    # an earlier game at that stadium becomes an estimated one
    earlier = dg[(dg["stadium_id"] == t["stadium_id"]) & (dg["kickoff_utc"] < t["kickoff_utc"])]
    assert len(earlier), "the league fixture gives every stadium earlier games"
    gid = earlier.iloc[0]["game_id"]
    d = make_estimated(dg, gid)
    ctx, ex = extracts_for(d, a, cfg, p2)
    e = ex[t["game_id"]]
    assert gid in e["availability"]["estimated"]["records"]["indoor"] and e["indoor"]["n_estimated"] >= 1
    assert e["availability"]["estimated"]["n"] == e["n_estimated_inputs"]


# ------------------------------------------------------------------ the shadow rating inputs are checked the same way
def test_rating_inputs_that_are_estimated_are_identified_and_bounded(cfg, p2, tmp_path):
    from nflpred.serving import shadow_f1
    dg = league(cfg, tmp_path)
    a = pd.Timestamp(dg.loc[(dg["season"] == 2023) & (dg["week"] == 6), "cutoff_final_utc"].min())
    ctx0 = pit.make_asof_context(dg, a, p2, cfg.asof)
    used = ctx0.history["game_id"].iloc[0]
    d = make_estimated(dg, used)
    ctx = pit.make_asof_context(d, a, p2, cfg.asof)
    rp = shadow_f1.rating_provenance(ctx, 4, RULE)
    assert rp["n_estimated"] == 1 and rp["estimated_ids"] == [used] and rp["n_unbounded"] == 0 and rp["binding_game_id"] == used
    ko = pd.Timestamp(d.loc[d["game_id"] == used, "kickoff_utc"].iloc[0])
    assert pd.Timestamp(rp["max_upper_bound"]) == ko + 60 * H
    # negative control: the same record with an as-of before its bound counts as unbounded
    ctx_early = pit.make_asof_context(d, ko + 50 * H, p2, cfg.asof)
    assert shadow_f1.rating_provenance(ctx_early, 4, RULE)["n_unbounded"] == 1


# ------------------------------------------------------------------ the audit
def test_the_audit_names_a_forged_bound(tmp_path):
    ex = extract(n_est=3)
    ex["availability"]["estimated"]["max_upper_bound"] = iso((CUT + 1 * H).to_pydatetime())
    assert "not strictly before" in E.estimated_bound_problem(ex, CUT.to_pydatetime())
    assert E.estimated_bound_problem(extract(n_est=3), CUT.to_pydatetime()) is None
    assert au.estimated_bound_problem is E.estimated_bound_problem            # the audit uses the same function the engine does


def test_the_ledger_refuses_a_stored_extract_whose_bound_was_moved_after_the_prediction_was_made(tmp_path, art):
    """The prediction is built from an honest extract; the ledger is then handed an extract whose latest bound has been pushed past as_of. The ledger rebuilds the
    prediction from what it is given, which is now withheld, so nothing is written."""
    import test_phase3_ledger as tl
    led, clock = tl.make(tmp_path, art)
    honest = tl.extract(n_est=3)
    pred = tl.pred_for(art, honest, clock.now())
    assert pred.status == "official"
    forged = copy.deepcopy(honest)
    forged["availability"]["estimated"]["max_upper_bound"] = iso((CUT + 1 * H).to_pydatetime())
    with pytest.raises(lg.LedgerError, match="does not follow"):
        led.append_prediction(pred, forged, art, horizon_basis=hz.BASIS_ALL_VERIFIED)
    assert len(led.predictions()) == 0
