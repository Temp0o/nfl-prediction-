"""Phase 3 point-in-time proofs (docs/PHASE3_PLAN.md section 9.1): data published or first observed after `as_of` cannot affect a prediction,
a snapshot generated later gives the same answer as one that stopped at `as_of`, and a backfilled timestamp is never evidence.
Every proof has a negative control that shows the same harness DOES move when the information is legitimately available."""
import numpy as np
import pandas as pd
import pytest

from nflpred.config import load_config
from nflpred.data.asof import LeakageError
from nflpred.features import pit
from nflpred.features import provenance as prov
from nflpred.features.config import load_phase2_config
from test_phase2_pit import league

B0_GROUPS = ["elo", "context"]


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def p2():
    return load_phase2_config()


@pytest.fixture
def dg(cfg, tmp_path):
    return league(cfg, tmp_path)


def as_of_mid(dg, week=5):
    return pd.Timestamp(dg.loc[(dg["season"] == 2023) & (dg["week"] == week), "cutoff_final_utc"].min())


def ctx_at(dg, as_of, cfg, p2):
    return pit.make_asof_context(dg, as_of, p2, cfg.asof)


def hash_at(dg, as_of, cfg, p2):
    return pit.build_frame(ctx_at(dg, as_of, cfg, p2), B0_GROUPS).content_hash()


def scramble(dg, mask, seed=0):
    d = dg.copy()
    rng = np.random.default_rng(seed)
    idx = d.index[mask]
    d.loc[idx, "home_score"] = rng.integers(0, 60, len(idx))
    d.loc[idx, "away_score"] = rng.integers(0, 60, len(idx))
    return d


def truncate_at(dg, as_of):
    """What a snapshot taken at `as_of` could hold: everything about games that ended at or after as_of is absent."""
    d = dg.copy()
    later = d["game_end_utc"].notna() & (d["game_end_utc"] >= as_of)
    for c in ("home_score", "away_score", "overtime", "pbp_n_plays", "game_end_utc", "result_available_at"):
        d.loc[later, c] = pd.NA if c not in ("game_end_utc", "result_available_at") else pd.NaT
    d.loc[later, ["is_played", "has_pbp", "has_snaps"]] = False
    d.loc[later, ["game_end_basis", "result_available_basis"]] = "not_played"
    return d


# ------------------------------------------------------------------ the as-of context itself
def test_asof_context_targets_are_the_games_not_yet_kicked_off(dg, cfg, p2):
    a = as_of_mid(dg)
    ctx = ctx_at(dg, a, cfg, p2)
    assert (ctx.targets["kickoff_utc"] > a).all() and (ctx.targets["cutoff_utc"] == a).all()
    assert set(ctx.targets["game_id"]) == set(dg.loc[dg["kickoff_utc"] > a, "game_id"])
    assert ctx.cutoff == "asof" and ctx.schedule is not None and len(ctx.schedule) == len(dg)


def test_asof_context_refuses_a_naive_timestamp(dg, cfg, p2):
    with pytest.raises(ValueError, match="timezone-aware"):
        pit.make_asof_context(dg, pd.Timestamp("2023-10-08 12:00"), p2, cfg.asof)


def test_asof_at_a_games_final_cutoff_reproduces_its_final_frame_row(dg, cfg, p2):
    final = pit.build_frame(pit.make_context(dg, "final", p2, cfg.asof), B0_GROUPS).df.set_index("game_id")
    cols = [c for c in final.columns if c not in pit.ID_COLUMNS]
    games = dg[dg["season"] == 2023].sort_values("kickoff_utc").iloc[[4, 8, 12, 17, 20]]
    for _, g in games.iterrows():
        row = pit.build_frame(ctx_at(dg, g["cutoff_final_utc"], cfg, p2), B0_GROUPS).df.set_index("game_id").loc[g["game_id"], cols]
        want = final.loc[g["game_id"], cols]
        assert np.allclose(row.to_numpy(dtype=float), want.to_numpy(dtype=float), atol=1e-12, equal_nan=True), g["game_id"]
        assert (row.isna() == want.isna()).all()


# ------------------------------------------------------------------ planted future information
def test_results_that_become_available_after_as_of_cannot_change_any_feature(dg, cfg, p2):
    a = as_of_mid(dg)
    late = (dg["result_available_at"] >= a) & dg["is_played"].astype(bool)
    assert late.sum() > 10                                              # there IS a post-as_of future to plant
    base = hash_at(dg, a, cfg, p2)
    for seed in (1, 2, 3):
        assert hash_at(scramble(dg, late, seed), a, cfg, p2) == base


def test_negative_control_results_available_before_as_of_do_change_features(dg, cfg, p2):
    a = as_of_mid(dg)
    early = (dg["result_available_at"] < a) & dg["is_played"].astype(bool)
    assert hash_at(scramble(dg, early, 1), a, cfg, p2) != hash_at(dg, a, cfg, p2)


def test_data_first_observed_after_as_of_cannot_affect_the_prediction(dg, cfg, p2):
    """A result whose first observation is after as_of is excluded even if its play happened long before as_of."""
    a = as_of_mid(dg)
    gid = prov.provenance_table(ctx_at(dg, a, cfg, p2))["elo_home_src_game"].iloc[0]      # a result that feeds a target's rating
    i = dg.index[dg["game_id"] == gid][0]
    assert dg.loc[i, "result_available_at"] < a                          # genuinely available in the real data
    seen_late = dg.copy()
    seen_late.loc[i, "result_available_at"] = a + pd.Timedelta(days=1)   # but first observed after as_of
    seen_late.loc[i, "result_available_basis"] = "observed_ingest"
    absent = truncate_rows(dg, [gid])
    assert model_cols(seen_late, a, cfg, p2).equals(model_cols(absent, a, cfg, p2))
    # negative control: observed before as_of, the same result does move the features
    seen_early = dg.copy()
    seen_early.loc[i, "result_available_basis"] = "observed_ingest"
    assert model_cols(seen_early, a, cfg, p2).equals(model_cols(dg, a, cfg, p2))
    assert not model_cols(seen_early, a, cfg, p2).equals(model_cols(absent, a, cfg, p2))


def model_cols(dg, a, cfg, p2):
    """The columns a model can see (B0 inputs plus the two ratings). The `*_stale` flags are diagnostics that distinguish
    'result exists but is not yet available' from 'no such game', so they are compared separately."""
    df = pit.build_frame(ctx_at(dg, a, cfg, p2), B0_GROUPS).df
    return df[["game_id", "elo_home", "elo_away", "elo_diff", "rest_diff", "neutral_site", "is_playoff", "div_game", "indoor_prior"]]


def truncate_rows(dg, game_ids):
    d = dg.copy()
    m = d["game_id"].isin(game_ids)
    d.loc[m, ["home_score", "away_score"]] = pd.NA
    d.loc[m, "is_played"] = False
    d.loc[m, ["game_end_utc", "result_available_at"]] = pd.NaT
    d.loc[m, ["game_end_basis", "result_available_basis"]] = "not_played"
    return d


def test_a_snapshot_generated_later_gives_the_same_features_as_one_that_stopped_at_as_of(dg, cfg, p2):
    a = as_of_mid(dg)
    full, cut = dg, truncate_at(dg, a)
    assert full["is_played"].sum() > cut["is_played"].sum()             # the late snapshot really holds more
    c_full, c_cut = ctx_at(full, a, cfg, p2), ctx_at(cut, a, cfg, p2)
    assert pit.build_frame(c_full, B0_GROUPS).content_hash() == pit.build_frame(c_cut, B0_GROUPS).content_hash()
    pf, pc = prov.provenance_table(c_full), prov.provenance_table(c_cut)
    keep = [c for c in pf.columns if c != "n_snapshot_rows_after_as_of"]
    pd.testing.assert_frame_equal(pf[keep], pc[keep])
    pd.testing.assert_frame_equal(prov.games_ahead(c_full), prov.games_ahead(c_cut))
    assert prov.history_fingerprint(c_full) == prov.history_fingerprint(c_cut)
    # the late snapshot physically holds post-as_of rows; the context drops them before any feature runs, and the table says how many
    assert (pf["n_snapshot_rows_after_as_of"] > 0).all() and (pc["n_snapshot_rows_after_as_of"] == 0).all()
    assert (c_full.history["game_end_utc"] < a).all() and len(c_full.history) == len(c_cut.history)
    # games that ended before as_of but whose result was not yet available (36-hour rule) are listed separately, and are the same in both
    assert (pf["n_history_after_cutoff"] == (c_full.history["score_available_at"] >= a).sum()).all()


def test_negative_control_the_equivalence_check_is_sensitive_to_a_different_as_of(dg, cfg, p2):
    a = as_of_mid(dg)
    assert hash_at(dg, a, cfg, p2) != hash_at(dg, a + pd.Timedelta(days=9), cfg, p2)


def test_moving_a_records_availability_across_as_of_flips_the_features(dg, cfg, p2):
    a = as_of_mid(dg)
    ctx = ctx_at(dg, a, cfg, p2)
    pv = prov.provenance_table(ctx)
    gid = pv["elo_home_src_game"].iloc[0]
    i = dg.index[dg["game_id"] == gid][0]
    base = hash_at(dg, a, cfg, p2)
    later = dg.copy()
    later.loc[i, "result_available_at"] = a + pd.Timedelta(minutes=1)
    assert hash_at(later, a, cfg, p2) != base                            # crossing as_of: the record leaves
    same_side = dg.copy()
    same_side.loc[i, "result_available_at"] = dg.loc[i, "result_available_at"] - pd.Timedelta(hours=1)
    assert hash_at(same_side, a, cfg, p2) == base                        # staying before as_of: nothing changes
    just_before = dg.copy()
    just_before.loc[i, "result_available_at"] = a - pd.Timedelta(seconds=1)
    assert hash_at(just_before, a, cfg, p2) == base                      # strictly-before is the rule...
    at_as_of = dg.copy()
    at_as_of.loc[i, "result_available_at"] = a
    assert hash_at(at_as_of, a, cfg, p2) != base                         # ...so known exactly at as_of is NOT usable


def test_provenance_max_input_known_at_is_computed_and_strictly_before_as_of(dg, cfg, p2):
    a = as_of_mid(dg)
    pv = prov.provenance_table(ctx_at(dg, a, cfg, p2))
    assert (pv["max_input_known_at"] < a).all()
    expect = pv[["elo_home_src_known_at", "elo_away_src_known_at", "indoor_max_known_at"]].max(axis=1)
    assert (pv["max_input_known_at"] == expect).all()


# ------------------------------------------------------------------ backfill is never evidence; unverifiable records are unavailable
def test_an_initial_load_timestamp_is_never_evidence_of_availability():
    ts = "2026-12-09T18:45:30Z"
    for kind in ("initial_load", "backfill", "", "unknown"):
        with pytest.raises(prov.BackfillNotEvidence):
            prov.known_at_from_fetch(kind, ts)
    assert issubclass(prov.BackfillNotEvidence, LeakageError)
    assert prov.known_at_from_fetch("refresh", ts) == pd.Timestamp(ts)          # negative control: a genuine refresh observation is accepted
    assert prov.INITIAL_LOAD_BACKFILL not in prov.ALLOWED_OFFICIAL and prov.INITIAL_LOAD_BACKFILL in prov.NEVER_EVIDENCE
    assert prov.NONE not in prov.ALLOWED_OFFICIAL and not (prov.ALLOWED_OFFICIAL & prov.NEVER_EVIDENCE)


def test_unrecognised_availability_basis_is_none_not_a_guess():
    s = pd.Series(["rule_game_end_plus_buffer", "rule_kickoff_plus_fallback", "observed_ingest", "not_played", "initial_load", None, "weird"])
    assert list(prov.basis_of_result(s)) == ["rule_event_lag", "rule_event_lag_estimated", "observed_live", "none", "none", "none", "none"]


def test_a_source_record_with_a_non_evidence_basis_makes_the_game_non_official(dg, cfg, p2):
    a = as_of_mid(dg)
    pv = prov.provenance_table(ctx_at(dg, a, cfg, p2))
    assert pv["bases_allowed"].all()
    gid = pv["elo_home_src_game"].iloc[0]
    d = dg.copy()
    d.loc[d["game_id"] == gid, "result_available_basis"] = "initial_load_backfill"   # a timestamp that is only a backfill
    pv2 = prov.provenance_table(ctx_at(d, a, cfg, p2))
    bad = pv2.index[~pv2["bases_allowed"]]
    assert len(bad) >= 1 and (pv2.loc[bad, ["elo_home_src_game", "elo_away_src_game"]] == gid).any(axis=1).all()
    assert pv2.loc[pv2["bases_allowed"], ["elo_home_src_game", "elo_away_src_game"]].ne(gid).all().all()


def test_an_indoor_prior_record_with_a_non_evidence_basis_also_makes_the_game_non_official(dg, cfg, p2):
    """The roof history behind `indoor_prior` is an input too. A record there whose availability basis is a backfill (or unrecognised) must keep
    the game provisional, even when it is not either team's Elo source game."""
    a = as_of_mid(dg)
    ctx = ctx_at(dg, a, cfg, p2)
    pv = prov.provenance_table(ctx)
    assert pv["bases_allowed"].all() and (pv["indoor_n_disallowed_basis"] == 0).all()
    t = ctx.targets.set_index("game_id")
    gid = next(g for g in pv.index if pv.loc[g, "indoor_n_avail"] > 0)
    st = t.loc[gid, "stadium_id"]
    h = ctx.history
    elo_src = {pv.loc[gid, "elo_home_src_game"], pv.loc[gid, "elo_away_src_game"]}
    pool = h[(h["stadium_id"] == st) & (h["score_available_at"] < a) & ~h["game_id"].isin(elo_src)]
    assert len(pool), "the synthetic league has an earlier game at this stadium that is not an Elo source"
    d = dg.copy()
    d.loc[d["game_id"] == pool["game_id"].iloc[0], "result_available_basis"] = "initial_load_backfill"
    pv2 = prov.provenance_table(ctx_at(d, a, cfg, p2))
    assert not pv2.loc[gid, "bases_allowed"] and pv2.loc[gid, "indoor_n_disallowed_basis"] >= 1
    assert pv2.loc[gid, ["elo_home_src_basis", "elo_away_src_basis"]].isin(list(prov.ALLOWED_OFFICIAL)).all()       # Elo inputs alone were fine


def test_a_played_game_without_any_availability_time_is_refused_not_imputed(dg, cfg, p2):
    d = dg.copy()
    i = d.index[d["is_played"].astype(bool)][3]
    d.loc[i, "result_available_at"] = pd.NaT
    with pytest.raises(LeakageError, match="no availability time"):
        ctx_at(d, as_of_mid(dg), cfg, p2)


def test_a_missing_input_stays_missing_in_the_frame(dg, cfg, p2):
    a = pd.Timestamp(dg.loc[(dg["season"] == 2022) & (dg["week"] == 2), "cutoff_final_utc"].min())
    f = pit.build_frame(ctx_at(dg, a, cfg, p2), B0_GROUPS).df
    new_stadium = f[f["indoor_prior_n"] == 0]
    assert len(new_stadium) >= 1 and new_stadium["indoor_prior"].isna().all()        # no earlier game at that stadium: NaN, never zero
    assert f.loc[f["indoor_prior_n"] > 0, "indoor_prior"].notna().all()


def test_an_as_of_before_any_game_has_ended_is_refused(dg, cfg, p2):
    with pytest.raises(ValueError, match="no game had ended"):
        ctx_at(dg, pd.Timestamp(dg["kickoff_utc"].min()) - pd.Timedelta(days=1), cfg, p2)


# ------------------------------------------------------------------ games ahead
def brute_games_ahead(dg, a):
    out = {}
    for _, g in dg[dg["kickoff_utc"] > a].iterrows():
        for side in ("home", "away"):
            team = g[f"{side}_team"]
            mine = dg[(dg["season"] == g["season"]) & ((dg["home_team"] == team) | (dg["away_team"] == team)) & (dg["kickoff_utc"] < g["kickoff_utc"])]
            ended = mine["is_played"].astype(bool) & (mine["game_end_utc"] < a)
            out[(g["game_id"], side)] = int((~ended).sum())
    return out


@pytest.mark.parametrize("week", [3, 5, 7])
def test_games_ahead_matches_a_brute_force_count(dg, cfg, p2, week):
    a = as_of_mid(dg, week)
    ga = prov.games_ahead(ctx_at(dg, a, cfg, p2))
    want = brute_games_ahead(dg, a)
    for gid, row in ga.iterrows():
        assert row["games_ahead_home"] == want[(gid, "home")] and row["games_ahead_away"] == want[(gid, "away")]
    assert (ga["games_ahead_home"] + ga["games_ahead_away"]).max() > 0     # a mid-season as-of does produce projections


def test_games_ahead_is_zero_only_for_the_next_slate(dg, cfg, p2):
    a = as_of_mid(dg, 5)
    ctx = ctx_at(dg, a, cfg, p2)
    ga = prov.games_ahead(ctx)
    wk = ctx.targets.set_index("game_id")["week"]
    first_week = ga[(ga["games_ahead_home"] == 0) & (ga["games_ahead_away"] == 0)].index
    assert len(first_week) >= 1 and set(wk[first_week]) == {5}
    later = wk[wk > 5].index
    assert ((ga.loc[later, "games_ahead_home"] > 0) & (ga.loc[later, "games_ahead_away"] > 0)).all()


def test_games_ahead_needs_an_asof_context(dg, cfg, p2):
    with pytest.raises(ValueError, match="as-of context"):
        prov.games_ahead(pit.make_context(dg, "final", p2, cfg.asof))


# ------------------------------------------------------------------ schedule witness
def _ids(dg, n=3):
    return list(dg[dg["season"] == 2023].sort_values("kickoff_utc")["game_id"].iloc[-n:])


def test_without_a_witness_snapshot_nothing_is_witnessed(dg):
    w = prov.schedule_witness(dg, None, _ids(dg))
    assert not w["witnessed"].any() and (w["reason"] == "no_witness_snapshot").all() and (w["schedule_hash"].str.len() > 0).all()


def test_an_identical_earlier_snapshot_witnesses_the_schedule(dg):
    w = prov.schedule_witness(dg, dg.copy(), _ids(dg))
    assert w["witnessed"].all() and (w["reason"] == "witnessed").all()


def test_a_schedule_change_after_the_witness_is_detected_per_field(dg):
    ids = _ids(dg)
    wit = dg.copy()
    i = wit.index[wit["game_id"] == ids[0]][0]
    wit.loc[i, "kickoff_utc"] = wit.loc[i, "kickoff_utc"] + pd.Timedelta(hours=3)        # the game was flexed after the witness was taken
    j = wit.index[wit["game_id"] == ids[1]][0]
    wit.loc[j, "stadium_id"] = "S_ELSEWHERE"
    wit = wit[wit["game_id"] != ids[2]]
    w = prov.schedule_witness(dg, wit, ids)
    assert not w["witnessed"].any()
    assert w.loc[ids[0], "reason"] == "changed_after_witness: kickoff_utc"
    assert w.loc[ids[1], "reason"] == "changed_after_witness: stadium_id"
    assert w.loc[ids[2], "reason"] == "absent_in_witness"


def test_a_change_to_a_non_schedule_column_does_not_break_the_witness(dg):
    ids = _ids(dg)
    wit = dg.copy()
    wit["roof"] = "closed"                                                               # at-kickoff column: not a schedule fact
    assert prov.schedule_witness(dg, wit, ids)["witnessed"].all()


def test_the_schedule_hash_follows_the_values_used(dg):
    ids = _ids(dg)
    a = prov.schedule_witness(dg, dg, ids)["schedule_hash"]
    moved = dg.copy()
    i = moved.index[moved["game_id"] == ids[0]][0]
    moved.loc[i, "kickoff_utc"] = moved.loc[i, "kickoff_utc"] + pd.Timedelta(hours=1)
    b = prov.schedule_witness(moved, dg, ids)["schedule_hash"]
    assert a[ids[0]] != b[ids[0]] and a[ids[1]] == b[ids[1]]
