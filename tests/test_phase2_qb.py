"""Quarterback value, expected-starter model and its leakage guards (Phase 2, step 6), on a synthetic league."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from nflpred.config import load_config
from nflpred.data.asof import LeakageError
from nflpred.features import labels, pit, pit_check, qb, registry
from nflpred.features.availability import PHASE1_RULE
from nflpred.features.config import load_phase2_config
from test_phase2_pit import TEAMS, league  # noqa: F401  (synthetic six-team league builder)

DAY = pd.Timedelta(days=1)


@pytest.fixture(scope="module")
def p2():
    return load_phase2_config()


def qb_rows(dg, seed=5, swap_from=("2023", 4), swap_teams=("KC", "GB")):
    """One starter per team-game (QB_<team>_1; QB_<team>_2 from week 4 of 2023 for the swap teams) and sometimes a reliever."""
    rng = np.random.default_rng(seed)
    rows = []
    for _, g in dg.iterrows():
        for team in (g["home_team"], g["away_team"]):
            new = team in swap_teams and (g["season"], g["week"]) >= (int(swap_from[0]), swap_from[1])
            for who, started in ((f"QB_{team}_{2 if new else 1}", True), (f"QB_{team}_R", False)):
                if not started and rng.random() < 0.6:
                    continue
                att = int(rng.integers(25, 45)) if started else int(rng.integers(1, 6))
                sk = int(rng.integers(0, 5))
                rows.append({"game_id": g["game_id"], "team": team, "season": g["season"], "week": g["week"], "qb_id": who, "started": started,
                             "attempts": att, "sacks": sk, "pass_yards": float(rng.integers(120, 340) if started else rng.integers(0, 40)),
                             "sack_yards_lost": float(7 * sk), "pass_td": int(rng.integers(0, 4)), "interceptions": int(rng.integers(0, 3))})
    return pd.DataFrame(rows)


@pytest.fixture
def world(tmp_path):
    cfg = load_config()
    dg = league(cfg, tmp_path, seeds=21)
    return cfg, dg, qb_rows(dg)


@pytest.fixture(autouse=True)
def small_training_floor(monkeypatch):
    monkeypatch.setattr(qb, "MIN_TRAIN_SIDES", 20)       # the synthetic league has 48 team-games a season, not 570


def ctx_of(world, p2, cutoff="final", injuries=None, qg=None):
    cfg, dg, q = world
    return pit.make_context(dg, cutoff, p2, cfg.asof, PHASE1_RULE, qb_game=q if qg is None else qg, injuries=injuries)


def one_event(game_id, team, who, started, kick, **stats):
    d = {"game_id": game_id, "team": team, "season": 2022, "week": 1, "qb_id": who, "started": started,
         "attempts": 30, "sacks": 2, "pass_yards": 240.0, "sack_yards_lost": 14.0, "pass_td": 2, "interceptions": 1}
    d.update(stats)
    return d


# ------------------------------------------------------------------ value engine
def brute_force_value(ev, qb_id, c):
    """Straight from the definition: decayed sums of everything available strictly before c."""
    H = pd.Timedelta(days=qb.HALF_LIFE_DAYS)
    ev = ev[ev["stats_available_at"] < c].sort_values(["stats_available_at", "kickoff_utc", "qb_id"], kind="stable")
    w = 0.5 ** ((c - ev["stats_available_at"]) / H)
    career_before = ev.groupby("qb_id")["den"].cumsum() - ev["den"]
    S_l, N_l = (w * ev["num"]).sum(), (w * ev["den"]).sum()
    nov = career_before < qb.NOVICE_CAREER_N
    S_n, N_n = (w[nov] * ev.loc[nov, "num"]).sum(), (w[nov] * ev.loc[nov, "den"]).sum()
    mine = ev["qb_id"] == qb_id
    S, N = (w[mine] * ev.loc[mine, "num"]).sum(), (w[mine] * ev.loc[mine, "den"]).sum()
    mu_l, mu_n = S_l / N_l, S_n / N_n
    return (S + qb.PRIOR_STRENGTH * mu_n) / (N + qb.PRIOR_STRENGTH) - mu_l, N, mu_n - mu_l


def test_events_follow_the_formula_and_drop_rows_with_missing_fields_instead_of_zero_filling(world, p2):
    cfg, dg, q = world
    q = q.copy()
    q["pass_yards"] = q["pass_yards"].astype("Float64")
    bad = q.index[0]
    q.loc[bad, "pass_yards"] = pd.NA
    ev = qb._qb_events(ctx_of(world, p2, qg=q))
    assert len(ev) == len(q) - 1                                               # dropped, never read as 0 yards
    r = q.iloc[1]
    row = ev[(ev["game_id"] == r["game_id"]) & (ev["qb_id"] == r["qb_id"])].iloc[0]
    assert row["den"] == r["attempts"] + r["sacks"]
    assert row["num"] == pytest.approx(r["pass_yards"] - r["sack_yards_lost"] + 20 * r["pass_td"] - 45 * r["interceptions"])


def test_value_lookup_matches_the_brute_force_definition(world, p2):
    ctx = ctx_of(world, p2)
    ev = qb._qb_events(ctx)
    cuts = ctx.targets["cutoff_utc"].sort_values().iloc[[10, 20, 30, 45]].reset_index(drop=True)
    ids = ["QB_KC_1", "QB_GB_2", "QB_DET_R", "QB_NOBODY"]
    got = qb.value_lookup(ctx, ids, cuts)
    for i, (who, c) in enumerate(zip(ids, cuts)):
        v, n, vn = brute_force_value(ev, who, c)
        assert got.loc[i, "value"] == pytest.approx(v, rel=1e-9, abs=1e-9)
        assert got.loc[i, "n_eff"] == pytest.approx(n, rel=1e-9, abs=1e-9)
        assert got.loc[i, "v_novice"] == pytest.approx(vn, rel=1e-9, abs=1e-9)


def test_unseen_quarterback_gets_the_novice_value_and_missing_input_gets_nan(world, p2):
    ctx = ctx_of(world, p2)
    c = pd.Series([ctx.targets["cutoff_utc"].max()] * 3)
    v = qb.value_lookup(ctx, ["QB_NOBODY", None, "QB_KC_1"], c)
    assert v.loc[0, "value"] == pytest.approx(v.loc[0, "v_novice"]) and v.loc[0, "n_eff"] == 0
    assert np.isnan(v.loc[1, "value"])                                         # no quarterback named: no number, not 0
    assert v.loc[2, "n_eff"] > 0 and v.loc[2, "value"] != v.loc[0, "value"]
    early = pd.Series([ctx.targets["cutoff_utc"].min() - 400 * DAY] * 2)
    assert qb.value_lookup(ctx, ["QB_KC_1", "QB_NOBODY"], early)["value"].isna().all()   # nothing played yet: unknown, not average


def test_strictly_before_the_cutoff_and_decay_clock_is_availability(world, p2):
    ctx = ctx_of(world, p2)
    ev = qb._qb_events(ctx)
    e = ev.iloc[40]
    at = e["stats_available_at"]
    base = qb.value_lookup(ctx, [e["qb_id"]], pd.Series([at]))["n_eff"].iloc[0]
    after = qb.value_lookup(ctx, [e["qb_id"]], pd.Series([at + pd.Timedelta(seconds=1)]))["n_eff"].iloc[0]
    assert after > base                                                        # an event is invisible AT its availability instant, visible just after
    q2 = ctx.qb_game.copy()
    q2.loc[(q2["game_id"] == e["game_id"]) & (q2["qb_id"] == e["qb_id"]), "pass_yards"] += 100.0
    ev2 = qb._qb_events(ctx_of(world, p2, qg=q2))
    assert qb.value_lookup(ctx_of(world, p2, qg=q2), [e["qb_id"]], pd.Series([at]))["value"].iloc[0] == \
        pytest.approx(qb.value_lookup(ctx, [e["qb_id"]], pd.Series([at]))["value"].iloc[0])
    assert len(ev2) == len(ev)


def test_one_good_game_is_shrunk_hard_toward_the_prior(world, p2):
    """With 300 prior dropbacks a single 30-dropback game barely moves a value."""
    ctx = ctx_of(world, p2)
    c = pd.Series([ctx.targets["cutoff_utc"].max()])
    before = qb.value_lookup(ctx, ["QB_KC_1"], c)["value"].iloc[0]
    q2 = ctx.qb_game.copy()
    q2.loc[q2["qb_id"] == "QB_KC_1", "pass_yards"] += 100.0
    after = qb.value_lookup(ctx_of(world, p2, qg=q2), ["QB_KC_1"], c)["value"].iloc[0]
    n = qb.value_lookup(ctx, ["QB_KC_1"], c)["n_eff"].iloc[0]
    assert 0 < after - before < 100.0 / (n / ((q2["qb_id"] == "QB_KC_1").sum()) + 1) * 3         # bounded: shrinkage, not a pass-through
    assert after - before < 0.5 * (100.0 * (q2["qb_id"] == "QB_KC_1").sum() / (n + qb.PRIOR_STRENGTH)) * 2.0


# ------------------------------------------------------------------ carry-forward starter and injury category
def team_game_of(ctx, team, week, season=2023):
    t = ctx.targets
    return t[(t["season"] == season) & (t["week"] == week) & ((t["home_team"] == team) | (t["away_team"] == team))].iloc[0]


def state_row(ctx, game_id, team):
    s = qb.starter_state(ctx)
    return s[(s["game_id"] == game_id) & (s["team"] == team)].iloc[0]


def test_carry_forward_starter_second_candidate_and_opener(world, p2):
    ctx = ctx_of(world, p2)
    g = team_game_of(ctx, "KC", 5)                       # KC switched to QB_KC_2 in week 4: c1 is the week-4 starter, c2 the older one
    r = state_row(ctx, g["game_id"], "KC")
    assert (r["c1"], r["c2"], r["stale"], bool(r["opener"])) == ("QB_KC_2", "QB_KC_1", 0, False)
    g3 = team_game_of(ctx, "KC", 3)
    r3 = state_row(ctx, g3["game_id"], "KC")
    assert r3["c1"] == "QB_KC_1" and pd.isna(r3["c2"])
    g1 = team_game_of(ctx, "KC", 1, season=2022)
    r1 = state_row(ctx, g1["game_id"], "KC")
    assert pd.isna(r1["c1"]) and bool(r1["opener"])         # nothing known before the first game: no starter, no default
    assert state_row(ctx, team_game_of(ctx, "KC", 1)["game_id"], "KC")["opener"]      # first game of 2023


def test_the_target_games_own_starter_is_not_reachable(world, p2):
    ctx = ctx_of(world, p2)
    q2 = ctx.qb_game.copy()
    g = team_game_of(ctx, "KC", 6)
    mask = (q2["game_id"] == g["game_id"]) & (q2["team"] == "KC") & q2["started"]
    q2.loc[mask, "qb_id"] = "QB_SOMEONE_ELSE"
    r = state_row(ctx_of(world, p2, qg=q2), g["game_id"], "KC")
    assert r["c1"] == "QB_KC_2"


def test_stale_previous_game_is_the_previous_available_starter_and_flagged(world, p2):
    cfg, dg, q = world
    mnf = dg[(dg["season"] == 2022) & (dg["week"] == 3) & (dg["kickoff_utc"].dt.tz_convert("America/New_York").dt.dayofweek == 0)].iloc[0]
    team = mnf["home_team"]
    q2 = q.copy()
    q2.loc[(q2["game_id"] == mnf["game_id"]) & (q2["team"] == team) & q2["started"], "qb_id"] = "QB_MNF_ONLY"
    wk4 = dg[(dg["season"] == 2022) & (dg["week"] == 4) & ((dg["home_team"] == team) | (dg["away_team"] == team))].iloc[0]
    early = state_row(ctx_of(world, p2, "early", qg=q2), wk4["game_id"], team)
    final = state_row(ctx_of(world, p2, "final", qg=q2), wk4["game_id"], team)
    assert early["stale"] == 1 and early["c1"] != "QB_MNF_ONLY"       # Tuesday 09:00: the Monday night game is still inside the 36 h window
    assert final["stale"] == 0 and final["c1"] == "QB_MNF_ONLY"


def injuries_for(ctx, spec, available=("game_id", "team")):
    """spec: {(game_id, team): None (no usable report) | 'missing' | [(gsis_id, report, practice), ...]}."""
    status, rows = [], []
    for g in ctx.targets.itertuples():
        for team in (g.home_team, g.away_team):
            v = spec.get((g.game_id, team), "missing")
            status.append({"game_id": g.game_id, "team": team, "availability": "available" if isinstance(v, list) else ("unavailable" if v is None else "missing")})
            if isinstance(v, list):
                for pid, rep, prac in v:
                    rows.append({"game_id": g.game_id, "team": team, "gsis_id": pid, "position_group": "QB", "report_status": rep, "practice_status": prac,
                                 "known_at": g.cutoff_utc - 3 * DAY})
    return pd.DataFrame(status), pd.DataFrame(rows, columns=["game_id", "team", "gsis_id", "position_group", "report_status", "practice_status", "known_at"])


@pytest.mark.parametrize("entry,expected", [
    ([("QB_KC_2", "OUT", "DNP")], "out_doubtful"),
    ([("QB_KC_2", "DOUBTFUL", "LIMITED")], "out_doubtful"),
    ([("QB_KC_2", "NA", "OUT")], "out_doubtful"),
    ([("QB_KC_2", "QUESTIONABLE", "LIMITED")], "questionable"),
    ([("QB_KC_2", "NA", "DNP")], "practice_flag"),
    ([("QB_KC_2", "NA", "LIMITED")], "practice_flag"),
    ([("QB_KC_2", "PROBABLE", "FULL")], "listed_ok"),
    ([("QB_OTHER", "OUT", "OUT")], "not_listed"),          # a report exists but this quarterback is not on it
    ([], "not_listed"),
    (None, "unknown"),                                      # report unavailable at the cutoff: NOT treated as healthy
    ("missing", "unknown"),
])
def test_injury_category_of_the_carry_forward_starter(world, p2, entry, expected):
    ctx0 = ctx_of(world, p2)
    g = team_game_of(ctx0, "KC", 5)
    inj = injuries_for(ctx0, {(g["game_id"], "KC"): entry})
    if entry == []:
        inj = (inj[0].assign(availability=np.where((inj[0]["game_id"] == g["game_id"]) & (inj[0]["team"] == "KC"), "available", inj[0]["availability"])), inj[1])
    r = state_row(ctx_of(world, p2, injuries=inj), g["game_id"], "KC")
    assert r["category"] == expected


def test_no_injury_input_at_all_is_unknown_everywhere(world, p2):
    assert (qb.starter_state(ctx_of(world, p2))["category"] == "unknown").all()


# ------------------------------------------------------------------ the starter model
def test_tables_are_hierarchical_shrunk_and_out_doubtful_is_structural():
    t = qb._Tables()
    for _ in range(200):
        t.add("listed_ok", False, False, True)
    for _ in range(100):
        t.add("questionable", False, False, True)
    t.add("questionable", False, False, False)
    assert t.ready
    p_ok = t.p_c1("listed_ok", False, False)
    assert 0.9 < p_ok < 1.0
    assert t.p_c1("out_doubtful", False, False) == pytest.approx(qb.OUT_DOUBTFUL_PRIOR, abs=1e-12)      # no data: the structural prior, not the league rate
    assert t.p_c1("not_listed", False, False) == pytest.approx(min(t.k / t.n, 1 - qb.P_FLOOR), abs=1e-12)   # an unseen category falls back to the league rate
    assert t.p_c1("questionable", False, False) < p_ok
    assert 0.0 < t.r() < 1.0 and t.r() == pytest.approx(0.5)


def test_probabilities_never_reach_zero_or_one_even_after_long_unbroken_runs():
    t = qb._Tables()
    for _ in range(3000):
        t.add("out_doubtful", True, True, False)
        t.add("listed_ok", False, False, True)
    assert t.p_c1("out_doubtful", True, True) == qb.P_FLOOR
    assert t.p_c1("listed_ok", False, False) == 1.0 - qb.P_FLOOR


def test_tables_learn_from_counts_not_from_the_prior():
    t = qb._Tables()
    for _ in range(400):
        t.add("out_doubtful", False, False, False)
    t.add("listed_ok", False, False, True)
    for _ in range(100):
        t.add("listed_ok", True, True, False)                 # stale openers in the "ok" category rarely start
    assert t.p_c1("out_doubtful", False, False) < qb.OUT_DOUBTFUL_PRIOR
    assert t.p_c1("listed_ok", True, True) < t.p_c1("listed_ok", False, False)


def test_starter_model_is_nan_until_completed_seasons_can_train_it_and_never_uses_its_own_season(world, p2):
    ctx = ctx_of(world, p2)
    pr = qb.starter_probabilities(ctx).merge(ctx.targets[["game_id", "season"]], on="game_id")
    assert pr.loc[pr["season"] == 2022, "p_c1"].isna().all() and (pr.loc[pr["season"] == 2022, "n_train"] == 0).all()
    s23 = pr[pr["season"] == 2023]
    assert s23["p_c1"].between(0, 1).all() and s23["r_c2"].between(0, 1).all()
    assert (s23["n_train"] < 48 + 1).all()                  # only 2022's labelled team-games (at most 48 sides) were available
    # changing 2023 starters must not move any 2023 probability, because the model of a season is fitted on earlier seasons only
    q2 = ctx.qb_game.copy()
    s = q2["season"] == 2023
    q2.loc[s & q2["started"], "qb_id"] = "SCRAMBLED"
    pr2 = qb.starter_probabilities(ctx_of(world, p2, qg=q2)).merge(ctx.targets[["game_id", "season"]], on="game_id")
    a, b = s23.set_index("game_id")["p_c1"], pr2[pr2["season"] == 2023].set_index("game_id")["p_c1"]
    assert np.allclose(a.sort_index().to_numpy(), b.sort_index().to_numpy())


def test_a_label_that_was_not_yet_known_at_the_season_start_is_refused(world, p2):
    ctx = ctx_of(world, p2)
    h = ctx.history.copy()
    late = (h["season"] == 2022) & (h["week"] == 8)          # the last games of the season only become known after the next season has started
    h.loc[late, "stats_available_at"] = ctx.targets.loc[ctx.targets["season"] == 2023, "cutoff_utc"].min() + DAY
    bad = dataclasses.replace(ctx, history=h)
    assert bad.scratch == {} and bad.scratch is not ctx.scratch        # a replaced context never shares memoised results
    with pytest.raises(LeakageError, match="not yet known"):
        qb.starter_probabilities(bad)


# ------------------------------------------------------------------ mixture and groups
def test_mixture_is_a_proper_distribution_and_the_expected_value_follows_from_it(world, p2):
    ctx = ctx_of(world, p2)
    m = qb.expected_starter_mixture(ctx)
    ok = m["p1"].notna()
    assert ok.any() and not ok.all()
    s = m[ok]
    assert np.allclose(s["p1"] + s["p2"] + s["p3"], 1.0) and (s[["p1", "p2", "p3"]] >= -1e-12).all().all()
    e = s["p1"] * s["v1"] + s["p2"] * s["v2"].fillna(0.0) + s["p3"] * s["v_novice"]
    assert np.allclose(e[s["e_value"].notna()], s.loc[s["e_value"].notna(), "e_value"])
    assert (s["var"].dropna() >= -1e-12).all()
    assert (s.loc[s["v2"].isna(), "p2"] == 0).all()                   # no second candidate: its weight is exactly zero


def test_groups_are_registered_with_model_columns_and_no_oracle_columns(world, p2):
    from nflpred.models.game_model import GROUP_FEATURES
    cat = registry.catalog()
    for name in ("qb_expected_value", "qb_uncertainty"):
        assert name in cat.index
        assert set(GROUP_FEATURES[name]) <= set(registry.get(name).columns)
        assert not any(c.startswith("oracle") for c in registry.get(name).columns)
        assert "instrument_lookahead_possible" not in registry.get(name).tags      # counts and yards, not EPA


def test_group_frames_have_the_declared_columns_and_nan_where_nothing_is_known(world, p2):
    cfg, dg, q = world
    f = pit.build_frame(pit.make_context(dg, "final", p2, cfg.asof, PHASE1_RULE, qb_game=q), ["elo", "qb_expected_value", "qb_uncertainty"])
    df = f.df.sort_values("kickoff_utc")
    assert {"qb_exp_value_diff", "qb_p_prior_home", "qb_sd_home", "qb_unc_x_elo"} <= set(df.columns)
    first = df.iloc[0]
    assert np.isnan(first["qb_exp_value_diff"]) and np.isnan(first["qb_p_prior_home"])       # first game of the data: no starter known
    s22 = df[df["season"] == 2022]
    assert s22["qb_p_prior_home"].isna().all()                                                   # no completed season to fit on: NaN, never a default rate
    late = df[(df["season"] == 2023) & (df["week"] >= 3)]
    assert late[["qb_exp_value_diff", "qb_p_prior_home", "qb_p_prior_away", "qb_sd_home", "qb_sd_away", "qb_unc_x_elo"]].notna().all().all()


def test_the_group_without_quarterback_inputs_is_an_error(world, p2):
    cfg, dg, _ = world
    with pytest.raises(ValueError, match="qb_game"):
        pit.build_frame(pit.make_context(dg, "final", p2, cfg.asof, PHASE1_RULE), ["qb_expected_value"])


def test_uncertainty_is_larger_where_the_starter_is_doubtful(world, p2):
    ctx0 = ctx_of(world, p2)
    g = team_game_of(ctx0, "KC", 7)
    base = qb.expected_starter_mixture(ctx0)
    out_inj = injuries_for(ctx0, {(g["game_id"], "KC"): [("QB_KC_2", "OUT", "DNP")]})
    ok_inj = injuries_for(ctx0, {(g["game_id"], "KC"): [("QB_KC_2", "PROBABLE", "FULL")]})
    sel = lambda m: m[(m["game_id"] == g["game_id"]) & (m["game_id"] == m["game_id"])].set_index("side")
    o = qb.expected_starter_mixture(ctx_of(world, p2, injuries=out_inj))
    k = qb.expected_starter_mixture(ctx_of(world, p2, injuries=ok_inj))
    side = "home" if g["home_team"] == "KC" else "away"
    # with the synthetic league's 48 labelled sides the 'out' category has no training data, so its structural prior (5%) applies
    assert sel(o).loc[side, "p1"] < sel(k).loc[side, "p1"] and sel(o).loc[side, "var"] != sel(k).loc[side, "var"]
    assert np.isfinite(sel(base).loc[side, "p1"])


# ------------------------------------------------------------------ leakage harness with quarterback inputs
def inj_all(ctx0):
    spec = {}
    for g in ctx0.targets.itertuples():
        for team in (g.home_team, g.away_team):
            spec[(g.game_id, team)] = [(f"QB_{team}_1", "QUESTIONABLE", "LIMITED"), (f"QB_{team}_2", "PROBABLE", "FULL")]
    return injuries_for(ctx0, spec)


@pytest.mark.parametrize("cutoff", ["early", "final"])
@pytest.mark.parametrize("which", [3, 6])
def test_qb_groups_pass_invariance_replay_and_sensitivity(world, p2, cutoff, which):
    cfg, dg, q = world
    inj = inj_all(ctx_of(world, p2, cutoff))
    groups = ["elo", "qb_expected_value", "qb_uncertainty"]
    T = dg.loc[(dg["season"] == 2023) & (dg["week"] == which), "kickoff_utc"].min()
    n = pit_check.assert_pit_invariance(dg, groups, cutoff, p2, cfg.asof, T, qb_game=q, injuries=inj)
    assert n > 5
    m = pit_check.assert_replay_invariance(dg, groups, cutoff, p2, cfg.asof, T, qb_game=q, injuries=inj)
    assert m > 5
    moved = pit_check.assert_harness_is_sensitive(dg, groups, cutoff, p2, cfg.asof, T, qb_game=q, injuries=inj)
    assert any(c.startswith("qb_exp_value") for c in moved) and any(c.startswith("qb_") and c != "qb_exp_value_diff" for c in moved)


def test_a_starter_model_that_ignores_availability_is_caught(world, p2, monkeypatch):
    """Negative control: stale-game bookkeeping off (use the newest starter regardless of availability) must be flagged."""
    cfg, dg, q = world
    real = qb.starter_state

    def cheat(ctx):
        s = real(ctx).copy()
        started = ctx.qb_game[ctx.qb_game["started"]]
        newest = started.merge(ctx.history[["game_id", "kickoff_utc"]], on="game_id").sort_values("kickoff_utc").groupby("team")["qb_id"].last()
        s["c1"] = s["team"].map(newest)                 # reads games that are not yet available (even the future)
        return s
    monkeypatch.setattr(qb, "starter_state", cheat)
    T = dg.loc[(dg["season"] == 2023) & (dg["week"] == 4), "kickoff_utc"].min()
    with pytest.raises(LeakageError):
        pit_check.assert_pit_invariance(dg, ["elo", "qb_expected_value"], "final", p2, cfg.asof, T, qb_game=q)


def test_actual_starters_are_labels_only(world, p2):
    cfg, dg, q = world
    a = labels.actual_starters(q)
    assert list(a.columns) == ["game_id", "team", "actual_qb_id"] and len(a) == 2 * len(dg)
    dup = pd.concat([q, q[q["started"]].iloc[:1].assign(qb_id="TWO")])
    with pytest.raises(ValueError):
        labels.actual_starters(dup)
    f = pit.build_frame(pit.make_context(dg, "final", p2, cfg.asof, PHASE1_RULE, qb_game=q), ["elo", "qb_expected_value", "qb_uncertainty"])
    assert not [c for c in f.df.columns if "actual" in c or c.startswith("oracle")]
