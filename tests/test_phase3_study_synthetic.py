"""The S5 driver end to end on a SYNTHETIC league: the real 1999-2015 schedule skeleton (early weeks only, so it runs in about a minute) with scores drawn from planted
team strengths. No real outcome is read or scored: the real scores are replaced before anything is built, and the temporary root has its own log, report and variants files.
Pins the driver's wiring (which heads feed the residual table, the total-head rule, the market pairing, the placebos, the report) that unit tests of the pieces cannot."""
import json
import math

import numpy as np
import pandas as pd
import pytest

from nflpred.config import load_config
from nflpred.data.settings import load_data_cfg
from nflpred.evaluation import market as MK
from nflpred.evaluation import phase3_report as R
from nflpred.evaluation import phase3_splits as S
from nflpred.evaluation import phase3_suite as P
from nflpred.features import points_baselines as PB
from nflpred.features import team_points as TP
from nflpred.features.pit import to_ns

REAL = load_data_cfg(load_config())
needs_data = pytest.mark.skipif(not (REAL.core_dir / "dim_game.csv.gz").exists(), reason="Phase 1 data not built")
pytestmark = [needs_data]


def synthetic_league(dim: pd.DataFrame, seed: int = 11) -> pd.DataFrame:
    """Planted team offence and defence strengths with season-to-season drift; the scores replace the real ones entirely."""
    rng = np.random.default_rng(seed)
    teams = sorted(set(dim["home_team"]) | set(dim["away_team"]))
    seasons = sorted(dim["season"].astype(int).unique())
    off = {t: rng.normal(0, 2.5) for t in teams}
    de = {t: rng.normal(0, 2.5) for t in teams}
    strength = {}
    for s in seasons:
        for t in teams:
            off[t] = 0.7 * off[t] + rng.normal(0, 1.5)
            de[t] = 0.7 * de[t] + rng.normal(0, 1.5)
        strength[s] = (dict(off), dict(de))
    syn = dim.copy().reset_index(drop=True)
    neutral = syn["neutral_site"].fillna(False).astype(bool).to_numpy()
    o_h = np.array([strength[int(s)][0][h] for s, h in zip(syn["season"], syn["home_team"])])
    o_a = np.array([strength[int(s)][0][a] for s, a in zip(syn["season"], syn["away_team"])])
    d_h = np.array([strength[int(s)][1][h] for s, h in zip(syn["season"], syn["home_team"])])
    d_a = np.array([strength[int(s)][1][a] for s, a in zip(syn["season"], syn["away_team"])])
    edge = np.where(neutral, 0.0, 1.2)
    syn["home_score"] = pd.array(np.clip(np.rint(rng.normal(22.0 + edge + o_h - d_a, 9.5)), 0, None).astype(int), dtype="Int64")
    syn["away_score"] = pd.array(np.clip(np.rint(rng.normal(22.0 - edge + o_a - d_h, 9.5)), 0, None).astype(int), dtype="Int64")
    syn["overtime"] = False
    return syn


def run_study(tmp, *, max_week: int, n_placebo: int, force_baseline: bool = False):
    from test_phase3_splits import Env
    from nflpred.evaluation import rating_study as RS
    dim, tg = RS.load_inputs(load_config())
    dim = dim[(dim["season"].astype("int64") <= 2015) & (dim["week"].astype(int) <= max_week)].reset_index(drop=True)
    syn = synthetic_league(dim)
    env = Env(tmp, git=False)
    (env.root / "data").symlink_to(load_config().paths.root / "data")
    inp = P.load_tune_inputs(env.cfg, env.p2, env.p3, dim_game=syn, team_game=tg.iloc[:0])
    real_rule = P.total_head_rule
    if force_baseline:
        def forced(gain, need):
            gate, _ = real_rule(gain, need)
            return {**gate, "met": False}, False
        P.total_head_rule = forced
    try:
        res = P.run_tune_study(env.cfg, env.p2, env.p3, inputs=inp, n_placebo=n_placebo, n_placebo_total=n_placebo, draws=2000, n_boot=100)
    finally:
        P.total_head_rule = real_rule
    return env, inp, res


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    return run_study(tmp_path_factory.mktemp("synth"), max_week=9, n_placebo=3)


@pytest.fixture(scope="module")
def study_baseline_head(tmp_path_factory):
    """The same study with the total head FORCED to the best baseline, so the other branch of the wiring is exercised."""
    return run_study(tmp_path_factory.mktemp("synth_base"), max_week=4, n_placebo=1, force_baseline=True)


def oracle_market(per_game: pd.DataFrame) -> pd.DataFrame:
    """A market that knows every outcome: the spread is the margin, the total line is the total, and the winner is priced at 0.9."""
    ml = np.where(per_game["margin"].to_numpy() > 0, -900.0, 900.0)
    return pd.DataFrame({"game_id": per_game["game_id"].to_numpy(), "season": per_game["season"].to_numpy(), "week": per_game["week"].to_numpy(),
                         "spread_line": per_game["margin"].to_numpy(dtype=float), "total_line": per_game["total"].to_numpy(dtype=float), "home_moneyline": ml, "away_moneyline": -ml})


def independent_b0_known(inp, seasons: pd.Series) -> pd.Series:
    """The latest availability time of any result B0 could have been fitted on for a game of each season: every game of an earlier season."""
    fr = inp.frame
    by_season = {s: int(inp.avail_ns.loc[fr.loc[fr["season"] < s, "game_id"]].max()) for s in sorted(set(seasons))}
    return seasons.map(by_season)


def test_the_study_logs_its_authorisations_and_never_leaves_the_tune_window(study):
    env, inp, res = study
    log = S.read_log(env.log_path)
    assert [e.get("window") for e in log if e["event"] == "authorised"] == ["tune", "warmup_pool"]
    assert res["tune_seasons"] == list(range(2009, 2016)) and res["pool_seasons"] == list(range(2003, 2009)) and res["last_season_loaded"] == 2015
    assert res["b0_walk_matches_phase2"] is True
    assert int(inp.frame["season"].max()) == 2015 and int(inp.targets["season"].max()) == 2015


def test_the_win_probabilities_carry_their_own_game_ids_and_the_market_pairing_is_correct(study, monkeypatch):
    """The first review found the report pairing the study's (sorted) probabilities with the targets-ordered game ids: 63% of games carried another game's probability."""
    env, inp, res = study
    wp = res["distribution"]["win_probability"]["gaussian"]
    base = res["distribution"]["base"]
    pg = res["per_game"]
    assert (wp["game_id"] == base["game_id"].to_numpy()).all()
    assert not (pg["game_id"].to_numpy() == base["game_id"].to_numpy()).all()                  # the two orders really differ, so the pairing must go through game_id
    truth = pg.set_index("game_id").loc[base["game_id"]]
    assert (wp["y"] == (truth["margin"].to_numpy() > 0).astype(float)).all()                    # y belongs to the game it is labelled with
    assert (wp["non_tie"] == (truth["margin"].to_numpy() != 0)).all()
    monkeypatch.setattr(MK, "load_market", lambda cfg, scored, **kw: oracle_market(pg))
    mk = R.market_benchmark(env.cfg, None, pg, wp, n_boot=50, level=0.95)
    assert mk["win_probability"]["n"] == int((pg["margin"] != 0).sum())
    assert mk["win_probability"]["logloss_market_devigged"] == pytest.approx(-math.log(0.9), abs=1e-6)       # the oracle's own log loss, whatever the row order
    for k in ("margin", "total", "home", "away"):
        assert mk[k]["rmse_market"] == pytest.approx(0.0, abs=1e-9)
    assert mk["n_games_with_lines"] == len(pg)


def test_a_wrongly_ordered_probability_vector_would_have_been_caught(study, monkeypatch):
    """Self-check of the test above: pairing p and y with the OTHER order's ids (the original bug) gives the oracle a visibly worse log loss."""
    env, inp, res = study
    wp = dict(res["distribution"]["win_probability"]["gaussian"])
    pg = res["per_game"]
    wp["game_id"] = pg["game_id"].to_numpy()                                                    # the bug: ids in per_game's order, p and y in the study's order
    monkeypatch.setattr(MK, "load_market", lambda cfg, scored, **kw: oracle_market(pg))
    mk = R.market_benchmark(env.cfg, None, pg, wp, n_boot=50, level=0.95)
    assert abs(mk["win_probability"]["logloss_market_devigged"] + math.log(0.9)) > 0.05


def test_the_residual_table_known_times_are_the_latest_of_the_heads_that_feed_the_forecast(study):
    """`train_max_known_ns` of every row is max(B0's, the selected total head's), recomputed here from the data and not from the study's own columns."""
    env, inp, res = study
    assert res["t2_gate"]["t1_beats_best_baseline_point_estimate"] and res["total_head"].startswith("T1(")      # the planted team effects: T1 wins and is the total head
    tab = res["residual_table"].df.reset_index(drop=True)
    targets = inp.targets.set_index("game_id").loc[tab["game_id"]]
    cut = to_ns(targets["cutoff_utc"])
    a = np.sort(inp.avail_ns.to_numpy())
    idx = np.searchsorted(a, cut, side="left")                                                   # T1 fits every result available before the cutoff; the latest is the largest
    t1_known = a[idx - 1].astype(float)
    b0_known = independent_b0_known(inp, tab["season"]).to_numpy(dtype=float)
    got = tab["train_max_known_ns"].to_numpy(dtype=float)
    assert np.allclose(got, np.maximum(b0_known, t1_known), rtol=0, atol=600)                    # 256 ns float64 grid at this magnitude, rounded up
    base_known = PB.baseline_table(inp.ctx, inp.targets).loc[tab["game_id"], "fit_max_avail_ns"].to_numpy()
    assert (np.abs(np.maximum(b0_known, base_known) - got) > 600).mean() > 0.1                   # sensitivity: the baselines' head would give other numbers on many rows


def test_the_t1_and_baseline_measured_availability_equal_an_independent_recomputation(study):
    """The first review's mutants (`.max()` -> `.min()`, first observation) survived: pin both heads' `fit_max_avail_ns` to the definition, on warm-up AND tune targets."""
    env, inp, res = study
    tg = inp.targets.reset_index(drop=True)
    cut = to_ns(tg["cutoff_utc"])
    a = np.sort(inp.avail_ns.to_numpy())
    idx = np.searchsorted(a, cut, side="left")
    want_t1 = np.where(idx > 0, a[np.maximum(idx - 1, 0)], np.nan).astype(float)
    obs = TP.points_observations(inp.ctx, inp.tidx)
    specs = P.t1_grid_specs(env.p3)
    for sp in (specs[0], specs[len(specs) // 2], specs[-1]):                                    # different half-lives and carries
        got = TP.expected_points_table(obs, sp, tg, inp.tidx).reindex(tg["game_id"])["fit_max_avail_ns"].to_numpy()
        ok = np.isfinite(want_t1) & np.isfinite(got)
        assert ok.mean() > 0.95
        assert np.all(np.abs(got[ok] - want_t1[ok]) <= 512), P.spec_key(sp)
    # baselines: the latest result of any EARLIER season, or of either team's own games of this season before the cutoff
    h = inp.ctx.history[["game_id", "season", "home_team", "away_team"]].copy()
    h["avail"] = inp.avail_ns.loc[h["game_id"]].to_numpy()
    bl = PB.baseline_table(inp.ctx, tg)["fit_max_avail_ns"].to_numpy()
    checked = 0
    for i in range(0, len(tg), 11):
        r = tg.iloc[i]
        teams = [r["home_team"], r["away_team"]]
        prior = h.loc[h["season"] < r["season"], "avail"].max()
        mine = h[(h["season"] == r["season"]) & (h["home_team"].isin(teams) | h["away_team"].isin(teams)) & (h["avail"] < cut[i])]["avail"]
        want = max(prior, mine.max() if len(mine) else -np.inf) if np.isfinite(prior) else np.nan
        if np.isfinite(want) and np.isfinite(bl[i]):
            assert abs(bl[i] - want) <= 512, (i, r["game_id"])
            checked += 1
    assert checked > 100


def test_the_baseline_head_branch_feeds_the_residual_table_the_baselines_known_times(study_baseline_head):
    env, inp, res = study_baseline_head
    assert res["total_head"] in ("Bt0", "Bt1", "Bt2") and res["t2_gate"]["met"] is False
    tab = res["residual_table"].df.reset_index(drop=True)
    bl = PB.baseline_table(inp.ctx, inp.targets).loc[tab["game_id"]]
    b0_known = independent_b0_known(inp, tab["season"]).to_numpy(dtype=float)
    assert np.allclose(tab["train_max_known_ns"].to_numpy(dtype=float), np.maximum(b0_known, bl["fit_max_avail_ns"].to_numpy()), rtol=0, atol=600)
    assert np.allclose(tab["mu_t"].to_numpy(), bl[res["total_head"]].to_numpy())                 # and the forecast itself is that baseline


def test_the_total_head_rule_and_the_t2_gate_cover_both_branches():
    win = {"rmse_cand": 13.0, "rmse_base": 13.5, "season_share_improved": 0.8}
    gate, use = P.total_head_rule(win, 0.7)
    assert use and gate["met"] and gate["t1_beats_best_baseline_point_estimate"]
    gate, use = P.total_head_rule({**win, "season_share_improved": 0.5}, 0.7)
    assert use and not gate["met"]                                                              # T1 is the total head (point estimate), but the T2 gate needs the seasons
    gate, use = P.total_head_rule({**win, "rmse_cand": 13.6}, 0.7)
    assert not use and not gate["met"]                                                          # the baseline stays the total mean
    gate, use = P.total_head_rule({**win, "rmse_cand": 13.5}, 0.7)
    assert not use                                                                              # a tie is not "below"
    gate, use = P.total_head_rule({**win, "season_share_improved": 0.7}, 0.7)
    assert use and gate["met"]                                                                  # exactly the required share is enough


def test_a_nan_or_infinite_availability_time_is_refused_not_wrapped_around():
    ok = P._known_ns([1.0e18, 2.0e18], "x")
    assert ok.dtype == np.int64 and (ok >= np.array([10**18, 2 * 10**18])).all()               # never below the true value
    for bad in ([1.0e18, np.nan], [np.inf], [-np.inf]):
        with pytest.raises(S.Phase3ScopeError):
            P._known_ns(bad, "x")


def test_the_margin_placebo_has_power_and_the_totals_placebos_are_wired_to_permuted_history(study):
    """Margin: B0 has planted skill and loses it on permuted labels. Totals: the placebo null is NOT zero (a strongly shrunk T1 beats a baseline that carries team
    noise even on shuffled results, found by this very test), so both totals placebos (components fixed, and configuration and baseline RE-SELECTED) are pinned by
    independent recomputation from the permuted history, not by a sign."""
    env, inp, res = study
    pl = res["placebo"]
    m, t = pl["margin_B0_vs_Bm0"], pl["total_T1_vs_best_baseline"]
    assert m["n"] == 3 and t["n"] == 3 and pl["n_total"] == 3
    assert m["real_mse_gain"] > 1.0 and m["placebo_max"] < 0.5 * m["real_mse_gain"] and m["share_placebo_ge_real"] == 0.0
    assert m["real_mse_gain"] == pytest.approx(res["margin_B0_vs_Bm0"]["mse_gain"]) and t["real_mse_gain"] == pytest.approx(res["total_t1_vs_best_baseline"]["mse_gain"])
    assert m["placebo_max"] > m["placebo_mean"] and t["placebo_max"] > t["placebo_mean"]                         # the permutations differ from one another (a constant seed would make them equal)
    # the totals placebos, recomputed here from the definition: permute the history's result pairs within season, rebuild EVERY head and the outcomes from it
    from nflpred.evaluation import phase3_placebo as PL
    tune = res["tune_seasons"]
    specs = P.t1_grid_specs(env.p3)
    win_key, best_b = res["t1_winner"]["key"], res["best_total_baseline"]
    tt = inp.targets[inp.targets["season"].isin(tune)].reset_index(drop=True)
    sea = tt["season"].to_numpy()
    fixed = {b: [] for b in ("Bt0", "Bt1", "Bt2")}
    resel, resel_base, resel_gate, fixed_gate = [], [], [], []
    for k in range(3):
        seed = P.SEED + 2000 + k
        h = inp.ctx.history.copy()
        perm = PL.permute_score_pairs(h[["game_id", "season", "home_score", "away_score"]], seed=seed)
        assert (perm["total"].to_numpy() != (h["home_score"] + h["away_score"]).to_numpy()).mean() > 0.9           # the results really moved
        assert (perm.groupby("season")["total"].sum().to_numpy() == (h["home_score"] + h["away_score"]).groupby(h["season"]).sum().to_numpy()).all()  # within season
        ctx = P.permuted_context(inp.ctx, seed)
        assert (ctx.history["score_available_at"].to_numpy() == inp.ctx.history["score_available_at"].to_numpy()).all()                       # times stay with the game slots
        obs = TP.points_observations(ctx, inp.tidx)
        y = perm.set_index("game_id").loc[tt["game_id"], "total"].to_numpy(dtype=float)
        bl = PB.baseline_table(ctx, tt)
        cfg = {P.spec_key(sp): TP.expected_points_table(obs, sp, tt, inp.tidx)["total"].to_numpy() for sp in specs}
        cfg_mse = {kk: float(np.mean((y - v) ** 2)) for kk, v in cfg.items()}
        base_mse = {b: float(np.mean((y - bl[b].to_numpy()) ** 2)) for b in fixed}
        for b in fixed:
            fixed[b].append(base_mse[b] - cfg_mse[win_key])
        assert P.totals_placebo_gain(inp, tune, next(sp for sp in specs if P.spec_key(sp) == win_key), best_b, seed) == pytest.approx(base_mse[best_b] - cfg_mse[win_key], rel=1e-9, abs=1e-9)
        rk, rb = min(cfg_mse, key=cfg_mse.get), min(base_mse, key=base_mse.get)
        resel.append(base_mse[rb] - cfg_mse[rk])
        resel_base.append(rb)

        def passes(cand, bs):
            diff = (y - bs) ** 2 - (y - cand) ** 2
            return bool(diff.mean() > 0 and np.mean([diff[sea == s].mean() > 0 for s in tune]) >= 0.7)
        fixed_gate.append(passes(cfg[win_key], bl[best_b].to_numpy()))
        resel_gate.append(passes(cfg[rk], bl[rb].to_numpy()))
    assert len(set(np.round(fixed[best_b], 6))) == 3 and len(set(np.round(resel, 6))) == 3                      # a different permutation each time
    assert t["placebo_mean"] == pytest.approx(np.mean(fixed[best_b])) and t["placebo_max"] == pytest.approx(max(fixed[best_b])) and t["real_mse_gain"] != pytest.approx(t["placebo_mean"])
    assert t["gate_pass_share"] == pytest.approx(np.mean(fixed_gate))
    for b in ("Bt0", "Bt1", "Bt2"):
        if b != best_b:
            o = pl[f"total_T1_vs_{b}"]
            assert o["placebo_mean"] == pytest.approx(np.mean(fixed[b])) and o["real_mse_gain"] == pytest.approx(res["total_t1_vs_baselines"][b]["mse_gain"])
    rs = pl["total_reselect"]
    assert rs["placebo_mean"] == pytest.approx(np.mean(resel)) and rs["placebo_max"] == pytest.approx(max(resel)) and rs["gate_pass_share"] == pytest.approx(np.mean(resel_gate))
    assert rs["best_baseline_counts"] == {b: resel_base.count(b) for b in set(resel_base)}
    assert rs["real_mse_gain"] == pytest.approx(res["total_baselines"][best_b]["rmse"] ** 2 - res["t1_winner"]["rmse"] ** 2)


def test_the_placebo_study_does_not_depend_on_the_number_of_workers(study):
    env, inp, res = study
    specs = P.t1_grid_specs(env.p3)
    kw = dict(real_margin_gain=1.0, real_total_gains={"Bt0": 0.5, "Bt1": 0.5, "Bt2": 0.5}, real_reselect=0.5, need=0.7, n_margin=1, n_total=3)
    one = P.placebo_study(inp, res["per_game"], res["tune_seasons"], specs, res["t1_winner"]["key"], res["best_total_baseline"], workers=1, **kw)
    two = P.placebo_study(inp, res["per_game"], res["tune_seasons"], specs, res["t1_winner"]["key"], res["best_total_baseline"], workers=2, **kw)

    def flat(o, pre=""):
        out = {}
        for k, v in o.items():
            out.update(flat(v, f"{pre}{k}.") if isinstance(v, dict) else {f"{pre}{k}": v})
        return out
    a, b = flat(one), flat(two)
    assert a.keys() == b.keys()
    for k in a:
        if isinstance(a[k], float):
            assert a[k] == pytest.approx(b[k], rel=1e-9, abs=1e-9), k
        else:
            assert a[k] == b[k], k
    assert P._WORK == {}                                                                                      # the worker inputs are not left behind
    assert one["total_reselect"]["n"] == 3


def test_permuting_the_history_does_not_touch_the_real_context(study):
    env, inp, res = study
    before = inp.ctx.history[["home_score", "away_score"]].copy()
    P.permuted_context(inp.ctx, 5)
    assert inp.ctx.history[["home_score", "away_score"]].equals(before)


def test_equal_terms_comparison_agrees_with_the_joint_study_and_the_baseline_joint_is_paired(study, study_baseline_head):
    env, inp, res = study
    et = res["equal_terms"]
    assert len(et) == 5
    keys = list(et)
    margin, total_head, total_t1 = et[keys[0]], et[keys[1]], et[keys[2]]
    summ = res["distribution"]["summary"]
    for fam in ("gaussian", "empirical"):
        # two code paths for the same law: the joint distribution's margin and total CRPS and the pooled single-head CRPS
        assert margin[fam]["loss_candidate"] == pytest.approx(summ[fam]["crps_margin"], rel=1e-9)
        assert total_head[fam]["loss_candidate"] == pytest.approx(summ[fam]["crps_total"], rel=1e-9)
        assert total_head[fam]["mean_gain"] == pytest.approx(total_t1[fam]["mean_gain"])                  # T1 is the total head here, so the two comparisons are one
        assert margin[fam]["mean_gain"] > 0 and margin[fam]["season_share_improved"] > 0.5               # the planted margin skill shows in the distribution too
    bj = res["baseline_joint"]
    assert bj["mu_m"] == "Bm0" and bj["mu_t"] == res["best_total_baseline"]
    for fam, v in bj["energy_gain_joint_model_vs_baseline"].items():
        assert v["n"] == res["distribution"]["n"] and np.isfinite(v["mean_gain"]) and v["loss_baseline"] > v["loss_candidate"]
    for fam in res["distribution"]["pit"]:
        for w, v in res["distribution"]["pit"][fam].items():
            assert len(v["hist"]) == 10 and sum(v["hist"]) == pytest.approx(1.0) and v["n"] == res["distribution"]["n"], (fam, w)
    # the other branch: the joint model's total head IS the baseline, so the head-vs-baseline gain is exactly zero while the T1 winner's is not reported as zero
    env2, inp2, res2 = study_baseline_head
    k2 = list(res2["equal_terms"])
    assert all(res2["equal_terms"][k2[1]][f]["mean_gain"] == 0.0 for f in ("gaussian", "empirical"))


def test_the_report_renders_from_the_study_and_the_outputs_are_written(study, monkeypatch):
    env, inp, res = study
    pg = res["per_game"]
    monkeypatch.setattr(MK, "load_market", lambda cfg, scored, **kw: oracle_market(pg))
    mk = R.market_benchmark(env.cfg, None, pg, res["distribution"]["win_probability"]["gaussian"], n_boot=50, level=0.95)
    meta = {"git_commit": None, "git_dirty": None, "config_hash": env.p3.hash(), "variants_total": 120, "caveats": R.CAVEATS, "temperature_band": (0.9, 1.1), "g3_cleared": False}
    md = R.render_tune_report(res, mk, meta)
    for h in ("## 1. Margin", "## 2. Total", "## 3. Home and away", "## 4. Joint predictive distribution", "## 5. Win probability", "## 6. Market", "## 7. Shuffled-outcome placebos", "## 10.", "### PIT histograms", "### Against the baselines on equal terms", "### 2a.", "### 2b.", "RE-SELECTED"):
        assert h in md
    assert "g3_cleared` is `False`" in md and "Sign convention" in md
    assert "**Home**:\n\n|" in md and "**Away**:\n\n|" in md                                      # the heading must not be glued onto the table header
    assert "reference distributions and leak checks, not significance tests" in md and "J3 gate is weak evidence" in md and "j3_pass_rate.py" in md
    assert "matches the SELECTION PROCEDURE" in md and "NO team signal" in md and "chosen on OTHER seasons' errors" in md
    assert "coin flip" not in md and "J3 gate carries almost no information" not in md
    assert "met by the letter of the rule" in md or "T2 gate was not met" in md or "NOT MET" in md
    assert "few hundredths" not in md and "explained by regularisation alone, never by team information" not in md      # the first version's overstatements are gone
    assert "non-flat at 5%" in md and "Grid flatness" in md and "leave-one-season-out" in md and "forward-chained" in md
    meta["results_run_id"], meta["rendered_by_commit"] = "abc123def456", "0" * 40
    md = R.render_tune_report(res, mk, meta)
    out = R.write_outputs(env.cfg, res, md, mk, "synthetic_check", meta)
    # the render-only path reproduces the report from the saved numbers alone, table order included (no scoring, no authorisation)
    n_log = len(S.read_log(env.log_path))
    assert R.render_saved(env.cfg, "synthetic_check", rendered_by_commit="0" * 40) == out and (out / "tune_report.md").read_text() == md
    assert len(S.read_log(env.log_path)) == n_log
    for f in ("tune_report.md", "tune_results.json", "tune_per_game.csv.gz"):
        assert (out / f).exists() and (out / f).stat().st_size > 100
    j = json.loads((out / "tune_results.json").read_text())
    assert "game_id" not in j["results"]["distribution"]["win_probability"]["gaussian"] and j["market"]["win_probability"]["n"] > 0


def test_run_and_write_runs_the_whole_pipeline_on_the_supplied_inputs(study, tmp_path, monkeypatch):
    """`run_and_write` (variants log, report, outputs, completion record) on the tune inputs of the synthetic league, in a fresh throwaway root."""
    from test_phase3_splits import Env
    env0, inp, _ = study
    env = Env(tmp_path, git=False)
    (env.root / "data").symlink_to(load_config().paths.root / "data")
    held = {}
    real_study = P.run_tune_study

    def capture(*a, **k):
        r = real_study(*a, **k)
        held["pg"] = r["per_game"]
        return r

    def fake_market(cfg, scored, **kw):
        held["market_read"] = True
        return oracle_market(held["pg"])
    monkeypatch.setattr(P, "run_tune_study", capture)
    monkeypatch.setattr(MK, "load_market", fake_market)
    res = R.run_and_write(env.cfg, env.p2, env.p3, n_placebo=1, n_placebo_total=1, draws=2000, n_boot=100, out_name="s5_check", inputs=inp)
    assert held["market_read"] and (res["report_dir"] / "tune_report.md").exists()
    log = S.read_log(env.log_path)
    assert [e["event"] for e in log if e["event"] in ("authorised", "completed")] == ["authorised", "authorised", "completed"]
    lines = [ln for ln in (env.root / "experiments" / "phase3" / "variants_log.jsonl").read_text().splitlines() if ln.strip()]
    assert len(lines) == 1 and json.loads(lines[0])["n_variants"] == 34
    total_after_first = P.total_variants(env.cfg)
    # a RE-RUN of the same study scores the same variants: it is logged (so the re-run is on record) but adds none, and the report says so
    res2 = R.run_and_write(env.cfg, env.p2, env.p3, n_placebo=1, n_placebo_total=1, draws=2000, n_boot=100, out_name="s5_check", inputs=inp)
    lines = [ln for ln in (env.root / "experiments" / "phase3" / "variants_log.jsonl").read_text().splitlines() if ln.strip()]
    assert len(lines) == 2 and json.loads(lines[1])["n_variants"] == 0 and json.loads(lines[1])["cumulative_before"] == total_after_first
    assert "RE-RUN" in json.loads(lines[1])["note"] and P.total_variants(env.cfg) == total_after_first
    saved = json.loads((res2["report_dir"] / "tune_results.json").read_text())["meta"]
    assert saved["variants_rerun"] is True and saved["variants_total"] == total_after_first and saved["results_run_id"] == res2["run_id"] != res["run_id"]
    log = S.read_log(env.log_path)
    assert [e["event"] for e in log if e["event"] in ("authorised", "completed")] == ["authorised", "authorised", "completed"] * 2
