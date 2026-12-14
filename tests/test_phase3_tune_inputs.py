"""The S5 inputs on the real Phase 1 tables, checked on the WARM-UP seasons (2003-2008: residual-pool members, never scored or reported) only. Nothing here touches an
authorised window: no token is minted, the real window-use log is not written, and no outcome of 2009 or later is read into a number."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from nflpred.config import load_config
from nflpred.data.settings import load_data_cfg
from nflpred.evaluation import phase3_splits as S
from nflpred.evaluation import phase3_suite as P
from nflpred.features import points_baselines as PB
from nflpred.features import team_points as TP
from nflpred.features.config import load_phase2_config
from nflpred.features.pit import to_ns
from nflpred.phase3_config import load_phase3_config

REAL = load_data_cfg(load_config())
needs_data = pytest.mark.skipif(not (REAL.core_dir / "dim_game.csv.gz").exists(), reason="Phase 1 data not built")
pytestmark = [needs_data, pytest.mark.data]
WARM = list(range(2003, 2009))


@pytest.fixture(scope="module")
def setup():
    cfg, p2, p3 = load_config(), load_phase2_config(), load_phase3_config()
    return cfg, p2, p3, P.load_tune_inputs(cfg, p2, p3)


def test_the_study_inputs_are_cut_at_the_tune_windows_last_season(setup):
    cfg, p2, p3, inp = setup
    assert inp.last_season == 2015
    assert int(inp.dim_game["season"].max()) == 2015 and int(inp.frame["season"].max()) == 2015 and int(inp.ctx.history["season"].max()) == 2015
    assert int(inp.targets["season"].min()) == 2003 and int(inp.targets["season"].max()) == 2015
    assert set(inp.ctx.history["game_id"]) <= set(inp.avail_ns.index) and inp.avail_ns.notna().all()


def test_inputs_that_reach_past_the_tune_window_are_refused_before_anything_is_authorised(setup, tmp_path):
    from test_phase3_splits import Env
    cfg, p2, p3, inp = setup
    env = Env(tmp_path, git=False)
    wide = dataclasses.replace(inp, last_season=2021)
    with pytest.raises(S.Phase3ScopeError, match="beyond the tune window"):
        P.run_tune_study(env.cfg, env.p2, env.p3, inputs=wide)
    assert not env.log_path.exists()                                                  # refused before the authorisation line, so nothing was used
    later = dataclasses.replace(inp, frame=pd.concat([inp.frame, inp.frame.iloc[:1].assign(season=2016)], ignore_index=True))
    with pytest.raises(S.Phase3ScopeError, match="beyond the tune window"):
        P.run_tune_study(env.cfg, env.p2, env.p3, inputs=later)
    assert not env.log_path.exists()


def test_every_warmup_forecast_is_measured_to_use_only_results_available_before_its_cutoff(setup):
    cfg, p2, p3, inp = setup
    t = inp.targets[inp.targets["season"].isin(WARM)].reset_index(drop=True)
    cut = pd.Series(to_ns(t["cutoff_utc"]), index=t["game_id"].to_numpy())
    # B0: the latest availability among the training seasons' results, recomputed independently
    w = P.b0_margin_walk(inp.frame, WARM, avail_ns=inp.avail_ns)
    season_of = inp.ctx.history.set_index("game_id")["season"].astype(int)
    for s, g in w.groupby("season"):
        prior = inp.frame.loc[inp.frame["season"] < s, "game_id"]
        assert int(g["train_max_known_ns"].iloc[0]) == int(inp.avail_ns.loc[prior].max())
        assert (g["train_max_known_ns"].to_numpy() < cut.loc[g["game_id"]].to_numpy()).all()
        assert (season_of.loc[prior] < s).all()
    # T1 (three of the 24 grid configurations) and the baselines
    specs = P.t1_grid_specs(p3)
    obs = TP.points_observations(inp.ctx, inp.tidx)
    for sp in (specs[0], specs[11], specs[-1]):
        tab = TP.expected_points_table(obs, sp, t, inp.tidx)
        known = tab["fit_max_avail_ns"]
        assert known.notna().all() and (known.to_numpy() < cut.loc[tab.index].to_numpy()).all()
    bl = PB.baseline_table(inp.ctx, t)
    assert bl["fit_max_avail_ns"].notna().all() and (bl["fit_max_avail_ns"].to_numpy() < cut.loc[bl.index].to_numpy()).all()
    # a residual table built from them is accepted, and moving every cutoff back by more than the off-season turns it into an in-sample refusal
    d = t[["game_id", "season", "week"]].merge(w[["game_id", "mu_m", "m", "t", "train_max_known_ns"]], on="game_id")
    tab = TP.expected_points_table(obs, specs[0], t, inp.tidx).reindex(d["game_id"])
    d["mu_t"] = tab["total"].to_numpy()
    d["train_max_known_ns"] = np.maximum(d["train_max_known_ns"].to_numpy(dtype=float), tab["fit_max_avail_ns"].to_numpy()).astype("int64")
    d["cutoff_ns"] = cut.loc[d["game_id"]].to_numpy()
    d["origin"] = S.POOL
    S.ResidualTable(d)
    d2 = d.assign(cutoff_ns=d["cutoff_ns"] - 400 * 86_400_000_000_000)
    with pytest.raises(S.Phase3ScopeError, match="in-sample"):
        S.ResidualTable(d2)


def test_a_permuted_history_keeps_the_schedule_and_availability_but_removes_the_information(setup):
    """Warm-up seasons only. Real: T1's margin beats the constant on 2005-2008. Permuted: the same machinery, rebuilt from permuted results, shows no skill."""
    cfg, p2, p3, inp = setup
    ctx2 = P.permuted_context(inp.ctx, seed=P.SEED + 3000)
    h1, h2 = inp.ctx.history, ctx2.history
    for c in ("game_id", "season", "home_team", "away_team", "kickoff_utc", "score_available_at"):
        assert h1[c].equals(h2[c])
    for s in (2005, 2006):
        a, b = h1[h1["season"] == s], h2[h2["season"] == s]
        assert sorted(zip(a["home_score"], a["away_score"])) == sorted(zip(b["home_score"], b["away_score"]))
    spec = P.t1_grid_specs(p3)[11]
    t = inp.targets[inp.targets["season"].isin([2005, 2006, 2007, 2008])].reset_index(drop=True)

    def margin_gain(ctx):
        obs = TP.points_observations(ctx, inp.tidx)
        pred = TP.expected_points_table(obs, spec, t, inp.tidx)["margin"].to_numpy()
        h = ctx.history.set_index("game_id").loc[t["game_id"]]
        y = (h["home_score"] - h["away_score"]).to_numpy(dtype=float)
        const = PB.baseline_table(ctx, t)["Bm0"].to_numpy()
        return float(np.mean((y - const) ** 2 - (y - pred) ** 2))
    real = margin_gain(inp.ctx)
    perm = [margin_gain(P.permuted_context(inp.ctx, seed=P.SEED + 3000 + k)) for k in range(3)]
    assert real > 5.0 and max(perm) < 1.0 and np.mean(perm) < real / 5                # the information is gone: the rebuilt machinery gains (almost) nothing
