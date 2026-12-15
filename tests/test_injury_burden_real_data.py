"""R2 injury_burden on the real Phase 1 tables (review rev7, SHOULD-FIX 4): the group builds on the real `injuries_asof` output (whose rows
carry their own `cutoff_utc`), has the coverage the pre-registration assumes, and passes the point-in-time harness, including a check with
every cutoff moved 54 hours earlier so that real rows fall between the moved and the real cutoff. Feature-building only: no labels, no
model, no window."""
import numpy as np
import pandas as pd
import pytest

from nflpred.config import load_config
from nflpred.data.pregame import PregameData
from nflpred.data.settings import load_data_cfg
from nflpred.features import pit, pit_check
from nflpred.features.availability import PHASE1_RULE
from nflpred.features.config import load_phase2_config
from nflpred.features.injury_burden import COLUMNS, injury_burden

REAL = load_data_cfg(load_config())
needs_data = pytest.mark.skipif(not (REAL.core_dir / "dim_game.csv.gz").exists(), reason="Phase 1 data not built")
pytestmark = [needs_data, pytest.mark.data]


@pytest.fixture(scope="module")
def p2():
    return load_phase2_config()


@pytest.fixture(scope="module")
def dim_game(cfg):
    return PregameData(cfg, REAL).table("dim_game")


@pytest.fixture(scope="module")
def inj_final(cfg):
    from nflpred.evaluation import qb_study
    return qb_study.load_qb_inputs(cfg)[1]["final"]


def _through(dim_game, inj, last):
    dg = dim_game[dim_game["season"].astype("int64") <= last]
    keep = dg["game_id"]
    return dg, (inj[0][inj[0]["game_id"].isin(keep)], inj[1][inj[1]["game_id"].isin(keep)])


def _same(a, b):
    return np.array_equal(a[list(COLUMNS)].to_numpy(float), b[list(COLUMNS)].to_numpy(float), equal_nan=True)


def test_real_rows_carry_their_own_cutoff_and_the_group_builds_with_the_registered_coverage(dim_game, cfg, p2, inj_final):
    assert "cutoff_utc" in inj_final[1].columns                     # the shape that crashed the first version
    dg, inj = _through(dim_game, inj_final, 2015)
    f = injury_burden(pit.make_context(dg, "final", p2, cfg.asof, PHASE1_RULE, injuries=inj))
    season = dg.set_index("game_id")["season"].astype("int64").reindex(f.index)
    share = {s: f.loc[season == s, list(COLUMNS)].notna().mean() for s in range(2009, 2016)}
    assert (share[2009] == 0).all()                                  # untimed 2009 reports: unknown, never 0
    assert (share[2010] >= 0.95).all()
    assert all((share[s] >= 0.99).all() for s in range(2011, 2016))
    assert np.nanmin(f.to_numpy(float)) >= 0 and f.loc[season < 2009].isna().all().all()


@pytest.mark.parametrize("T", ["2012-10-13 12:00", "2018-11-03 12:00"])
def test_real_injury_burden_invariance_replay_and_sensitivity(dim_game, cfg, p2, inj_final, T):
    """Saturdays: that week's reports are known before T and its Sunday games kick off after T, so the sensitivity control is not vacuous."""
    T = pd.Timestamp(T, tz="UTC")
    dg, inj = _through(dim_game, inj_final, int(T.year))
    assert pit_check.assert_pit_invariance(dg, ["injury_burden"], "final", p2, cfg.asof, T, injuries=inj) > 3000
    assert pit_check.assert_replay_invariance(dg, ["injury_burden"], "final", p2, cfg.asof, T, injuries=inj) > 3000
    assert set(pit_check.assert_harness_is_sensitive(dg, ["injury_burden"], "final", p2, cfg.asof, T, injuries=inj)) == set(COLUMNS)


def test_real_rows_known_after_a_cutoff_moved_54_hours_earlier_do_not_move_the_feature(dim_game, cfg, p2, inj_final):
    dg, (st, rows) = _through(dim_game, inj_final, 2015)
    dg = dg.copy()
    dg["cutoff_final_utc"] = dg["cutoff_final_utc"] - pd.Timedelta(hours=54)
    ctx = lambda r: pit.make_context(dg, "final", p2, cfg.asof, PHASE1_RULE, injuries=(st, r))       # noqa: E731
    base = injury_burden(ctx(rows))
    r = rows.drop(columns=["cutoff_utc"]).merge(dg[["game_id", "cutoff_final_utc"]], on="game_id", validate="m:1")
    after = (r["known_at"] >= r["cutoff_final_utc"]).to_numpy()
    r = r.drop(columns=["cutoff_final_utc"])
    assert after.sum() > 10000 and (~after).sum() > 10000
    scr = r.copy()
    scr.loc[after, "report_status"], scr.loc[after, "position_group"] = "OUT", "OL"
    assert _same(injury_burden(ctx(scr)), base)
    assert _same(injury_burden(ctx(r[~after])), base)
    neg = r.copy()
    neg.loc[~after, "report_status"], neg.loc[~after, "position_group"] = "OUT", "OL"
    assert not _same(injury_burden(ctx(neg)), base)
