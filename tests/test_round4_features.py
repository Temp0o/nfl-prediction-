"""Round 4 candidate features on the real tables, 1999-2004 only: nothing after a game's cutoff can reach its row."""
import numpy as np
import pandas as pd
import pytest

from nflpred.config import load_config
from nflpred.data.pregame import PregameData
from nflpred.data.settings import load_data_cfg
from nflpred.features import pit
from nflpred.features import round4 as R4
from nflpred.features.availability import PHASE1_RULE
from nflpred.features.config import load_phase2_config


@pytest.fixture(scope="module")
def tables():
    cfg = load_config()
    dcfg = load_data_cfg(cfg)
    if not (dcfg.core_dir / "dim_game.csv.gz").exists():
        pytest.skip("Phase 1 tables are not built")
    pg = PregameData(cfg, dcfg)
    dg, tg, qg = pg.table("dim_game"), pg.table("team_game"), pg.table("qb_game")
    dg = dg[dg["season"].astype(int) <= 2004]
    tg, qg = tg[tg["game_id"].isin(dg["game_id"])], qg[qg["game_id"].isin(dg["game_id"])]
    r = np.random.default_rng(1)                    # stands in for the play-by-play extras: the rating code is what is under test
    n = len(tg)
    extra = pd.DataFrame({"game_id": tg["game_id"].to_numpy(), "team": tg["team"].to_numpy(), "late_down_n": 14.0, "late_down_conv": r.integers(2, 10, n).astype(float),
                          "press_db": 35.0, "press_n": r.integers(2, 15, n).astype(float), "rz_trips": 3.0, "rz_td": r.integers(0, 4, n).astype(float),
                          "st_epa_net": r.normal(0, 4, n)})
    return cfg, dg, tg, extra, qg


def frame(cfg, dg, tg, extra, qg) -> pd.DataFrame:
    ctx = pit.make_context(dg, "final", load_phase2_config(), cfg.asof, PHASE1_RULE, team_game=tg, qb_game=qg)
    parts = [R4.form(ctx, k) for k in (3, 10)] + [f(ctx) for f in (R4.venue_split, R4.versus_strength, R4.head_to_head, R4.coaching, R4.travel, R4.kalman, R4.cleaned_margin, R4.luck_margin, R4.qb_change, R4.qb_neutral_rating, R4.qb_experience)]
    parts += [R4.rate_rating(ctx, extra, n) for n in R4.RATE_RECIPES] + [R4.special_teams(ctx, extra)]
    return pd.concat(parts, axis=1, verify_integrity=True)


def test_results_not_known_at_the_cutoff_cannot_change_a_row(tables):
    cfg, dg, tg, extra, qg = tables
    base = frame(cfg, dg, tg, extra, qg)
    t = pd.Timestamp("2003-10-20", tz="UTC")
    late = dg["kickoff_utc"] >= t
    dg2, tg2, ex2 = dg.copy(), tg.copy(), extra.copy()
    r = np.random.default_rng(7)
    for c in ("home_score", "away_score"):          # every later game gets a random score, starter, coach and statistics
        dg2[c] = dg2[c].astype("float64").where(~late, r.integers(0, 50, len(dg2)).astype(float))
    for c in ("home_qb_id", "away_qb_id", "home_coach", "away_coach"):
        dg2[c] = dg2[c].astype("object").where(~late, "SOMEONE_ELSE")
    lt = tg2["game_id"].isin(dg.loc[late, "game_id"]).to_numpy()
    for c in ("off_dropback_epa_sum", "off_rush_epa_sum", "def_dropback_epa_sum", "def_rush_epa_sum", "off_interceptions", "off_fumbles_lost"):
        tg2[c] = tg2[c].astype("float64").where(~lt, r.normal(0, 30, len(tg2)))
    for c in ("late_down_conv", "press_n", "rz_td", "st_epa_net"):
        ex2[c] = ex2[c].where(~lt, r.normal(3, 3, len(ex2)))
    qg2 = qg.copy()
    lq = qg2["game_id"].isin(dg.loc[late, "game_id"]).to_numpy()
    for c, lo, hi in (("pass_yards", 0, 400), ("attempts", 5, 50)):
        qg2[c] = qg2[c].astype("float64").where(~lq, r.integers(lo, hi, len(qg2)).astype(float))
    new = frame(cfg, dg2, tg2, ex2, qg2)
    early = dg.loc[dg["cutoff_final_utc"] <= t, "game_id"]
    pd.testing.assert_frame_equal(base.loc[early], new.loc[early], check_exact=False, atol=1e-9, rtol=0)
    after = dg.loc[dg["kickoff_utc"] >= t + pd.Timedelta(days=21), "game_id"]
    moved = [c for c in base.columns if not np.allclose(base.loc[after, c], new.loc[after, c], equal_nan=True)]
    # Schedule facts, and the Kalman uncertainty (which depends on who has played, not on scores), do not move.
    assert set(base.columns) - set(moved) <= {"kal_sd", "travel_away_kmi", "travel_home_kmi", "tz_shift_away", "early_body_clock_away", "away_second_straight_road"}


def test_travel_facts(tables):
    cfg, dg, tg, extra, qg = tables
    ctx = pit.make_context(dg, "final", load_phase2_config(), cfg.asof, PHASE1_RULE, team_game=tg)
    x = R4.travel(ctx).join(dg.set_index("game_id")[["season", "home_team", "away_team", "neutral_site"]])
    coast = x[(x["home_team"] == "NE") & (x["away_team"].isin(["SF", "SEA", "LV"])) & ~x["neutral_site"].astype(bool)]
    assert len(coast) and (coast["tz_shift_away"] == 3).all() and coast["travel_away_kmi"].between(2.3, 2.8).all() and (coast["travel_home_kmi"] == 0).all()
    shared = x[(x["home_team"] == "NYG") & (x["away_team"] == "NYJ")]
    assert (shared["travel_away_kmi"] == 0).all()


def test_every_venue_has_a_location():
    dcfg = load_data_cfg(load_config())
    p = dcfg.core_dir / "dim_game.csv.gz"
    if not p.exists():
        pytest.skip("Phase 1 tables are not built")
    codes = pd.read_csv(p, usecols=["stadium_id"])["stadium_id"].dropna().unique()
    assert {str(c)[:3] for c in codes} <= set(R4.CITIES)
