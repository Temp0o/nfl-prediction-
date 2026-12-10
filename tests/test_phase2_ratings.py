"""Ratings machinery (Phase 2, step 4): planted-truth recovery, shrinkage, decay, availability, leakage invariance."""
import numpy as np
import pandas as pd
import pytest

from nflpred.data.asof import LeakageError
from nflpred.features import pit, pit_check, ratings, registry
from nflpred.features.availability import PHASE1_RULE
from nflpred.features.config import load_phase2_config
from nflpred.config import load_config
from test_phase2_pit import TEAMS, H, league  # noqa: F401  (synthetic six-team league builder)

DAY = ratings.DAY_NS
BASE = pd.Timestamp("2022-01-01", tz="UTC")
BASE_NS = int(BASE.value)


def _obs(a, b, h, y, w=None, kick_days=None, avail_days=None, season=None):
    n = len(y)
    kick = BASE_NS + (np.arange(n, dtype="int64") * DAY if kick_days is None else np.asarray(kick_days, dtype="int64") * DAY)
    avail = kick + 2 * DAY if avail_days is None else BASE_NS + np.asarray(avail_days, dtype="int64") * DAY
    return ratings.Obs(np.array([f"g{i}" for i in range(n)]), np.full(n, 2022) if season is None else np.asarray(season), kick, avail,
                       np.asarray(a), np.asarray(b), np.asarray(h, dtype=float), np.asarray(y, dtype=float),
                       np.ones(n) if w is None else np.asarray(w, dtype=float))


# ------------------------------------------------------------------ planted truth
def test_offdef_recovers_planted_ratings():
    rng = np.random.default_rng(1)
    n_t = 8
    o = rng.normal(0, 0.1, n_t); o -= o.mean()
    d = rng.normal(0, 0.1, n_t); d -= d.mean()
    a, b = rng.integers(0, n_t, 120000), rng.integers(0, n_t, 120000)
    keep = a != b
    a, b = a[keep], b[keep]
    h = rng.choice([-1.0, 0.0, 1.0], len(a))
    y = 0.05 + 0.03 * h + o[a] + d[b] + rng.normal(0, 0.3, len(a))
    f = ratings.fit_offdef(a, b, h, y, np.ones(len(a)), n_t, lam=1e-3)
    assert abs(f["eta"] - 0.03) < 0.01
    assert np.corrcoef(f["o"], o)[0, 1] > 0.99 and np.corrcoef(f["d"], d)[0, 1] > 0.99
    assert np.allclose(f["o"], o, atol=0.02) and np.allclose(f["d"], d, atol=0.02)


def test_margin_recovers_planted_ratings_and_home_edge():
    rng = np.random.default_rng(2)
    n_t = 10
    r = rng.normal(0, 5, n_t); r -= r.mean()
    a, b = rng.integers(0, n_t, 30000), rng.integers(0, n_t, 30000)
    keep = a != b
    a, b = a[keep], b[keep]
    h = np.ones(len(a))
    y = 2.0 * h + r[a] - r[b] + rng.normal(0, 13, len(a))
    f = ratings.fit_margin(a, b, h, y, np.ones(len(a)), n_t, lam=1e-3)
    assert abs(f["eta"] - 2.0) < 0.5
    assert np.allclose(f["r"], r, atol=0.8)


def test_ridge_shrinks_monotonically_toward_zero():
    rng = np.random.default_rng(3)
    n_t = 6
    a, b = rng.integers(0, n_t, 400), rng.integers(0, n_t, 400)
    keep = a != b
    a, b = a[keep], b[keep]
    r = np.linspace(-6, 6, n_t)
    y = r[a] - r[b] + rng.normal(0, 13, len(a))
    norms = [np.linalg.norm(ratings.fit_margin(a, b, np.ones(len(a)), y, np.ones(len(a)), n_t, lam)["r"]) for lam in (0.01, 1, 10, 100, 1e6)]
    assert all(x > y_ for x, y_ in zip(norms, norms[1:])), norms
    assert norms[-1] < 0.01 * norms[0]


def test_team_without_data_sits_at_the_prior_mean_and_reports_zero_weight():
    a, b = np.array([0, 1, 0, 1]), np.array([1, 0, 1, 0])
    y = np.array([10.0, -3.0, 7.0, -1.0])
    f = ratings.fit_margin(a, b, np.ones(4), y, np.ones(4), 4, lam=5.0)
    assert abs(f["r"][2]) < 1e-6 and abs(f["r"][3]) < 1e-6          # unseen teams: exactly the prior (0)
    assert f["n"][2] == 0 and f["n"][3] == 0 and f["n"][0] > 0


# ------------------------------------------------------------------ decay
def test_decay_weights_half_life_season_carry_and_horizon():
    spec = ratings.RatingSpec("x", "margin", "margin", "score", half_life_days=100.0, season_carry=0.5, lam=1.0, max_seasons_back=2)
    o = _obs([0] * 4, [1] * 4, [1] * 4, [0] * 4, kick_days=[0, 100, 200, 300], season=[2020, 2021, 2022, 2022])
    ref = BASE_NS + 300 * DAY
    w = ratings._decay_weights(o, slice(0, 4), spec, ref, 2022)
    # ages 300/200/100/0 days; seasons back 2/1/0/0
    expect = np.array([2 ** -3 * 0.25, 2 ** -2 * 0.5, 2 ** -1, 1.0])
    assert np.allclose(w, expect)
    o2 = _obs([0], [1], [1], [0], kick_days=[0], season=[2019])
    assert ratings._decay_weights(o2, slice(0, 1), spec, ref, 2022)[0] == 0.0     # 3 seasons back > max_seasons_back


def test_recency_weighting_moves_the_rating_toward_recent_results():
    # team A beat B by 14 for the first half of the sample and lost by 14 for the second half
    n = 40
    y = np.where(np.arange(n) < n // 2, 14.0, -14.0)
    days = np.arange(n) * 7
    o = _obs(np.zeros(n, dtype=int), np.ones(n, dtype=int), np.zeros(n), y, kick_days=days, avail_days=days + 2)
    cut = BASE + pd.Timedelta(days=int(days[-1]) + 3)
    tg = pd.DataFrame({"game_id": ["t"], "season": [2022], "home_team": ["A"], "away_team": ["B"], "neutral_site": [True],
                       "kickoff_utc": [cut], "cutoff_utc": [cut]})
    tidx = {"A": 0, "B": 1}
    short = ratings.ratings_table(o, ratings.RatingSpec("m", "margin", "margin", "score", 30.0, 1.0, 1.0, 400), tg, tidx)
    flat = ratings.ratings_table(o, ratings.RatingSpec("m", "margin", "margin", "score", 1e9, 1.0, 1.0, 400), tg, tidx)
    assert short["m_edge"].iloc[0] < -5.0           # short memory: A is rated by its recent losses
    assert abs(flat["m_edge"].iloc[0]) < 1.0        # no decay: the two halves cancel


# ------------------------------------------------------------------ availability
def _targets(cut_days_after, ids=None):
    ids = list(ids) if ids is not None else [f"t{i}" for i in range(len(cut_days_after))]
    return pd.DataFrame({"game_id": ids, "season": 2022, "home_team": "A", "away_team": "B", "neutral_site": False,
                         "kickoff_utc": [BASE + pd.Timedelta(days=d) for d in cut_days_after],
                         "cutoff_utc": [BASE + pd.Timedelta(days=d) for d in cut_days_after]})


def test_no_history_gives_nan_not_zero():
    o = _obs([0, 1], [1, 0], [1, 1], [3.0, 4.0], kick_days=[100, 107], avail_days=[102, 109])
    spec = ratings.RatingSpec("m", "margin", "margin", "score", 365.0, 1.0, 5.0)
    t = ratings.ratings_table(o, spec, _targets([50]), {"A": 0, "B": 1})
    assert t.isna().all().all()                                       # nothing available before day 50


def test_strictly_before_cutoff_and_boundary():
    # one observation becomes available exactly at the cutoff: it must NOT be used (strict <)
    o = _obs([0], [1], [1], [30.0], kick_days=[0], avail_days=[10])
    spec = ratings.RatingSpec("m", "margin", "margin", "score", 365.0, 1.0, 1.0)
    at = ratings.ratings_table(o, spec, _targets([10]), {"A": 0, "B": 1})
    after = ratings.ratings_table(o, spec, _targets([10.0001]), {"A": 0, "B": 1})
    assert at["m_edge"].isna().all() and after["m_edge"].notna().all()


def test_perturbing_unavailable_observations_changes_nothing():
    rng = np.random.default_rng(4)
    n = 60
    a, b = rng.integers(0, 4, n), (rng.integers(1, 4, n))
    b = (a + b) % 4
    y = rng.normal(0, 10, n)
    kick = np.arange(n) * 3
    spec = ratings.RatingSpec("m", "margin", "margin", "score", 200.0, 1.0, 3.0)
    tg = _targets([100, 101, 120]).assign(home_team="A", away_team="C")
    tidx = {"A": 0, "B": 1, "C": 2, "D": 3}
    o1 = _obs(a, b, np.ones(n), y, kick_days=kick, avail_days=kick + 2)
    y2 = y.copy()
    unavailable = (kick + 2) >= 120      # observations available at or after the latest target cutoff (day 120)
    y2[unavailable] += rng.normal(0, 50, unavailable.sum())
    o2 = _obs(a, b, np.ones(n), y2, kick_days=kick, avail_days=kick + 2)
    t1, t2 = ratings.ratings_table(o1, spec, tg, tidx), ratings.ratings_table(o2, spec, tg, tidx)
    pd.testing.assert_frame_equal(t1, t2)
    ratings.assert_fit_uses_only_available(o1, tg)


def test_targets_with_the_same_available_set_share_one_fit():
    n = 30
    kick = np.arange(n) * 3
    rng = np.random.default_rng(5)
    a, b = np.arange(n) % 3, (np.arange(n) + 1) % 3
    o = _obs(a, b, np.ones(n), rng.normal(0, 10, n), kick_days=kick, avail_days=kick + 2)
    spec = ratings.RatingSpec("m", "margin", "margin", "score", 200.0, 1.0, 3.0)
    tg = _targets([95, 96, 97], ids=("t1", "t2", "t3"))      # all see the same observations (last available day 92)
    t = ratings.ratings_table(o, spec, tg, {"A": 0, "B": 1, "C": 2})
    assert t["m_r_home"].nunique() == 1 and t["m_hfa"].nunique() == 1


def test_assert_fit_uses_only_available_catches_a_bad_prefix(monkeypatch):
    o = _obs([0, 1], [1, 0], [1, 1], [3.0, 4.0], kick_days=[0, 5], avail_days=[2, 7])
    bad = _targets([6])
    ratings.assert_fit_uses_only_available(o, bad)                      # fine as built
    monkeypatch.setattr(np, "searchsorted", lambda *a, **k: np.array([2]))   # simulate a prefix that includes day 7 > cutoff
    with pytest.raises(LeakageError):
        ratings.assert_fit_uses_only_available(o, bad)


# ------------------------------------------------------------------ edge definition
def test_offdef_edge_is_matchup_difference_with_home_field():
    n_t = 4
    rng = np.random.default_rng(6)
    a, b = rng.integers(0, n_t, 3000), rng.integers(0, n_t, 3000)
    keep = a != b
    a, b = a[keep], b[keep]
    h = rng.choice([-1.0, 1.0], len(a))
    o_true = np.array([.2, -.1, 0.05, -.15]); d_true = np.array([-.1, .1, .0, .0])
    y = 0.02 * h + o_true[a] + d_true[b] + rng.normal(0, .2, len(a))
    obs = _obs(a, b, h, y, kick_days=np.arange(len(a)), avail_days=np.arange(len(a)) + 1)
    spec = ratings.RatingSpec("p", "offdef", "points", "score", 1e9, 1.0, 1e-3, 400)
    tg = pd.DataFrame({"game_id": ["t"], "season": [2022], "home_team": ["A"], "away_team": ["B"], "neutral_site": [False],
                       "kickoff_utc": [pd.Timestamp("2030-01-01", tz="UTC")], "cutoff_utc": [pd.Timestamp("2030-01-01", tz="UTC")]})
    t = ratings.ratings_table(obs, spec, tg, {"A": 0, "B": 1, "C": 2, "D": 3})
    expect = (t["p_o_home"] + t["p_d_away"]) - (t["p_o_away"] + t["p_d_home"]) + 2 * t["p_hfa"]
    assert np.allclose(t["p_edge"], expect)
    # true edge: (o_A + d_B) - (o_B + d_A) + 2*0.02
    truth = (o_true[0] + d_true[1]) - (o_true[1] + d_true[0]) + 0.04
    assert abs(t["p_edge"].iloc[0] - truth) < 0.05
    neutral = tg.assign(neutral_site=True)
    tn = ratings.ratings_table(obs, spec, neutral, {"A": 0, "B": 1, "C": 2, "D": 3})
    assert abs(tn["p_edge"].iloc[0] - (t["p_edge"].iloc[0] - 2 * t["p_hfa"].iloc[0])) < 1e-12


# ------------------------------------------------------------------ end-to-end on the synthetic league (team_game)
@pytest.fixture(scope="module")
def p2():
    return load_phase2_config()


@pytest.fixture
def world(tmp_path):
    cfg = load_config()
    dg = league(cfg, tmp_path, seeds=11)
    rng = np.random.default_rng(12)
    rows = []
    for _, g in dg.iterrows():
        for side, team, opp, home in (("h", g["home_team"], g["away_team"], True), ("a", g["away_team"], g["home_team"], False)):
            nd, nr = int(rng.integers(25, 45)), int(rng.integers(18, 35))
            rows.append({"game_id": g["game_id"], "team": team, "opponent": opp, "season": g["season"], "is_home": home,
                         "neutral_site": False, "off_dropback_n": nd, "off_dropback_epa_sum": float(rng.normal(0.0, 0.3) * nd),
                         "off_rush_n": nr, "off_rush_epa_sum": float(rng.normal(-0.05, 0.2) * nr),
                         "def_dropback_n": nd, "def_dropback_epa_sum": float(rng.normal(0.0, 0.3) * nd)})
    return cfg, dg, pd.DataFrame(rows)


SPECS = {
    "t_pass": ratings.RatingSpec("t_pass", "offdef", "pass_epa", "stats", 365.0, 0.6, 20.0, 4, True),
    "t_margin": ratings.RatingSpec("t_margin", "margin", "margin", "score", 365.0, 1.0, 6.0, 4, False),
}
for _n, _s in SPECS.items():
    registry.register(name=_n, version="test", fn=ratings.rating_group_fn(_s), tier="stats" if _s.tier == "stats" else "score",
                      columns=ratings.rating_columns(_s), description="test group", why="test")


def test_frame_columns_and_nan_before_any_history(world, p2):
    cfg, dg, tg = world
    ctx = pit.make_context(dg, "final", p2, cfg.asof, PHASE1_RULE, team_game=tg)
    f = pit.build_frame(ctx, list(SPECS))
    first = f.df.sort_values("kickoff_utc").iloc[0]
    assert np.isnan(first["t_pass_edge"]) and np.isnan(first["t_margin_edge"])         # nothing known before the first game
    assert f.df[["t_pass_edge", "t_margin_edge"]].iloc[-1].notna().all()
    assert "t_pass_n_home" in f.df.columns                                              # exposure travels with the rating


def test_pass_group_without_team_game_is_an_error(world, p2):
    cfg, dg, _ = world
    with pytest.raises(ValueError, match="team_game"):
        pit.build_frame(pit.make_context(dg, "final", p2, cfg.asof, PHASE1_RULE), ["t_pass"])


@pytest.mark.parametrize("cutoff", ["early", "final"])
def test_ratings_leakage_invariance_replay_and_sensitivity(world, p2, cutoff):
    cfg, dg, tg = world
    T = dg["kickoff_utc"].sort_values().iloc[len(dg) // 2]
    n = pit_check.assert_pit_invariance(dg, list(SPECS), cutoff, p2, cfg.asof, T, team_game=tg)
    assert n > 5
    m = pit_check.assert_replay_invariance(dg, list(SPECS), cutoff, p2, cfg.asof, T, team_game=tg)
    assert m > 5
    moved = pit_check.assert_harness_is_sensitive(dg, list(SPECS), cutoff, p2, cfg.asof, T, team_game=tg)
    assert any(c.startswith("t_pass") for c in moved) and any(c.startswith("t_margin") for c in moved)


def test_a_rating_that_ignores_availability_is_caught(world, p2):
    """Negative control: fit the margin rating on EVERY played game, ignoring the cutoff. The harness must flag it."""
    cfg, dg, tg = world
    spec = SPECS["t_margin"]
    cols = ratings.rating_columns(spec)

    def leaky(ctx):
        tidx = ratings.team_index(ctx.targets)
        obs = ratings.margin_observations(ctx, tidx)
        obs.avail_ns = np.zeros_like(obs.avail_ns)                 # pretend everything was always known
        return ratings.ratings_table(obs, spec, ctx.targets, tidx)

    registry.register(name="leaky_margin", version="test", fn=leaky, tier="score", columns=cols, description="leaky", why="negative control")
    T = dg["kickoff_utc"].sort_values().iloc[len(dg) // 2]
    with pytest.raises(LeakageError):
        pit_check.assert_pit_invariance(dg, ["leaky_margin"], "final", p2, cfg.asof, T, team_game=tg)


def test_frozen_ratings_equal_the_recorded_tuning_winners(p2):
    """The frozen hyper-parameters must be exactly what the pre-registered selection rule picked on the tune window."""
    import json
    from pathlib import Path
    best = json.loads((Path(__file__).resolve().parents[1] / "experiments/phase2/rating_tuning_best.json").read_text())
    frozen = p2.raw["ratings"]["frozen"]
    for fam in ("pass_epa", "rush_epa", "score_margin"):
        b = best[fam]["best"]
        assert (frozen[fam]["half_life_days"], frozen[fam]["season_carry"], frozen[fam]["lambda"]) == (b["half_life_days"], b["season_carry"], b["lam"])
        grid = p2.raw["ratings"]
        assert frozen[fam]["half_life_days"] in grid["half_life_days"] and frozen[fam]["season_carry"] in grid["season_carry"]
        key = {"pass_epa": "epa_pass", "rush_epa": "epa_rush", "score_margin": "score_margin"}[fam]
        assert frozen[fam]["lambda"] in grid["lambda"][key]
