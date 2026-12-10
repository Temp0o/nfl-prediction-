"""Power and accrual arithmetic behind the F1 shadow decision rule (docs/PHASE3_PLAN.md 8.6): every number quoted there is reproduced here."""
import math
from statistics import NormalDist

import pytest

from nflpred.evaluation import power as P


def test_the_planning_sd_is_backed_out_of_the_tune_report():
    assert P.implied_sd(-0.0050, -0.0007, P.TUNE_N) == pytest.approx(P.PLANNING_SD, abs=5e-5)
    # the endpoints are rounded to 4 decimals: the sd is good to about +-1.2%
    lo, hi = P.implied_sd(-0.00505, -0.00065, P.TUNE_N), P.implied_sd(-0.00495, -0.00075, P.TUNE_N)
    assert lo > P.PLANNING_SD * 0.96 and hi < P.PLANNING_SD * 1.04 and lo > hi


def test_games_needed_for_80_percent_power_scale_with_the_inverse_square_of_the_effect():
    full = P.n_for_power(P.TUNE_EFFECT)
    assert 1760 <= full <= 1780                                   # the plan's 1,770
    assert P.n_for_power(P.TUNE_EFFECT / 2) == pytest.approx(4 * full) and 7000 <= P.n_for_power(P.TUNE_EFFECT / 2) <= 7150
    assert P.power(full, P.TUNE_EFFECT) == pytest.approx(0.80, abs=1e-9)
    assert P.power(1770, P.TUNE_EFFECT) == pytest.approx(0.80, abs=0.005)


def test_power_at_the_numbers_the_plan_quotes():
    assert P.power(363, P.TUNE_EFFECT) == pytest.approx(0.30, abs=0.01) and P.power(363, P.TUNE_EFFECT / 2) == pytest.approx(0.14, abs=0.01)
    assert P.power(1770, P.TUNE_EFFECT / 2) == pytest.approx(0.34, abs=0.01) and P.power(1770, P.TUNE_EFFECT / 4) == pytest.approx(0.15, abs=0.01)


def test_power_is_a_probability_monotone_in_n_and_equals_alpha_at_zero_effect():
    assert P.power(0, -0.003) == 0.0
    ps = [P.power(n, -0.0028) for n in (50, 200, 800, 3200, 12800)]
    assert all(0 < p < 1 for p in ps) and ps == sorted(ps)
    assert P.power(1000, 0.0) == pytest.approx(0.05, abs=1e-12)
    assert P.power(1000, -0.003) == P.power(1000, 0.003)           # the sign of the effect does not matter
    assert P.power(1770, -0.0028, alpha=0.025) < P.power(1770, -0.0028, alpha=0.05)


def test_a_monte_carlo_simulation_agrees_with_the_formula():
    import numpy as np
    rng = np.random.default_rng(7)
    n, reps = 400, 20000
    d = rng.normal(P.TUNE_EFFECT, P.PLANNING_SD, size=(reps, n))
    z = d.mean(axis=1) / (d.std(axis=1, ddof=1) / math.sqrt(n))
    sim = float((z < -NormalDist().inv_cdf(0.95)).mean())
    assert sim == pytest.approx(P.power(n, P.TUNE_EFFECT), abs=0.02)


def test_the_accrual_table_reconciles_364_with_1770():
    rows = {r["stage"]: r["cumulative"] for r in P.accrual(78, 1.0)}
    assert rows["2026 regular season ends"] == 78 and rows["2026 playoffs end"] == 91
    assert rows["2027 regular season ends"] == 363 and rows["2027 playoffs end"] == 376      # the plan's 364 counted the Thursday game that cannot be official
    assert 79 + P.PLAYOFF_GAMES + P.REGULAR_SEASON_GAMES == 364
    assert 1770 / P.REGULAR_SEASON_GAMES == pytest.approx(6.51, abs=0.01)                    # the owner's 6.5 seasons; 6.2 with playoffs
    assert 1770 / (P.REGULAR_SEASON_GAMES + P.PLAYOFF_GAMES) == pytest.approx(6.21, abs=0.01)


def test_when_the_decision_point_is_reached():
    best = P.crossing(1770, 78, 1.0)
    assert best["season"] == 2032 and best["phase"] == "regular season" and best["approx_week"] in (16, 17, 18)
    assert P.crossing(1770, 78, 0.9)["season"] == 2033 and P.crossing(1770, 78, 0.75)["season"] == 2034
    assert P.crossing(10 ** 9, 78, 1.0)["phase"] == "not reached"
    # robust to the sd rounding: a 4% change in sd changes the games needed by 8% (about 140), not the season
    assert P.crossing(round(1770 * 1.08), 78, 1.0)["season"] in (2032, 2033) and P.crossing(round(1770 * 0.92), 78, 1.0)["season"] == 2032


def test_reaching_a_milestone_is_not_a_decision_point_before_the_rule_says_so():
    """The rule forbids evaluating before 1,770 games, so the power of a test at 363 games is information about the future, not a gate."""
    import json
    from pathlib import Path
    cfg = Path(__file__).resolve().parent.parent / "config" / "phase3.toml"
    import tomllib
    assert tomllib.loads(cfg.read_text())["f1_shadow"]["min_official_paired_games"] == 1770
