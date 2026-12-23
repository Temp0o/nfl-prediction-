"""The proposed QB+ challenger: the depth-chart starter override and the recency intercept, on a synthetic league."""
import numpy as np
import pandas as pd
import pytest

from nflpred.data.asof import LeakageError
from nflpred.features import qb, qb_chart
from nflpred.models import qb_plus
from test_phase2_qb import ctx_of, p2, small_training_floor, state_row, team_game_of, world  # noqa: F401  (pytest fixtures)


def depth(ctx, game_id, team, qb1, qb2=None, hours_before=24):
    cut = ctx.targets.set_index("game_id").loc[game_id, "cutoff_utc"]
    rows = [{"game_id": game_id, "team": team, "slot": "QB", "depth_rank": r, "gsis_id": who, "known_at": cut - pd.Timedelta(hours=hours_before)}
            for r, who in ((1, qb1), (2, qb2)) if who is not None]
    return pd.DataFrame(rows)


def report(ctx, game_id, team, rows):
    status = pd.DataFrame([{"game_id": game_id, "team": team, "availability": "available"}])
    return status, pd.DataFrame([{"game_id": game_id, "team": team, "gsis_id": who, "report_status": s, "practice_status": None} for who, s in rows],
                                columns=["game_id", "team", "gsis_id", "report_status", "practice_status"])


def test_the_chart_quarterback_replaces_the_previous_starter(world, p2):
    ctx = ctx_of(world, p2)
    g = team_game_of(ctx, "KC", 6)["game_id"]
    counts = qb_chart.apply_override(ctx, depth(ctx, g, "KC", "QB_KC_1", "QB_KC_2"))
    r = state_row(ctx, g, "KC")
    assert (r["c1"], r["c2"], r["category"]) == ("QB_KC_1", "QB_KC_2", "unknown")          # no injury report: unknown, never healthy
    assert counts == {"sides_with_chart": 1, "sides_changed": 1, "sides_moved_to_qb2": 0}


def test_a_side_without_a_chart_keeps_the_original_rule(world, p2):
    plain, changed = ctx_of(world, p2), ctx_of(world, p2)
    g = team_game_of(changed, "KC", 6)["game_id"]
    qb_chart.apply_override(changed, depth(changed, g, "KC", "QB_KC_1"))
    a, b = qb.starter_state(plain), qb.starter_state(changed)
    other = ~((a["game_id"] == g) & (a["team"] == "KC"))
    pd.testing.assert_frame_equal(a[other].reset_index(drop=True), b[other].reset_index(drop=True))


def test_qb2_is_used_when_qb1_is_listed_out(world, p2):
    g = team_game_of(ctx_of(world, p2), "KC", 6)["game_id"]
    for status, expected, moved in (("Out", "QB_KC_9", 1), ("Doubtful", "QB_KC_9", 1), ("Questionable", "QB_KC_1", 0)):
        ctx = ctx_of(world, p2, injuries=report(ctx_of(world, p2), g, "KC", [("QB_KC_1", status)]))
        counts = qb_chart.apply_override(ctx, depth(ctx, g, "KC", "QB_KC_1", "QB_KC_9"))
        assert state_row(ctx, g, "KC")["c1"] == expected and counts["sides_moved_to_qb2"] == moved, status


def test_a_chart_that_agrees_with_the_previous_starter_changes_nothing(world, p2):
    plain, changed = ctx_of(world, p2), ctx_of(world, p2)
    g = team_game_of(changed, "KC", 6)["game_id"]
    counts = qb_chart.apply_override(changed, depth(changed, g, "KC", "QB_KC_2", "QB_KC_1"))
    pd.testing.assert_frame_equal(qb.starter_state(plain), qb.starter_state(changed))
    assert counts == {"sides_with_chart": 1, "sides_changed": 0, "sides_moved_to_qb2": 0}


def test_a_ruled_out_previous_starter_is_not_the_second_candidate(world, p2):
    g = team_game_of(ctx_of(world, p2), "KC", 6)["game_id"]                  # the previous starter is QB_KC_2
    ctx = ctx_of(world, p2, injuries=report(ctx_of(world, p2), g, "KC", [("QB_KC_2", "Out")]))
    qb_chart.apply_override(ctx, depth(ctx, g, "KC", "QB_KC_2", "QB_KC_9"))
    r = state_row(ctx, g, "KC")
    assert (r["c1"], r["c2"], r["category"]) == ("QB_KC_9", "QB_KC_1", "not_listed")


def test_a_ruled_out_quarterback_is_dropped_when_the_backup_already_started(world, p2):
    g = team_game_of(ctx_of(world, p2), "KC", 6)["game_id"]                  # QB_KC_2 started last week; the chart still lists QB_KC_1 first
    ctx = ctx_of(world, p2, injuries=report(ctx_of(world, p2), g, "KC", [("QB_KC_1", "Out")]))
    counts = qb_chart.apply_override(ctx, depth(ctx, g, "KC", "QB_KC_1", "QB_KC_2"))
    r = state_row(ctx, g, "KC")
    assert r["c1"] == "QB_KC_2" and pd.isna(r["c2"]) and counts == {"sides_with_chart": 1, "sides_changed": 0, "sides_moved_to_qb2": 1}


def test_a_ruled_out_previous_starter_is_dropped_when_the_chart_has_moved_on(world, p2):
    g = team_game_of(ctx_of(world, p2), "KC", 6)["game_id"]
    ctx = ctx_of(world, p2, injuries=report(ctx_of(world, p2), g, "KC", [("QB_KC_2", "Out")]))
    qb_chart.apply_override(ctx, depth(ctx, g, "KC", "QB_KC_9", "QB_KC_8"))
    r = state_row(ctx, g, "KC")
    assert (r["c1"], r["c2"]) == ("QB_KC_9", "QB_KC_1")


def test_an_empty_depth_table_leaves_the_original_rule(world, p2):
    plain, changed = ctx_of(world, p2), ctx_of(world, p2)
    counts = qb_chart.apply_override(changed, pd.DataFrame())
    pd.testing.assert_frame_equal(qb.starter_state(plain), qb.starter_state(changed))
    assert counts == {"sides_with_chart": 0, "sides_changed": 0, "sides_moved_to_qb2": 0}


def test_a_side_with_no_previous_starter_takes_the_chart(world, p2):
    ctx = ctx_of(world, p2)
    g = team_game_of(ctx, "KC", 1, season=2022)["game_id"]
    counts = qb_chart.apply_override(ctx, depth(ctx, g, "KC", "QB_KC_1", "QB_KC_2"))
    r = state_row(ctx, g, "KC")
    assert r["c1"] == "QB_KC_1" and pd.isna(r["c2"]) and bool(r["opener"]) and counts["sides_changed"] == 1


def test_a_snapshot_not_strictly_before_the_cutoff_is_refused(world, p2):
    ctx = ctx_of(world, p2)
    g = team_game_of(ctx, "KC", 6)["game_id"]
    with pytest.raises(LeakageError):
        qb_chart.apply_override(ctx, depth(ctx, g, "KC", "QB_KC_1", hours_before=0))


def test_two_quarterbacks_at_one_rank_are_refused(world, p2):
    ctx = ctx_of(world, p2)
    g = team_game_of(ctx, "KC", 6)["game_id"]
    d = pd.concat([depth(ctx, g, "KC", "QB_KC_1"), depth(ctx, g, "KC", "QB_KC_2")])
    with pytest.raises(ValueError, match="same rank"):
        qb_chart.apply_override(ctx, d)


def test_it_refuses_to_run_after_the_starter_probabilities(world, p2):
    ctx = ctx_of(world, p2)
    qb.starter_probabilities(ctx)
    with pytest.raises(ValueError, match="before"):
        qb_chart.apply_override(ctx, depth(ctx, team_game_of(ctx, "KC", 6)["game_id"], "KC", "QB_KC_1"))


def test_the_override_moves_only_the_quarterback_column_and_never_reads_the_actual_starter(world, p2):
    cfg, dg, q = world
    g = team_game_of(ctx_of(world, p2), "KC", 6)["game_id"]

    def frame(qg, use_chart):
        ctx = ctx_of(world, p2, qg=qg)
        return qb_plus.build_frame(ctx, depth(ctx, g, "KC", "QB_KC_1", "QB_KC_2") if use_chart else None).df.set_index("game_id")
    base, with_chart = frame(q, False), frame(q, True)
    qb_cols = [c for c in base.columns if c.startswith("qb_exp_value")]
    pd.testing.assert_frame_equal(base.drop(columns=qb_cols), with_chart.drop(columns=qb_cols))       # nothing but F9 moves
    others = base.index[(base["season"] == base.loc[g, "season"]) & (base.index != g)]
    pd.testing.assert_frame_equal(base.loc[others, qb_cols], with_chart.loc[others, qb_cols])          # and only for the game with a chart
    assert base.loc[g, "qb_exp_value_diff"] != with_chart.loc[g, "qb_exp_value_diff"]
    q2 = q.copy()
    q2.loc[(q2["game_id"] == g) & (q2["team"] == "KC") & q2["started"], "qb_id"] = "QB_SOMEONE_ELSE"
    assert frame(q2, True).loc[g, "qb_exp_value_diff"] == with_chart.loc[g, "qb_exp_value_diff"]


# ------------------------------------------------------------------ the home-advantage intercept
def test_the_recency_intercept_solves_its_equation_and_moves_toward_recent_seasons():
    rng = np.random.default_rng(1)
    season = np.repeat(np.arange(2000, 2020), 200)
    logit = rng.normal(0, 1, len(season))
    shift = np.where(season >= 2014, -0.3, 0.0)                       # home advantage dropped in the last six seasons
    y = (rng.random(len(season)) < 1 / (1 + np.exp(-(logit + shift)))).astype(float)
    b = qb_plus.recency_intercept(logit, y, season, 2020)
    w = 2.0 ** (-(2019 - season) / 4.0)
    assert abs(np.sum(w * (y - 1 / (1 + np.exp(-(logit + b)))))) < 1e-8
    equal = qb_plus.recency_intercept(logit, y, season, 2020, half_life=1e9)
    assert b < equal < 0


def test_the_intercept_refuses_the_target_season_and_degenerate_outcomes():
    with pytest.raises(ValueError, match="target season"):
        qb_plus.recency_intercept([0.0, 0.1], [0, 1], [2019, 2020], 2020)
    with pytest.raises(ValueError, match="all the same"):
        qb_plus.recency_intercept([0.0, 0.1], [1, 1], [2019, 2019], 2020)


def test_disagreement():
    assert qb_plus.disagreement([0.5, 0.7], [0.5, 0.7]) == 0.0
    assert qb_plus.disagreement([0.5], [1 / (1 + np.exp(-0.2))]) == pytest.approx(0.5 * 0.2)
    with pytest.raises(ValueError):
        qb_plus.disagreement([0.5], [1.0])
