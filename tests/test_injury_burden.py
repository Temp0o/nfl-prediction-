"""R2 injury_burden: weights, strict point-in-time rule, missing-is-unknown, replay invariance. All synthetic."""
import numpy as np
import pandas as pd
import pytest

from nflpred.config import load_config
from nflpred.features import injury_burden as ib
from nflpred.features import pit, pit_check, registry
from nflpred.features.availability import PHASE1_RULE
from nflpred.features.config import load_phase2_config

H = pd.Timedelta(hours=1)
T0 = pd.Timestamp("2022-09-11 16:30", tz="UTC")          # cutoff of game G1 and G2
G1, G2 = "2022_01_BUF_KC", "2022_01_MIA_DET"            # KC home / BUF away; DET home / MIA away
COLS = ["game_id", "team", "gsis_id", "position_group", "report_status", "known_at", "known_at_basis"]


def make_ctx(rows, status=None):
    """BuildContext carrying only what the group reads: two target games with the same cutoff and the given report rows."""
    cfg, p2 = load_config(), load_phase2_config()
    t = pd.DataFrame({"game_id": [G1, G2], "season": [2022, 2022], "week": [1, 1], "game_type": ["REG", "REG"],
                      "home_team": ["KC", "DET"], "away_team": ["BUF", "MIA"],
                      "kickoff_utc": [T0 + 90 * pd.Timedelta(minutes=1)] * 2, "cutoff_utc": [T0, T0]})
    rows = pd.DataFrame(rows, columns=COLS)
    if status is None:
        status = pd.DataFrame([{"game_id": g, "team": tm, "availability": "available"} for g, tm in
                               ((G1, "KC"), (G1, "BUF"), (G2, "DET"), (G2, "MIA"))])
    return pit.BuildContext(targets=t, history=t.iloc[0:0], cutoff="final", rule=PHASE1_RULE, p2=p2, asof=cfg.asof, injuries=(status, rows))


def row(game, team, pid, pos, status, known=T0 - 5 * H, basis="source_timestamp"):
    return dict(game_id=game, team=team, gsis_id=pid, position_group=pos, report_status=status, known_at=known, known_at_basis=basis)


def burden(rows, status=None):
    out = ib.injury_burden(make_ctx(rows, status))
    return out.loc[G1, "inj_burden_home"], out.loc[G1, "inj_burden_away"], out.loc[G2, "inj_burden_home"], out.loc[G2, "inj_burden_away"]


def test_registered_with_the_declared_columns_and_model_columns():
    from nflpred.models.game_model import GROUP_FEATURES
    g = registry.get("injury_burden")
    assert g.columns == ("inj_burden_home", "inj_burden_away") and GROUP_FEATURES["injury_burden"] == g.columns


def test_not_in_the_declared_phase2_family():
    assert not any(f.split("_", 1)[1] == "injury_burden" for f in load_phase2_config().screening_family)


@pytest.mark.parametrize("status,w", [("OUT", 1.0), ("DOUBTFUL", 0.75), ("QUESTIONABLE", 0.25), ("PROBABLE", 0.0), ("NOTE", 0.0), (None, 0.0),
                                      ("IR", 1.0), ("PUP", 1.0), ("SUSPENDED", 1.0), ("garbage", 0.0)])
def test_status_weights(status, w):
    assert burden([row(G1, "KC", "p1", "OL", status), row(G1, "KC", "p2", "OL", "OUT")])[0] == pytest.approx(w + 1.0)


@pytest.mark.parametrize("pos,w", [("OL", 1.0), ("DL", 1.0), ("LB", 0.8), ("DB", 0.8), ("WR", 0.8), ("TE", 0.6), ("RB", 0.6), ("ST", 0.3),
                                   ("UNKNOWN", 0.5), (None, 0.5), ("XX", 0.5)])
def test_position_weights(pos, w):
    assert burden([row(G1, "KC", "p1", pos, "OUT")])[0] == pytest.approx(w)


def test_quarterbacks_are_excluded_and_a_qb_only_report_is_missing_not_zero():
    rows = [row(G1, "KC", "q", "QB", "OUT"), row(G1, "KC", "w", "WR", "DOUBTFUL")]
    assert burden(rows)[0] == pytest.approx(0.6)
    assert np.isnan(burden([row(G1, "KC", "q", "QB", "OUT")])[0])


def test_hand_computed_sum():
    rows = [row(G1, "KC", "a", "OL", "OUT"), row(G1, "KC", "b", "TE", "QUESTIONABLE"), row(G1, "KC", "c", "DB", "DOUBTFUL"),
            row(G1, "KC", "d", "ST", "OUT"), row(G1, "KC", "e", "QB", "OUT"), row(G1, "KC", "f", "LB", "PROBABLE")]
    assert burden(rows)[0] == pytest.approx(1.0 + 0.25 * 0.6 + 0.75 * 0.8 + 0.3 + 0.0)


def test_latest_row_per_player_before_the_cutoff_is_used():
    rows = [row(G1, "KC", "a", "OL", "OUT", T0 - 30 * H), row(G1, "KC", "a", "OL", "QUESTIONABLE", T0 - 2 * H),
            row(G1, "KC", "b", "OL", "OUT", T0 - 3 * H)]
    assert burden(rows)[0] == pytest.approx(0.25 + 1.0)
    cleared = [row(G1, "KC", "a", "OL", "OUT", T0 - 30 * H), row(G1, "KC", "a", "OL", "PROBABLE", T0 - 2 * H), row(G1, "KC", "b", "OL", "OUT")]
    assert burden(cleared)[0] == pytest.approx(1.0)          # the later, healthier row replaces the earlier Out row


def test_row_known_exactly_at_or_after_the_cutoff_is_ignored():
    base = [row(G1, "KC", "b", "OL", "OUT")]
    for k in (T0, T0 + H, T0 + 40 * H):
        got = burden(base + [row(G1, "KC", "a", "OL", "OUT", k), row(G1, "KC", "b", "OL", "PROBABLE", k)])[0]
        assert got == pytest.approx(1.0), k                  # neither the new player nor the later update to b is seen
    assert burden(base + [row(G1, "KC", "a", "OL", "OUT", T0 - pd.Timedelta(nanoseconds=1))])[0] == pytest.approx(2.0)


def test_only_report_rows_known_at_or_after_the_cutoff_is_missing():
    assert np.isnan(burden([row(G1, "KC", "a", "OL", "OUT", T0)])[0])


def test_basis_none_or_null_known_at_is_ignored():
    rows = [row(G1, "KC", "b", "OL", "OUT"), row(G1, "KC", "a", "OL", "OUT", T0 - H, "none"), row(G1, "KC", "c", "OL", "OUT", pd.NaT, "source_timestamp"),
            row(G1, "KC", "d", "OL", "OUT", T0 - H, None), row(G1, "KC", "e", "OL", "OUT", T0 - H, "first_seen_live")]
    assert burden(rows)[0] == pytest.approx(2.0)             # b (source_timestamp) and e (first_seen_live) only
    assert np.isnan(burden([row(G1, "KC", "a", "OL", "OUT", T0 - H, "none"), row(G1, "KC", "c", "OL", "OUT", pd.NaT, "none")])[0])


def test_an_unusable_later_row_does_not_replace_the_usable_earlier_one():
    rows = [row(G1, "KC", "a", "OL", "OUT", T0 - 20 * H), row(G1, "KC", "a", "OL", "PROBABLE", T0 - H, "none")]
    assert burden(rows)[0] == pytest.approx(1.0)


def test_no_usable_rows_is_nan_never_zero():
    rows = [row(G1, "KC", "a", "OL", "OUT")]
    h, a, dh, da = burden(rows)
    assert h == 1.0 and np.isnan(a) and np.isnan(dh) and np.isnan(da)
    assert np.isnan(ib.injury_burden(make_ctx([])).to_numpy()).all()
    ctx = make_ctx([])
    ctx = pit.BuildContext(**{**{f: getattr(ctx, f) for f in ("targets", "history", "cutoff", "rule", "p2", "asof")}, "injuries": None})
    assert np.isnan(ib.injury_burden(ctx).to_numpy()).all()


@pytest.mark.parametrize("availability", ["missing", "unavailable"])
def test_team_games_not_available_per_coverage_are_nan_even_if_rows_exist(availability):
    """Untimed (2009-style), no_report_rows, or no-row-before-cutoff coverage: the loader marks the team-game not 'available'."""
    status = pd.DataFrame([{"game_id": G1, "team": "KC", "availability": availability}, {"game_id": G1, "team": "BUF", "availability": "available"},
                           {"game_id": G2, "team": "DET", "availability": "available"}, {"game_id": G2, "team": "MIA", "availability": "available"}])
    rows = [row(G1, "KC", "a", "OL", "OUT"), row(G1, "BUF", "b", "OL", "OUT")]
    h, a, _, _ = burden(rows, status)
    assert np.isnan(h) and a == 1.0


def test_2009_style_untimed_rows_give_nan():
    rows = [row(G1, "KC", "a", "OL", "OUT", pd.NaT, "none"), row(G1, "KC", "b", "DL", "DOUBTFUL", T0 - H, "none")]
    assert np.isnan(burden(rows)[0])


def test_home_and_away_are_assigned_correctly():
    rows = [row(G1, "KC", "a", "OL", "OUT"), row(G1, "BUF", "b", "OL", "QUESTIONABLE"),
            row(G2, "MIA", "c", "WR", "OUT"), row(G2, "DET", "d", "TE", "DOUBTFUL")]
    assert burden(rows) == pytest.approx((1.0, 0.25, 0.75 * 0.6, 0.8))
    out = ib.injury_burden(make_ctx(rows))
    assert list(out.columns) == ["inj_burden_home", "inj_burden_away"] and list(out.index) == [G1, G2]


def test_rows_of_another_game_do_not_leak_into_this_one():
    assert np.isnan(burden([row(G2, "KC", "a", "OL", "OUT")])[0])


def test_missing_required_column_is_an_error_not_a_silent_zero():
    ctx = make_ctx([row(G1, "KC", "a", "OL", "OUT")])
    status, rows = ctx.injuries
    bad = pit.BuildContext(targets=ctx.targets, history=ctx.history, cutoff="final", rule=ctx.rule, p2=ctx.p2, asof=ctx.asof,
                           injuries=(status, rows.drop(columns=["known_at_basis"])))
    with pytest.raises(ValueError):
        ib.injury_burden(bad)


# ------------------------------------------------------------------ point-in-time replay and its negative control
def replay_rows():
    rng = np.random.default_rng(3)
    poss, stats = ["OL", "DL", "LB", "DB", "WR", "TE", "RB", "ST", "QB"], ["OUT", "DOUBTFUL", "QUESTIONABLE", "PROBABLE", "NOTE"]
    rows = []
    for g, teams in ((G1, ("KC", "BUF")), (G2, ("DET", "MIA"))):
        for tm in teams:
            for i in range(14):
                before = i < 8
                k = T0 - H * float(rng.integers(1, 100)) if before else T0 + H * float(rng.integers(0, 60))   # includes exactly T0 (0 h)
                rows.append(row(g, tm, f"{tm}{i}", poss[i % len(poss)], stats[(i + len(tm)) % len(stats)], k))
    rows[-1]["known_at"] = T0
    return rows


def test_scrambling_rows_known_at_or_after_the_cutoff_leaves_the_feature_unchanged():
    ctx = make_ctx(replay_rows())
    base = ib.injury_burden(ctx)
    assert base.notna().all().all() and (base > 0).all().all()
    for seed in range(5):
        scr = pit_check.scramble_injuries(ctx.injuries, T0, available=False, seed=seed)
        assert (scr[1]["known_at"] >= T0).sum() >= 2 and not scr[1].equals(ctx.injuries[1])    # the control really changed something
        pd.testing.assert_frame_equal(ib.injury_burden(make_ctx(scr[1], scr[0])), base)


def test_negative_control_scrambling_rows_known_before_the_cutoff_changes_the_feature():
    ctx = make_ctx(replay_rows())
    base = ib.injury_burden(ctx)
    moved = 0
    for seed in range(5):
        scr = pit_check.scramble_injuries(ctx.injuries, T0, available=True, seed=seed)
        out = ib.injury_burden(make_ctx(scr[1], scr[0]))
        moved += int(not np.allclose(out.to_numpy(), base.to_numpy(), equal_nan=True))
    assert moved >= 4


def test_frame_build_has_the_group_columns_and_matches_the_group_function():
    ctx = make_ctx(replay_rows())
    f = pit.build_frame(ctx, ["injury_burden"])
    pd.testing.assert_frame_equal(f.df[["inj_burden_home", "inj_burden_away"]].reset_index(drop=True), ib.injury_burden(ctx).reset_index(drop=True))
    assert f.groups == {"injury_burden": "1"}


def test_rows_shaped_like_injuries_asof_output_with_their_own_cutoff_column_use_the_target_cutoff():
    """Real `injuries_asof` rows carry a `cutoff_utc` column. It must not break the merge, and a row's own (later) copy must not let a
    report known after the target game's cutoff through."""
    rows = [row(G1, "KC", "a", "OL", "OUT"), row(G1, "KC", "b", "DL", "OUT", known=T0 + H)]
    plain = burden(rows)
    df = pd.DataFrame(rows, columns=COLS)
    df["cutoff_utc"] = T0 + 10 * H                       # a looser cutoff on the rows themselves: ignored
    ctx = make_ctx(rows)
    shaped = pit.BuildContext(targets=ctx.targets, history=ctx.history, cutoff="final", rule=ctx.rule, p2=ctx.p2, asof=ctx.asof,
                              injuries=(ctx.injuries[0], df))
    out = ib.injury_burden(shaped)
    assert out.loc[G1, "inj_burden_home"] == plain[0] == 1.0
