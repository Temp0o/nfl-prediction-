"""Position mapping, the static-only player dimension, and snap-count id matching."""
import dataclasses

import pandas as pd
import pytest

from nflpred.config import load_config
from nflpred.data.ids import UnmappedValueError
from nflpred.data.settings import load_data_cfg
from nflpred.data.tables import dims, positions, snaps


def test_position_labels_map_to_groups_and_blank_means_missing():
    s = pd.Series(["QB", "HB", "LT", "NT", "OLB", "SS", "PK", " ", None, "  K "])
    out = positions.to_group(s, what="t")
    assert out.iloc[:7].tolist() == ["QB", "RB", "OL", "DL", "LB", "DB", "ST"]
    assert out.iloc[7:9].isna().all()                  # blank is missing, not a made-up group
    assert out.iloc[9] == "ST"                         # whitespace is stripped before mapping


def test_combined_snap_positions_use_the_first_token():
    assert positions.to_group(pd.Series(["DE/DT", "S/CB"]), what="snaps", first_token=True).tolist() == ["DL", "DB"]


def test_unknown_position_fails_instead_of_becoming_a_group():
    with pytest.raises(UnmappedValueError, match="XX"):
        positions.to_group(pd.Series(["QB", "XX"]), what="t")
    with pytest.raises(UnmappedValueError, match="WR"):    # the free-text depth slot typo that dim_position deliberately does not cover
        positions.to_group(pd.Series(["WR\\8"]), what="t")


def test_position_dimension_has_one_group_per_code():
    d = positions.build_dim_position()
    assert d.position_code.is_unique and set(d.position_group) == set(positions.GROUPS)


def test_player_dimension_keeps_static_attributes_only():
    raw = pd.DataFrame({c: ["x", "y"] for c in dims.PLAYER_STATIC})
    raw["gsis_id"] = ["00-1", None]
    for today_only in ("status", "latest_team", "last_season", "years_of_experience", "jersey_number", "height", "weight", "position"):
        raw[today_only] = "now"
    out = dims.build_dim_player(raw)
    assert list(out.columns) == dims.PLAYER_STATIC and out.gsis_id.tolist() == ["00-1"]   # no id, no row; no current-state columns


@pytest.fixture
def dcfg(tmp_path):
    return dataclasses.replace(load_data_cfg(load_config()), root=tmp_path / "v1")


def snap_row(pfr, team="KC", opp="DET", season=2019, **over):
    r = dict(game_id=f"{season}_01_{opp}_{team}", season=season, game_type="REG", week=1, player=f"Player {pfr}", pfr_player_id=pfr,
             position="DE/DT", team=team, opponent=opp, offense_snaps=0, offense_pct=0.0, defense_snaps=40, defense_pct=0.6,
             st_snaps=3, st_pct=0.1)
    r.update(over)
    return r


def test_snap_ids_match_through_the_pfr_crosswalk_only_when_unambiguous(dcfg):
    d = dcfg.raw_dir / "snap_counts"
    d.mkdir(parents=True)
    pd.DataFrame([snap_row("A", team="OAK"), snap_row("B"), snap_row("C"), snap_row("D")]).to_csv(d / "snap_counts_2019.csv", index=False)
    pd.DataFrame(columns=list(snap_row("A"))).to_csv(d / "snap_counts_2012.csv", index=False)     # the empty file the source really has
    dim = pd.DataFrame({"gsis_id": ["00-A", "00-B", "00-C1", "00-C2"], "pfr_id": ["A", "B", "C", "C"]})   # C is ambiguous, D unknown
    out = snaps.build_snaps(dcfg, dim).set_index("pfr_player_id")
    assert out.loc["A", "gsis_id"] == "00-A" and out.loc["A", "id_match_method"] == "pfr_crosswalk"
    assert out.loc["A", "team"] == "LV"                                           # OAK -> LV inside its era
    for pid in ("C", "D"):
        assert pd.isna(out.loc[pid, "gsis_id"]) and out.loc[pid, "id_match_method"] == "unmatched"   # kept, id left null, never guessed
    assert len(out) == 4
    assert out.loc["A", "position_group"] == "DL"


def test_snap_zero_is_kept_as_an_observed_zero(dcfg):
    d = dcfg.raw_dir / "snap_counts"
    d.mkdir(parents=True)
    pd.DataFrame([snap_row("A")]).to_csv(d / "snap_counts_2019.csv", index=False)
    out = snaps.build_snaps(dcfg, pd.DataFrame({"gsis_id": ["00-A"], "pfr_id": ["A"]}))
    assert out.offense_snaps.iloc[0] == 0 and out.offense_pct.iloc[0] == 0.0       # the source says 0 snaps: stays 0


# ------------------------------------------------------------------ depth charts
from nflpred.data.tables import depth  # noqa: E402


def write_depth(dcfg, season, rows):
    d = dcfg.raw_dir / "depth_charts"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(d / f"depth_charts_{season}.csv", index=False)


def weekly_row(**over):
    r = dict(club_code="KC", week=1, game_type="REG", depth_team=1, formation="Offense", depth_position="QB", gsis_id="00-1",
             full_name="Q One", position="QB")
    r.update(over)
    return r


def stamped_row(**over):
    r = dict(dt="2025-09-02T14:05:00Z", team="KC", player_name="Q One", espn_id="9", gsis_id="00-1", pos_grp="Offense", pos_abb="QB", pos_rank=1)
    r.update(over)
    return r


def test_weekly_depth_has_no_timestamp_and_timestamped_depth_uses_the_source_one(dcfg):
    write_depth(dcfg, 2023, [weekly_row(), weekly_row(), weekly_row(depth_position="WR\\8", position="WR", gsis_id="00-2")])
    write_depth(dcfg, 2025, [stamped_row(), stamped_row(team="DET", dt="2025-09-03T09:00:00Z")])
    out = depth.DEPTH_CHART.enforce(depth.build_depth(dcfg))   # as the build does: dtypes and key enforced before writing
    wk, ts = out[out.regime == "weekly_2001_2024"], out[out.regime == "timestamped_2025plus"]
    assert wk.known_at.isna().all() and (wk.known_at_basis == "none").all() and (wk.timing_quality == "untimed_weekly").all()
    assert ts.known_at.notna().all() and (ts.known_at_basis == "source_snapshot_timestamp").all()
    assert sorted(ts.known_at.dt.strftime("%Y-%m-%dT%H:%M:%SZ")) == ["2025-09-02T14:05:00Z", "2025-09-03T09:00:00Z"]
    assert out.duplicated(["regime", "season", "source_row"]).sum() == 0     # identical source rows keep distinct surrogate keys
    assert len(wk) == 3
    assert "WR\\8" in set(wk.slot.dropna())                                   # the free-text slot typo is kept raw
    assert set(wk.position_group) == {"QB", "WR"}                             # while the clean `position` column is mapped


def test_unknown_depth_position_fails_the_build(dcfg):
    write_depth(dcfg, 2023, [weekly_row(position="QQ")])
    with pytest.raises(UnmappedValueError, match="QQ"):
        depth.build_depth(dcfg)
