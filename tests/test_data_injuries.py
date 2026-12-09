"""Injury availability: known_at comes only from a verified source timestamp or our own first-seen ledger, never from inference.
Missing (no rows) stays distinct from unavailable (rows we cannot time) and from timed."""
import dataclasses
from pathlib import Path

import pandas as pd
import pytest

from nflpred.config import load_config
from nflpred.data import ledger
from nflpred.data.settings import load_data_cfg
from nflpred.data.tables import injuries

COLS = ["season", "game_type", "team", "week", "gsis_id", "position", "full_name", "report_primary_injury", "report_secondary_injury",
        "report_status", "practice_primary_injury", "practice_secondary_injury", "practice_status"]


def row(season, week, team, pid, status="Questionable", ts=None, **over):
    r = {c: "" for c in COLS}
    r.update(season=str(season), game_type="REG", team=team, week=str(week), gsis_id=pid, position="QB", full_name=f"Player {pid}",
             report_primary_injury="Knee", report_status=status, practice_primary_injury="Knee",
             practice_status="Limited Participation in Practice")
    r.update(over)
    if ts is not None:
        r["date_modified"] = ts
    return r


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    pd.DataFrame(rows).reindex(columns=cols).fillna("").to_csv(path, index=False)


@pytest.fixture
def dcfg(tmp_path):
    base = load_data_cfg(load_config())
    return dataclasses.replace(base, root=tmp_path / "v1")


@pytest.fixture
def games():
    return pd.DataFrame({"game_id": ["2009_01_DET_KC", "2011_01_DET_KC", "2011_02_DET_KC", "2025_01_DET_KC"],
                         "season": [2009, 2011, 2011, 2025], "week": [1, 1, 2, 1],
                         "home_team": ["KC"] * 4, "away_team": ["DET"] * 4})


def inj_dir(dcfg):
    return dcfg.raw_dir / "injuries"


def test_source_timestamp_is_used_only_inside_the_verified_seasons(dcfg, games):
    ts = "2011-09-09T21:30:00Z"
    write_csv(inj_dir(dcfg) / "injuries_2009.csv", [row(2009, 1, "KC", "00-1", ts="2009-09-10T12:00:00Z")])
    write_csv(inj_dir(dcfg) / "injuries_2011.csv", [row(2011, 1, "KC", "00-2", ts=ts)])
    write_csv(inj_dir(dcfg) / "injuries_2025.csv", [row(2025, 1, "KC", "00-3", ts="2025-09-04T20:00:00Z")])
    df = injuries.build_injuries(dcfg, games).set_index("gsis_id")
    assert df.loc["00-2", "known_at"] == pd.Timestamp(ts) and df.loc["00-2", "known_at_basis"] == "source_timestamp"
    for pid in ("00-1", "00-3"):   # 2009 and 2025: a timestamp exists but the season is not verified: retained, never trusted
        assert pd.isna(df.loc[pid, "known_at"]) and df.loc[pid, "known_at_basis"] == "none"
    assert len(df) == 3             # retained for research


def test_a_missing_timestamp_in_a_verified_season_is_not_filled(dcfg, games):
    write_csv(inj_dir(dcfg) / "injuries_2011.csv", [row(2011, 1, "KC", "00-1", ts="2011-09-09T21:30:00Z"), row(2011, 1, "KC", "00-2", ts="")])
    df = injuries.build_injuries(dcfg, games).set_index("gsis_id")
    assert pd.isna(df.loc["00-2", "known_at"]) and df.loc["00-2", "known_at_basis"] == "none"


def test_season_without_a_date_modified_column_has_no_known_at(dcfg, games):
    write_csv(inj_dir(dcfg) / "injuries_2025.csv", [row(2025, 1, "KC", "00-1")])
    df = injuries.build_injuries(dcfg, games)
    assert df.known_at.isna().all() and (df.known_at_basis == "none").all()


def test_first_seen_ledger_supplies_known_at_for_new_row_versions_only(dcfg, games, tmp_path):
    old, new = tmp_path / "old.csv", tmp_path / "new.csv"
    kept = row(2025, 1, "KC", "00-1")                       # present in the earlier file: initial load, no timestamp
    write_csv(old, [kept])
    changed = row(2025, 1, "KC", "00-1", status="Out")      # same player, new report version
    added = row(2025, 1, "KC", "00-2")                      # a new player row
    write_csv(new, [changed, added])
    write_csv(inj_dir(dcfg) / "injuries_2025.csv", [changed, added])
    entries = ledger.diff_injuries(old, new, "2025-09-04T18:00:00Z", "abc")
    assert len(entries) == 2                                # both rows are new versions; the unchanged kind would not be listed
    ledger.append(dcfg, "injury_rows", entries)
    df = injuries.build_injuries(dcfg, games)
    assert len(df) == 2                                     # the ledger copy replaces the current-file copy: no duplicates
    assert (df.known_at_basis == "first_seen_live").all()
    assert (df.known_at == pd.Timestamp("2025-09-04T18:00:00Z")).all()


def test_ledger_never_back_dates_an_unchanged_row(dcfg, tmp_path):
    f = tmp_path / "f.csv"
    write_csv(f, [row(2025, 1, "KC", "00-1")])
    assert ledger.diff_injuries(f, f, "2025-09-04T18:00:00Z", "abc") == []


def test_status_vocabulary_is_normalised_and_unknown_values_fail_the_build(dcfg, games):
    write_csv(inj_dir(dcfg) / "injuries_2011.csv", [row(2011, 1, "KC", "00-1", status="Out", ts="2011-09-09T21:30:00Z"),
                                                    row(2011, 1, "KC", "00-2", status="", ts="2011-09-09T21:30:00Z")])
    df = injuries.build_injuries(dcfg, games).set_index("gsis_id")
    assert df.loc["00-1", "report_status"] == "OUT" and df.loc["00-1", "practice_status"] == "LIMITED"
    assert pd.isna(df.loc["00-2", "report_status"])        # no designation listed is null, not a made-up status
    write_csv(inj_dir(dcfg) / "injuries_2011.csv", [row(2011, 1, "KC", "00-1", status="Maybe", ts="2011-09-09T21:30:00Z")])
    with pytest.raises(Exception, match="Maybe"):
        injuries.build_injuries(dcfg, games)


def test_coverage_separates_timed_untimed_and_missing(dcfg, games):
    write_csv(inj_dir(dcfg) / "injuries_2009.csv", [row(2009, 1, "KC", "00-1")])
    write_csv(inj_dir(dcfg) / "injuries_2011.csv", [row(2011, 1, "KC", "00-2", ts="2011-09-09T21:30:00Z")])
    write_csv(inj_dir(dcfg) / "injuries_2025.csv", [row(2025, 1, "KC", "00-3")])
    cov = injuries.build_coverage(injuries.build_injuries(dcfg, games), games).set_index(["game_id", "team"])
    assert cov.loc[("2011_01_DET_KC", "KC"), "status"] == "timed"
    assert cov.loc[("2009_01_DET_KC", "KC"), "status"] == "untimed"
    assert cov.loc[("2025_01_DET_KC", "KC"), "status"] == "untimed"
    # DET has no rows anywhere: missing, with an observed row count of zero, never "healthy"
    no = cov.loc[("2011_01_DET_KC", "DET")]
    assert no.status == "no_report_rows" and no.n_rows == 0 and no.n_rows_timed == 0
    assert pd.isna(no.first_known_at) and pd.isna(no.latest_known_at)
    assert cov.loc[("2011_02_DET_KC", "KC"), "status"] == "no_report_rows"
