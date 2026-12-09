"""Injury reports with explicit availability (`known_at`) and measured coverage.

`known_at` is when a report row became known. It is NEVER inferred:
  source_timestamp  the source's own `date_modified`, trusted only for the seasons in config [injuries]
                    verified_timestamp_seasons (2010-2024: 98.6%-100% populated, 0.034% after kickoff)
  first_seen_live   our own ingestion time for a row version first seen in a *refresh* of the source file
  none              retained for research but excluded from strict point-in-time features: 2009 (0.4% timestamped),
                    2025-2026 initial load (the column does not exist), and any row whose timestamp is null.
Missing is not zero: a team-game with no report rows has `injury_coverage.status = no_report_rows`.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ...provenance import stable_hash
from .. import ledger
from ..ids import UnmappedValueError, map_teams, require_known
from ..schema import Col, TableSchema, observed_zero
from ..settings import DataCfg
from .positions import to_group

REPORT_STATUS = {"Out": "OUT", "Doubtful": "DOUBTFUL", "Questionable": "QUESTIONABLE", "Probable": "PROBABLE", "Note": "NOTE"}
PRACTICE_STATUS = {"Full Participation in Practice": "FULL", "Limited Participation in Practice": "LIMITED",
                   "Did Not Participate In Practice": "DNP", "Out (Definitely Will Not Play)": "OUT", "Note": "NOTE"}

INJURY_REPORT = TableSchema("injury_report", (
    Col("season", "Int64", nullable=False, timing="meta"),
    Col("week", "Int64", nullable=False, timing="meta"),
    Col("team", "string", "canonical team", "meta", False),
    Col("gsis_id", "string", "canonical player id", "meta", False),
    Col("row_hash", "string", "content hash of the source row (distinguishes versions of a row)", "meta", False),
    Col("game_id", "string", "game of that team in that week (null if the team had none, e.g. a bye)", "meta"),
    Col("game_type", "string", "REG | WC | DIV | CON | SB", "meta"),
    Col("position_group", "string", "standard position group", "meta"),
    Col("full_name", "string", "player name", "meta"),
    Col("report_status", "string", "game-status designation: OUT | DOUBTFUL | QUESTIONABLE | PROBABLE | NOTE; null = none listed", "pre_game"),
    Col("report_primary_injury", "string", "injury named in the game-status report", "pre_game"),
    Col("report_secondary_injury", "string", "second injury named", "pre_game"),
    Col("practice_status", "string", "practice participation: FULL | LIMITED | DNP | OUT | NOTE; null = not reported", "pre_game"),
    Col("practice_primary_injury", "string", "injury named in the practice report", "pre_game"),
    Col("practice_secondary_injury", "string", "second injury named", "pre_game"),
    Col("known_at", "datetime", "when this row version became known; null = cannot be established", "pre_game",
        null_semantics="unavailable_at_cutoff"),
    Col("known_at_basis", "string", "source_timestamp | first_seen_live | none", "meta", False),
), key=("season", "week", "team", "gsis_id", "row_hash"), description=(
    "one row per player per team-week per row version. Use only rows with known_at before your cutoff; rows with "
    "known_at_basis = none must not enter strict historical features."))

INJURY_COVERAGE = TableSchema("injury_coverage", (
    Col("game_id", "string", nullable=False, timing="meta"),
    Col("team", "string", "canonical team", "meta", False),
    Col("season", "Int64", nullable=False, timing="meta"),
    Col("week", "Int64", nullable=False, timing="meta"),
    Col("n_rows", "Int64", "injury-report rows for the team-game", "meta", False),
    Col("n_rows_timed", "Int64", "rows with a known_at", "meta", False),
    Col("first_known_at", "datetime", "earliest known_at among timed rows", "meta"),
    Col("latest_known_at", "datetime", "latest known_at among timed rows", "meta"),
    Col("status", "string", "no_report_rows (missing) | untimed (rows without known_at) | timed (every row has known_at)", "meta", False),
), key=("game_id", "team"), description="coverage of the injury report per team-game; 'no_report_rows' means missing, not healthy")

INJ_PATTERN = r"injuries_(\d{4})\.csv"
RAW_COLS = ["season", "game_type", "team", "week", "gsis_id", "position", "full_name", "report_primary_injury",
            "report_secondary_injury", "report_status", "practice_primary_injury", "practice_secondary_injury",
            "practice_status"]


def _clean_text(s: pd.Series) -> pd.Series:
    s = s.astype("string").str.strip()
    return s.where(s != "", pd.NA)


def _normalise(raw: pd.DataFrame, what: str) -> pd.DataFrame:
    out = pd.DataFrame({c: raw[c] for c in RAW_COLS if c != "position"})
    out["season"] = pd.to_numeric(raw["season"]).astype("Int64")
    out["week"] = pd.to_numeric(raw["week"]).astype("Int64")
    out["position_group"] = to_group(raw["position"], what=f"{what}.position")
    for col, vocab in (("report_status", REPORT_STATUS), ("practice_status", PRACTICE_STATUS)):
        v = _clean_text(raw[col])
        try:
            require_known(v, vocab, what=f"{what}.{col}")
        except UnmappedValueError:
            raise
        out[col] = v.map(vocab).astype("string")
    for col in ("report_primary_injury", "report_secondary_injury", "practice_primary_injury", "practice_secondary_injury", "full_name"):
        out[col] = _clean_text(raw[col])
    out["team"] = map_teams(_clean_text(raw["team"]), out["season"], what=f"{what}.team")
    return out


def build_injuries(dcfg: DataCfg, dim_game: pd.DataFrame) -> pd.DataFrame:
    from ..build import raw_files
    lo, hi = dcfg.injury_verified_seasons
    frames = []
    for season, p in raw_files(dcfg, "injuries", INJ_PATTERN).items():
        d = pd.read_csv(p, dtype="string", keep_default_na=False, na_values=[""])
        missing = [c for c in RAW_COLS if c not in d.columns]
        if missing:
            raise ValueError(f"{p.name}: lacks expected columns {missing}")
        norm = _normalise(d, f"injuries_{season}")
        norm["row_hash"] = [ledger.injury_row_hash(r) for r in d.where(d.notna(), "").to_dict("records")]
        has_ts = "date_modified" in d.columns
        ts = pd.to_datetime(d["date_modified"], utc=True, errors="coerce") if has_ts else pd.Series(pd.NaT, index=d.index, dtype="datetime64[ns, UTC]")
        trusted = ts.notna() & (season >= lo) & (season <= hi)
        norm["known_at"] = ts.where(trusted)
        norm["known_at_basis"] = pd.Series("none", index=d.index).where(~trusted, "source_timestamp")
        frames.append(norm)
    df = pd.concat(frames, ignore_index=True)

    # Row versions first seen by our own ingestion in a refresh: the only other legitimate availability time.
    led = ledger.read(dcfg, "injury_rows")
    if len(led):
        rows = pd.DataFrame(list(led["row"]))
        add = _normalise(rows, "injury_ledger")
        add["row_hash"] = list(led["row_hash"])
        add["known_at"] = pd.to_datetime(led["first_seen_at"].reset_index(drop=True), utc=True)  # keep the UTC dtype (no .values)
        add["known_at_basis"] = "first_seen_live"
        df = df.merge(add[["season", "week", "team", "gsis_id", "row_hash"]].assign(_led=True),
                      on=["season", "week", "team", "gsis_id", "row_hash"], how="left")
        in_ledger = df.pop("_led").notna()
        df = df[~in_ledger]  # the ledger copy (with its own known_at) replaces the current-file copy
        df = pd.concat([df, add], ignore_index=True)

    # Exact duplicate rows (same key and content) collapse; differing rows keep distinct row_hash values.
    df = df.sort_values(["season", "week", "team", "gsis_id", "row_hash", "known_at"], na_position="last")
    df = df.drop_duplicates(["season", "week", "team", "gsis_id", "row_hash"], keep="first")

    gm = pd.concat([dim_game[["game_id", "season", "week", "home_team"]].rename(columns={"home_team": "team"}),
                    dim_game[["game_id", "season", "week", "away_team"]].rename(columns={"away_team": "team"})])
    df = df.merge(gm, on=["season", "week", "team"], how="left", validate="m:1")
    return df.drop(columns=["position"], errors="ignore")


def build_coverage(injuries: pd.DataFrame, dim_game: pd.DataFrame) -> pd.DataFrame:
    gm = pd.concat([dim_game[["game_id", "season", "week", "home_team"]].rename(columns={"home_team": "team"}),
                    dim_game[["game_id", "season", "week", "away_team"]].rename(columns={"away_team": "team"})])
    gm = gm[gm["season"] >= 2009]
    g = injuries.dropna(subset=["game_id"]).groupby(["game_id", "team"]).agg(
        n_rows=("gsis_id", "size"), n_rows_timed=("known_at", "count"),
        first_known_at=("known_at", "min"), latest_known_at=("known_at", "max")).reset_index()
    out = gm.merge(g, on=["game_id", "team"], how="left")
    seen = out["n_rows"].notna()
    # A team-game with no rows has an observed row count of 0 *and* is flagged missing: absence is not "no injuries".
    out["n_rows"] = observed_zero(out["n_rows"].astype("Int64"), seen, 0)
    out["n_rows_timed"] = observed_zero(out["n_rows_timed"].astype("Int64"), seen, 0)
    status = pd.Series("no_report_rows", index=out.index)
    status[seen & (out["n_rows_timed"] < out["n_rows"])] = "untimed"
    status[seen & (out["n_rows_timed"] == out["n_rows"])] = "timed"
    out["status"] = status
    return out
