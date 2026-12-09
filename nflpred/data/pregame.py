"""Pregame accessors: the only sanctioned way to read Phase 1 tables for a prediction.

Rules enforced here (each has a test):
  * a target game's own `post_game` and `at_kickoff` columns can never be requested;
  * history rows are usable only if their game's `result_available_at` is strictly before the target's cutoff;
  * injury rows are usable only if `known_at` is before the cutoff; team-games whose rows cannot be timed are
    `unavailable`, and team-games with no rows at all are `missing` (never "no injuries");
  * weekly depth charts (2001-2024) are never returned, not even lagged; the timestamped 2025+ source is returned
    only after validation has recorded it as passed;
  * every result carries an `availability` column in {available, missing, unavailable}.

Cutoffs come from Phase 0 (`snapshot_cutoff`): 'early' = Tuesday 09:00 ET of game week, 'final' = kickoff - 90 min.
Nothing here builds a feature; it only decides what may be seen.
"""
from __future__ import annotations

import json
from functools import cached_property

import pandas as pd

from ..config import Config
from .asof import LeakageError, assert_known_by, asof_join
from .schema import TableSchema, read_table, table_path
from .settings import DataCfg, load_data_cfg
from .tables import registry

SNAPSHOTS = ("early", "final")
AVAILABLE, MISSING, UNAVAILABLE = "available", "missing", "unavailable"
_SCHEMAS = {s.name: s for s in registry.ALL_SCHEMAS}
_FORBIDDEN_FOR_TARGET = ("post_game", "at_kickoff")
# Tables whose rows are only usable through a timestamp-aware accessor below; a plain read would bypass the cutoff.
_GUARDED = {"injury_report": "injuries_asof", "injury_coverage": "injuries_asof", "depth_chart": "depth_asof"}


def _truthy(s: pd.Series):
    """Boolean mask where null/unknown counts as False (a comparison, not a data fill)."""
    return s.astype("boolean").to_numpy(dtype=bool, na_value=False)


class PregameData:
    def __init__(self, cfg: Config, dcfg: DataCfg | None = None):
        self.cfg = cfg
        self.dcfg = dcfg or load_data_cfg(cfg)

    # ------------------------------------------------------------------ table access
    def table(self, name: str) -> pd.DataFrame:
        """A core table for building pregame inputs. Market tables and the time-sensitive tables (injuries, depth charts)
        are refused: those are reachable only through the accessors that apply the cutoff."""
        s = _SCHEMAS[name]
        if s.group == "market":
            raise LeakageError("market tables are isolated from the independent pipeline; they cannot be read here")
        if name in _GUARDED:
            raise LeakageError(f"{name} is time-sensitive: use PregameData.{_GUARDED[name]}(snapshot), or research_table() for research")
        return self._load(name)

    def research_table(self, name: str) -> pd.DataFrame:
        """Any core table, unguarded (weekly depth charts and untimed injury rows included). For research and validation only:
        nothing read through here may become a pregame feature. Market tables stay refused."""
        if _SCHEMAS[name].group == "market":
            raise LeakageError("market tables are isolated from the independent pipeline; they cannot be read here")
        return self._load(name)

    def _load(self, name: str) -> pd.DataFrame:
        cache = self.__dict__.setdefault("_tables", {})
        if name not in cache:
            s = _SCHEMAS[name]
            cache[name] = read_table(table_path(self.dcfg.core_dir, s), s)
        return cache[name]

    def timing(self, table: str, column: str) -> str:
        return _SCHEMAS[table].col(column).timing

    # ------------------------------------------------------------------ target game context
    def game_context(self, snapshot: str, columns: list[str] | None = None) -> pd.DataFrame:
        """Pre-game facts for every game plus the snapshot cutoff. Post-game and at-kickoff columns are refused."""
        self._check_snapshot(snapshot)
        dg = self.table("dim_game")
        allowed = [c.name for c in _SCHEMAS["dim_game"].columns if c.timing in ("static", "pre_game")]
        cols = columns or allowed
        bad = [c for c in cols if c not in allowed and c not in ("game_id",)]
        if bad:
            kinds = {c: self.timing("dim_game", c) if c in dg.columns else "unknown" for c in bad}
            raise LeakageError(f"columns not available before kickoff: {kinds}")
        out = dg[["game_id"] + [c for c in cols if c != "game_id"]].copy()
        out["cutoff_utc"] = dg["cutoff_early_utc" if snapshot == "early" else "cutoff_final_utc"]
        out["availability"] = AVAILABLE
        return out

    def cutoffs(self, snapshot: str) -> pd.DataFrame:
        self._check_snapshot(snapshot)
        dg = self.table("dim_game")
        return pd.DataFrame({"game_id": dg["game_id"], "kickoff_utc": dg["kickoff_utc"],
                             "cutoff_utc": dg["cutoff_early_utc" if snapshot == "early" else "cutoff_final_utc"]})

    @staticmethod
    def _check_snapshot(snapshot: str) -> None:
        if snapshot not in SNAPSHOTS:
            raise ValueError(f"snapshot must be one of {SNAPSHOTS}, got {snapshot!r}")

    # ------------------------------------------------------------------ history (earlier games' results)
    def available_history(self, targets: pd.DataFrame, history: pd.DataFrame, snapshot: str, *, by: str = "team",
                          max_seasons_back: int | None = None) -> pd.DataFrame:
        """For each target row (columns: game_id, `by`), attach the rows of `history` (columns: game_id, `by`, ...)
        from EARLIER games whose result was available strictly before the target's cutoff.

        Output columns: target_game_id, <by>, cutoff_utc, plus every history column prefixed `h_` (game_id -> h_game_id).
        A target with no qualifying history simply has no rows (absence, never a zero)."""
        self._check_snapshot(snapshot)
        dg = self.table("dim_game")
        cut = self.cutoffs(snapshot)
        need_t = {"game_id", by}
        if not need_t <= set(targets.columns) or not {"game_id", by} <= set(history.columns):
            raise ValueError(f"targets and history need columns game_id and {by!r}")
        tg = targets[["game_id", by]].merge(cut, on="game_id", how="left", validate="m:1")
        tg = tg.merge(dg[["game_id", "season"]], on="game_id").rename(columns={"game_id": "target_game_id", "kickoff_utc": "target_kickoff"})
        hg = history.merge(dg[["game_id", "season", "kickoff_utc", "result_available_at"]], on="game_id", how="left", validate="m:1",
                           suffixes=("", "_dg"))
        hg = hg.rename(columns={c: f"h_{c}" for c in hg.columns if c != by})
        out = tg.merge(hg, on=by, how="inner")
        ok = (out["h_result_available_at"].notna() & (out["h_result_available_at"] < out["cutoff_utc"])
              & (out["h_kickoff_utc"] < out["target_kickoff"]))
        if max_seasons_back is not None:
            ok &= out["h_season"] >= out["season"] - max_seasons_back
        out = out[ok].drop(columns=["target_kickoff", "season"]).reset_index(drop=True)
        assert_known_by(out, "h_result_available_at", "cutoff_utc")
        return out

    def prior_result_gaps(self, snapshot: str) -> pd.DataFrame:
        """Team-games whose immediately preceding game's result is NOT yet available at the cutoff (e.g. a Sunday-night
        or Monday-night game under the early cutoff). The price of the conservative availability rule, made visible."""
        dg = self.table("dim_game")
        played = dg[dg["is_played"]]
        long = pd.concat([played[["game_id", "season", "kickoff_utc", "result_available_at", "home_team"]].rename(columns={"home_team": "team"}),
                          played[["game_id", "season", "kickoff_utc", "result_available_at", "away_team"]].rename(columns={"away_team": "team"})])
        long = long.sort_values(["team", "kickoff_utc"])
        long["prev_game_id"] = long.groupby("team")["game_id"].shift()
        long["prev_available_at"] = long.groupby("team")["result_available_at"].shift()
        cut = self.cutoffs(snapshot)[["game_id", "cutoff_utc"]]
        long = long.merge(cut, on="game_id")
        gap = long["prev_available_at"].notna() & (long["prev_available_at"] >= long["cutoff_utc"])
        return long[gap][["game_id", "team", "prev_game_id", "prev_available_at", "cutoff_utc"]].reset_index(drop=True)

    # ------------------------------------------------------------------ injuries
    def injuries_asof(self, snapshot: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        """(status, rows). `status` has one row per team-game: availability in {available, missing, unavailable} and why.
        `rows` are the latest version of each player's report known strictly before the cutoff, for 'available' team-games."""
        self._check_snapshot(snapshot)
        cov = self._load("injury_coverage")
        inj = self._load("injury_report")
        cut = self.cutoffs(snapshot)[["game_id", "cutoff_utc"]]
        st = cov.merge(cut, on="game_id", how="left", validate="m:1")
        timed = inj.dropna(subset=["game_id", "known_at"]).merge(cut, on="game_id", validate="m:1")
        known = timed[timed["known_at"] < timed["cutoff_utc"]]
        n_known = known.groupby(["game_id", "team"]).size().rename("n_rows_known_before_cutoff").reset_index()
        st = st.merge(n_known, on=["game_id", "team"], how="left")
        st["n_rows_known_before_cutoff"] = st["n_rows_known_before_cutoff"].astype("Int64")
        availability = pd.Series(UNAVAILABLE, index=st.index, dtype="object")
        reason = pd.Series("", index=st.index, dtype="object")
        miss = st["status"] == "no_report_rows"
        untimed = st["status"] == "untimed"
        timed_ok = (st["status"] == "timed") & _truthy(st["n_rows_known_before_cutoff"] > 0)
        availability[miss] = MISSING
        reason[miss] = "no report rows in the source"
        reason[untimed] = "some rows have no verifiable known_at"
        reason[(st["status"] == "timed") & ~timed_ok] = "no row known before the cutoff"
        availability[timed_ok] = AVAILABLE
        st["availability"] = availability
        st["reason"] = reason
        ok = st.loc[st["availability"] == AVAILABLE, ["game_id", "team"]]
        rows = known.merge(ok, on=["game_id", "team"])
        rows = rows.sort_values(["game_id", "team", "gsis_id", "known_at"]).drop_duplicates(["game_id", "team", "gsis_id"], keep="last")
        assert_known_by(rows, "known_at", "cutoff_utc")
        return st.reset_index(drop=True), rows.reset_index(drop=True)

    # ------------------------------------------------------------------ depth charts
    @cached_property
    def validation_status(self) -> dict:
        p = self.dcfg.validation_status
        return json.loads(p.read_text()) if p.exists() else {}

    def depth_asof(self, snapshot: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        """(status, rows) like injuries_asof. Weekly 2001-2024 charts are never returned (research only, no timestamps).
        The timestamped 2025+ charts are returned only if validation marked them passed."""
        self._check_snapshot(snapshot)
        dg = self.table("dim_game")
        cut = self.cutoffs(snapshot)[["game_id", "cutoff_utc"]]
        long = pd.concat([dg[["game_id", "season", "home_team"]].rename(columns={"home_team": "team"}),
                          dg[["game_id", "season", "away_team"]].rename(columns={"away_team": "team"})]).merge(cut, on="game_id")
        first_ts = self.dcfg.depth_timestamped_from
        status = long[["game_id", "team", "season"]].copy()
        status["availability"] = UNAVAILABLE
        status["reason"] = "weekly depth charts have no timestamps (research only, excluded from all pregame features)"
        modern = long["season"] >= first_ts
        passed = bool(self.validation_status.get("depth_charts_2025plus", {}).get("passed"))
        if not passed:
            status.loc[modern.values, "reason"] = "timestamped depth charts not validated (run `nflpred data validate`)"
            return status, pd.DataFrame()
        depth = self._load("depth_chart")
        depth = depth[depth["regime"] == "timestamped_2025plus"]
        snaps = depth[["team", "known_at"]].drop_duplicates().sort_values("known_at")
        left = long[modern].reset_index(drop=True)
        matched = asof_join(left, snaps.rename(columns={"known_at": "snapshot_at"}), by="team", left_time="cutoff_utc", right_time="snapshot_at")
        have = matched["asof_snapshot_at"].notna()
        key = matched.loc[have, ["game_id", "team", "asof_snapshot_at"]].rename(columns={"asof_snapshot_at": "known_at"})
        rows = depth.merge(key, on=["team", "known_at"])
        assert_known_by(rows.merge(cut, on="game_id"), "known_at", "cutoff_utc")
        ok = _truthy(status.merge(key[["game_id", "team"]].assign(_ok=True), on=["game_id", "team"], how="left")["_ok"])
        status.loc[ok, ["availability", "reason"]] = [AVAILABLE, "latest validated snapshot before the cutoff"]
        status.loc[modern.values & ~ok, "reason"] = "no snapshot before the cutoff"
        return status, rows.reset_index(drop=True)
