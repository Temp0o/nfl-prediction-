"""Point-in-time feature builder.

A `BuildContext` splits the schedule into two things a feature group can see:
  * `targets`: one row per game with ONLY static / pre-game columns (schema timing) plus that game's cutoff;
  * `history`: played games with their results and the two availability times (stats / score tier).
Groups read history only through `available_prefix` / `last_available`, which keep a row only if it became
available strictly before the target's cutoff and its game kicked off earlier. The actual starter, weather,
roof state and the target's own result are therefore not reachable from `targets`, and results are reachable
only through the availability filter. Missing information stays NaN: nothing here fills.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import AsOfCfg
from ..data.asof import LeakageError, assert_known_by
from ..data.pregame import _SCHEMAS
from ..evaluation.leakage import assert_no_outcome_features
from . import registry
from .availability import PHASE1_RULE, ScoreRule, game_availability
from .config import Phase2Cfg

OUTCOME_COLUMNS = ("home_score", "away_score", "home_win", "tie", "margin", "total", "overtime", "is_played",
                   "home_qb_id", "away_qb_id", "home_qb_name", "away_qb_name")
ID_COLUMNS = ("game_id", "season", "week", "game_type", "kickoff_utc", "cutoff_utc", "cutoff")


def _schedule_columns() -> list[str]:
    return [c.name for c in _SCHEMAS["dim_game"].columns if c.timing in ("static", "pre_game")]


def to_ns(s: pd.Series) -> np.ndarray:
    """Timestamps as int64 nanoseconds UTC (naive input is refused: it hides leakage bugs)."""
    if getattr(s.dtype, "tz", None) is None:
        raise ValueError("timestamps must be timezone-aware")
    return s.dt.tz_convert("UTC").astype("datetime64[ns, UTC]").astype("int64").to_numpy()


@dataclass(frozen=True)
class BuildContext:
    targets: pd.DataFrame
    history: pd.DataFrame
    cutoff: str
    rule: ScoreRule
    p2: Phase2Cfg
    asof: AsOfCfg
    team_game: pd.DataFrame | None = None   # post-game team statistics; reach them only through availability (stats tier)
    qb_game: pd.DataFrame | None = None     # post-game per-quarterback statistics and starter flags (stats tier); same rule
    injuries: tuple | None = None           # (status, rows) from PregameData.injuries_asof(cutoff): reports already limited to known_at < cutoff
    schedule: pd.DataFrame | None = None    # as-of mode only: every scheduled game (id, season, kickoff, teams, is_played, game_end_utc), for `games_ahead`
    scratch: dict = field(default_factory=dict, init=False, compare=False, repr=False)   # per-context memo shared by groups; replaced with the context


def make_context(dim_game: pd.DataFrame, cutoff: str, p2: Phase2Cfg, asof: AsOfCfg, rule: ScoreRule = PHASE1_RULE,
                 team_game: pd.DataFrame | None = None, qb_game: pd.DataFrame | None = None, injuries: tuple | None = None) -> BuildContext:
    col = {"early": "cutoff_early_utc", "final": "cutoff_final_utc"}.get(cutoff)
    if col is None:
        raise ValueError("cutoff must be 'early' or 'final'")
    dg = dim_game.sort_values(["gameday", "game_id"], kind="stable").reset_index(drop=True)
    avail = game_availability(dg, rule, p2)
    targets = dg[_schedule_columns()].copy()
    targets["cutoff_utc"] = dg[col]
    played = dg[dg["is_played"].fillna(False).astype(bool)]
    history = played.merge(avail, on="game_id", validate="1:1")
    if history["stats_available_at"].isna().any() or history["score_available_at"].isna().any():
        raise LeakageError("a played game has no availability time")
    return BuildContext(targets=targets, history=history, cutoff=cutoff, rule=rule, p2=p2, asof=asof, team_game=team_game,
                        qb_game=qb_game, injuries=injuries)


def make_asof_context(dim_game: pd.DataFrame, as_of, p2: Phase2Cfg, asof: AsOfCfg, rule: ScoreRule = PHASE1_RULE,
                      team_game: pd.DataFrame | None = None, qb_game: pd.DataFrame | None = None,
                      injuries: tuple | None = None) -> BuildContext:
    """As-of mode (docs/PHASE3_PLAN.md section 5): one cutoff, `as_of`, for every target, and the targets are the games that have NOT kicked
    off by `as_of`. Everything else is the Phase 2 machinery unchanged: a result reaches a feature only if its availability time is strictly
    before `as_of`. A game's `final` frame row equals the as-of row computed at that game's own final cutoff (tested to 1e-12)."""
    as_of = pd.Timestamp(as_of)
    if as_of.tzinfo is None:
        raise ValueError("as_of must be timezone-aware (UTC): naive timestamps hide leakage bugs")
    as_of = as_of.tz_convert("UTC")
    dg = dim_game.sort_values(["gameday", "game_id"], kind="stable").reset_index(drop=True)
    avail = game_availability(dg, rule, p2)
    upcoming = dg["kickoff_utc"] > as_of
    targets = dg.loc[upcoming, _schedule_columns()].copy().reset_index(drop=True)
    targets["cutoff_utc"] = as_of
    # A result can only be known after its game has ended, so a game that had not ended at as_of is dropped from the history BEFORE any
    # feature code runs. A snapshot generated later (which holds those games) and one that stopped at as_of therefore give the same context.
    played = dg[dg["is_played"].fillna(False).astype(bool) & (dg["game_end_utc"] < as_of)]
    if played.empty:
        raise ValueError(f"no game had ended by as_of {as_of}: there is no history to predict from")
    history = played.merge(avail, on="game_id", validate="1:1")
    if history["stats_available_at"].isna().any() or history["score_available_at"].isna().any():
        raise LeakageError("a played game has no availability time")
    schedule = dg[["game_id", "season", "kickoff_utc", "home_team", "away_team", "is_played", "game_end_utc"]].copy()
    return BuildContext(targets=targets, history=history, cutoff="asof", rule=rule, p2=p2, asof=asof, team_game=team_game,
                        qb_game=qb_game, injuries=injuries, schedule=schedule)


def available_prefix(chain: pd.DataFrame, targets: pd.DataFrame, key: str):
    """Which earlier items of each `key` were usable at each target's cutoff.

    chain   : key, game_id, kickoff_utc, known_at   (one row per played item)
    targets : game_id, key, kickoff_utc, cutoff_utc (one row per target; need not be played)
    Returns (chain_sorted, res). chain_sorted is chain ordered by (key, kickoff); `res` is aligned to `targets` with
    start (offset of the key's block), n_before (items that kicked off earlier) and n_avail (of those, the ones
    known strictly before the cutoff). Items known_at must be non-decreasing in kickoff order within a key."""
    cs = chain.sort_values([key, "kickoff_utc"], kind="stable").reset_index(drop=True)
    if cs["known_at"].isna().any():
        raise LeakageError("chain item without a known_at time")
    k_ns, a_ns = to_ns(cs["kickoff_utc"]), to_ns(cs["known_at"])
    keys = cs[key].to_numpy()
    starts = pd.Series(np.arange(len(cs))).groupby(keys).min()
    ends = pd.Series(np.arange(len(cs))).groupby(keys).max() + 1
    n = len(targets)
    start = np.zeros(n, dtype="int64")
    n_before = np.zeros(n, dtype="int64")
    n_avail = np.zeros(n, dtype="int64")
    tk, tc = to_ns(targets["kickoff_utc"]), to_ns(targets["cutoff_utc"])
    tkeys = targets[key].to_numpy()
    for kv in pd.unique(tkeys):
        rows = np.flatnonzero(tkeys == kv)
        if kv not in starts.index:
            continue
        s, e = int(starts[kv]), int(ends[kv])
        a_blk = a_ns[s:e]
        if (np.diff(a_blk) < 0).any():
            raise LeakageError(f"availability times are not monotone along {key}={kv!r}; prefix selection would be unsafe")
        nb = np.searchsorted(k_ns[s:e], tk[rows], side="left")
        na = np.minimum(np.searchsorted(a_blk, tc[rows], side="left"), nb)
        start[rows], n_before[rows], n_avail[rows] = s, nb, na
    res = pd.DataFrame({"start": start, "n_before": n_before, "n_avail": n_avail}, index=targets.index)
    return cs, res


def last_available(chain: pd.DataFrame, targets: pd.DataFrame, key: str = "team") -> pd.DataFrame:
    """For every target row the latest earlier chain item usable at the cutoff.

    Returns src_game_id (None if there is none), src_known_at and n_unseen (earlier items NOT yet known: 0 normally,
    1 when the previous result is still unavailable at the cutoff). Verified with assert_known_by."""
    cs, r = available_prefix(chain, targets, key)
    has = (r["n_avail"] > 0).to_numpy()
    pos = (r["start"] + r["n_avail"] - 1).to_numpy()
    src_game = np.where(has, cs["game_id"].to_numpy()[np.where(has, pos, 0)], None)
    src_known = pd.Series(pd.NaT, index=targets.index, dtype="datetime64[ns, UTC]")
    if has.any():
        src_known.iloc[np.flatnonzero(has)] = cs["known_at"].iloc[pos[has]].dt.tz_convert("UTC").astype("datetime64[ns, UTC]").to_numpy()
    out = pd.DataFrame({key: targets[key].to_numpy(), "src_game_id": src_game, "src_known_at": src_known.to_numpy(),
                        "n_unseen": (r["n_before"] - r["n_avail"]).to_numpy()}, index=targets.index)
    chk = pd.DataFrame({"known": out["src_known_at"], "cutoff": targets["cutoff_utc"].to_numpy()}, index=targets.index)
    assert_known_by(chk, "known", "cutoff")
    return out


@dataclass(frozen=True)
class FeatureFrame:
    df: pd.DataFrame                 # ids + features; one row per game at one cutoff; never any outcome column
    cutoff: str
    rule: str
    groups: dict[str, str]           # group name -> version
    config_hash: str

    @property
    def feature_columns(self) -> list[str]:
        return [c for c in self.df.columns if c not in ID_COLUMNS]

    def content_hash(self) -> str:
        h = hashlib.sha256()
        h.update(repr((self.cutoff, self.rule, sorted(self.groups.items()), self.config_hash, list(self.df.columns))).encode())
        num = self.df[self.feature_columns].to_numpy(dtype="float64", na_value=np.nan)
        h.update(np.round(num, 9).tobytes())
        h.update("|".join(self.df["game_id"].astype(str)).encode())
        return h.hexdigest()[:16]


def build_frame(ctx: BuildContext, groups: list[str]) -> FeatureFrame:
    t = ctx.targets
    base = pd.DataFrame({"game_id": t["game_id"].to_numpy(), "season": t["season"].astype("int64").to_numpy(),
                         "week": t["week"].astype("int64").to_numpy(), "game_type": t["game_type"].to_numpy(),
                         "kickoff_utc": t["kickoff_utc"].to_numpy(), "cutoff_utc": t["cutoff_utc"].to_numpy(),
                         "cutoff": ctx.cutoff})
    parts, versions = [], {}
    for name in groups:
        spec = registry.get(name)
        out = spec.fn(ctx)
        if not out.index.equals(pd.Index(t["game_id"].to_numpy())):
            raise ValueError(f"group {name!r} must return one row per target game, indexed by game_id, in target order")
        if tuple(out.columns) != spec.columns:
            raise ValueError(f"group {name!r} returned columns {list(out.columns)}, registered {list(spec.columns)}")
        parts.append(out.reset_index(drop=True))
        versions[name] = spec.version
    feats = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=base.index)
    if feats.columns.duplicated().any():
        raise ValueError(f"duplicate feature columns: {sorted(feats.columns[feats.columns.duplicated()])}")
    assert_no_outcome_features(feats.columns, OUTCOME_COLUMNS)
    df = pd.concat([base, feats], axis=1)
    return FeatureFrame(df=df, cutoff=ctx.cutoff, rule=ctx.rule.name, groups=versions, config_hash=ctx.p2.hash())
