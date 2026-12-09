"""Point-in-time ("as-of") primitives.

Every piece of information carries a time at which it became *known*. A prediction made at cutoff T may
use only information known strictly before T. These helpers make that rule explicit and testable.

Two prediction snapshots per game (see config [asof]):
  early: Tuesday 09:00 ET of the game week (before injury reports and line moves settle)
  final: kickoff minus 90 minutes (final injury reports; the best-informed pre-game forecast)
"""
from __future__ import annotations

import pandas as pd

from ..config import AsOfCfg


class LeakageError(AssertionError):
    """Information from the future (or from the game itself) reached a feature."""


def kickoff_utc(gameday, gametime, cfg: AsOfCfg) -> pd.DataFrame:
    """Kickoff as a UTC timestamp. Missing kick times fall back to cfg.default_kickoff_local and are flagged."""
    day = pd.to_datetime(pd.Series(gameday)).reset_index(drop=True)
    t = pd.Series(gametime).reset_index(drop=True).astype("object")
    missing = t.isna() | (t.astype(str).str.strip() == "")
    t = t.where(~missing, cfg.default_kickoff_local).astype(str).str.strip()
    local = pd.to_datetime(day.dt.strftime("%Y-%m-%d") + " " + t)
    local = local.dt.tz_localize(cfg.timezone, ambiguous="NaT", nonexistent="NaT")
    out = pd.DataFrame({"kickoff_utc": local.dt.tz_convert("UTC"), "kickoff_estimated": missing})
    if out["kickoff_utc"].isna().any():
        raise ValueError("unparseable or DST-ambiguous kickoff time")
    return out


def snapshot_cutoff(kickoff: pd.Series, name: str, cfg: AsOfCfg) -> pd.Series:
    """Cutoff (UTC) after which information must not influence the 'early' or 'final' prediction."""
    kickoff = pd.Series(kickoff).reset_index(drop=True)
    if name == "final":
        return kickoff - pd.Timedelta(minutes=cfg.final_minutes_before_kickoff)
    if name != "early":
        raise ValueError(f"unknown snapshot {name!r}; expected 'early' or 'final'")
    local = kickoff.dt.tz_convert(cfg.timezone).dt.tz_localize(None)  # wall-clock, naive
    days_back = (local.dt.weekday - cfg.early_weekday) % 7
    cand = local.dt.normalize() - pd.to_timedelta(days_back, unit="D") + pd.Timedelta(hours=cfg.early_hour)
    cand = cand.where(cand < local, cand - pd.Timedelta(days=7))  # e.g. a Tuesday-morning kickoff
    return cand.dt.tz_localize(cfg.timezone, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")


def _utc_ns(s: pd.Series, what: str) -> pd.Series:
    if getattr(s.dtype, "tz", None) is None:
        raise ValueError(f"{what} must be timezone-aware (UTC); naive timestamps hide leakage bugs")
    return s.dt.tz_convert("UTC").astype("datetime64[ns, UTC]")


def asof_join(left: pd.DataFrame, right: pd.DataFrame, *, by: str, left_time: str, right_time: str,
              strict: bool = True) -> pd.DataFrame:
    """For each left row, attach the most recent right row with the same `by` key that was known
    strictly before left[left_time]. Rows with no such record get NaN. Left order is preserved.
    The matched record's timestamp is returned in column `asof_<right_time>` for auditing."""
    l = left.copy()
    r = right.copy()
    l["_t"] = _utc_ns(l[left_time], left_time)
    r["_t"] = _utc_ns(r[right_time], right_time)
    l["_ord"] = range(len(l))
    r[f"asof_{right_time}"] = r[right_time]
    r = r.drop(columns=[right_time]).sort_values("_t")
    merged = pd.merge_asof(l.sort_values("_t"), r, on="_t", by=by, allow_exact_matches=not strict)
    merged = merged.sort_values("_ord").drop(columns=["_t", "_ord"]).reset_index(drop=True)
    merged.index = left.index
    return merged


def assert_known_by(df: pd.DataFrame, known_col: str, cutoff_col: str, strict: bool = True) -> None:
    """Raise LeakageError if any row's information became known at/after that row's cutoff."""
    known = _utc_ns(df[known_col].dropna(), known_col)
    cutoff = _utc_ns(df.loc[known.index, cutoff_col], cutoff_col)
    bad = (known >= cutoff) if strict else (known > cutoff)
    if bad.any():
        raise LeakageError(f"{int(bad.sum())} rows use information known only at/after their cutoff "
                           f"({known_col} vs {cutoff_col})")
