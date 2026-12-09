"""Identifier mapping: one canonical team code, one canonical game id, one canonical player id.

* Team: the current franchise code. Relocated franchises keep one id across eras (OAK->LV, SD->LAC, STL->LA); an alias
  is valid only in the seasons it was actually used, so a code that appears out of era is an error, not a guess.
* Game: the nflverse `game_id` (`YYYY_WW_AWAY_HOME`), identical across games, play-by-play and snap counts.
* Player: the GSIS id. Other ids (PFR) are mapped through `players.csv`; unmatched rows keep a null id and say so.
  No fuzzy name matching.

Unknown values raise `UnmappedValueError`. They are never passed through, defaulted or dropped silently.
"""
from __future__ import annotations

import pandas as pd


class UnmappedValueError(ValueError):
    pass


CANONICAL_TEAMS = {
    "ARI": ("Arizona Cardinals", "NFC", "West"), "ATL": ("Atlanta Falcons", "NFC", "South"),
    "BAL": ("Baltimore Ravens", "AFC", "North"), "BUF": ("Buffalo Bills", "AFC", "East"),
    "CAR": ("Carolina Panthers", "NFC", "South"), "CHI": ("Chicago Bears", "NFC", "North"),
    "CIN": ("Cincinnati Bengals", "AFC", "North"), "CLE": ("Cleveland Browns", "AFC", "North"),
    "DAL": ("Dallas Cowboys", "NFC", "East"), "DEN": ("Denver Broncos", "AFC", "West"),
    "DET": ("Detroit Lions", "NFC", "North"), "GB": ("Green Bay Packers", "NFC", "North"),
    "HOU": ("Houston Texans", "AFC", "South"), "IND": ("Indianapolis Colts", "AFC", "South"),
    "JAX": ("Jacksonville Jaguars", "AFC", "South"), "KC": ("Kansas City Chiefs", "AFC", "West"),
    "LA": ("Los Angeles Rams", "NFC", "West"), "LAC": ("Los Angeles Chargers", "AFC", "West"),
    "LV": ("Las Vegas Raiders", "AFC", "West"), "MIA": ("Miami Dolphins", "AFC", "East"),
    "MIN": ("Minnesota Vikings", "NFC", "North"), "NE": ("New England Patriots", "AFC", "East"),
    "NO": ("New Orleans Saints", "NFC", "South"), "NYG": ("New York Giants", "NFC", "East"),
    "NYJ": ("New York Jets", "AFC", "East"), "PHI": ("Philadelphia Eagles", "NFC", "East"),
    "PIT": ("Pittsburgh Steelers", "AFC", "North"), "SEA": ("Seattle Seahawks", "NFC", "West"),
    "SF": ("San Francisco 49ers", "NFC", "West"), "TB": ("Tampa Bay Buccaneers", "NFC", "South"),
    "TEN": ("Tennessee Titans", "AFC", "South"), "WAS": ("Washington Commanders", "NFC", "East"),
}

# alias -> (canonical, first_season, last_season). Valid only inside the window.
TEAM_ALIASES = {
    "OAK": ("LV", 1999, 2019),
    "SD": ("LAC", 1999, 2016),
    "STL": ("LA", 1999, 2015),
}


def team_alias_table() -> pd.DataFrame:
    return pd.DataFrame([{"alias": a, "team": t, "first_season": f, "last_season": l}
                         for a, (t, f, l) in sorted(TEAM_ALIASES.items())])


def canonical_team(code: str, season: int) -> str:
    if code in CANONICAL_TEAMS:
        return code
    if code in TEAM_ALIASES:
        t, first, last = TEAM_ALIASES[code]
        if first <= season <= last:
            return t
        raise UnmappedValueError(f"team alias {code!r} is not valid in season {season} (valid {first}-{last})")
    raise UnmappedValueError(f"unknown team code {code!r} (season {season})")


def map_teams(codes: pd.Series, seasons: pd.Series, *, what: str = "team") -> pd.Series:
    """Vectorised canonical_team. Nulls stay null; any unknown or out-of-era code raises with the offending pairs."""
    codes = codes.astype("string")
    seasons = seasons.astype("Int64")
    out = codes.copy()
    is_alias = codes.isin(list(TEAM_ALIASES))
    is_canon = codes.isin(list(CANONICAL_TEAMS))
    bad = codes.notna() & ~is_alias & ~is_canon
    for a, (t, first, last) in TEAM_ALIASES.items():
        m = codes == a
        in_era = m & (seasons >= first) & (seasons <= last)
        out = out.mask(in_era, t)
        bad = bad | (m & ~in_era)
    if bad.any():
        pairs = sorted({(str(c), int(s) if pd.notna(s) else None) for c, s in zip(codes[bad], seasons[bad])})
        raise UnmappedValueError(f"{what}: {int(bad.sum())} rows with unmapped team codes, e.g. {pairs[:8]}")
    return out


def require_known(values: pd.Series, allowed, *, what: str) -> pd.Series:
    """Fail if any non-null value is outside the allowed vocabulary."""
    bad = values.notna() & ~values.isin(list(allowed))
    if bad.any():
        raise UnmappedValueError(f"{what}: unmapped values {sorted(map(str, values[bad].unique()))[:12]}")
    return values
