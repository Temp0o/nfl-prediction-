"""dim_position: one mapping from every position label we ingest to a standard group. Unmapped labels fail the build."""
from __future__ import annotations

import pandas as pd

from ..ids import UnmappedValueError
from ..schema import Col, TableSchema

GROUPS = {
    "QB": ["QB"], "RB": ["RB", "HB", "FB"], "WR": ["WR"], "TE": ["TE"],
    "OL": ["C", "G", "T", "OG", "OT", "OL", "LT", "LG", "RG", "RT"],
    "DL": ["DE", "DT", "NT", "DL", "LDE", "RDE", "LDT", "RDT"],
    "LB": ["LB", "ILB", "MLB", "OLB", "LILB", "RILB", "WLB", "SLB"],
    "DB": ["CB", "DB", "S", "FS", "SS", "LCB", "RCB", "NB"],
    "ST": ["K", "P", "LS", "KR", "PR", "H", "PK"],
    "UNKNOWN": ["UK"],
}
DIM_POSITION = TableSchema("dim_position", (
    Col("position_code", "string", "position label as used by the sources", "static", False),
    Col("position_group", "string", "QB | RB | WR | TE | OL | DL | LB | DB | ST | UNKNOWN", "static", False),
), key=("position_code",), description="covers the clean label sets of weekly depth charts (`position`), 2025+ depth "
    "charts (`pos_abb`), snap counts (first token before '/') and injury reports. The free-text weekly "
    "`depth_position` slot label is NOT mapped (it has typos such as 'WR\\8' and 'K222'); it is kept as raw text.")

_MAP = {code: g for g, codes in GROUPS.items() for code in codes}


def build_dim_position() -> pd.DataFrame:
    return pd.DataFrame([{"position_code": c, "position_group": g} for c, g in _MAP.items()])


def to_group(labels: pd.Series, *, what: str, first_token: bool = False) -> pd.Series:
    """Map labels to groups. Blank or whitespace-only labels are missing (null); any other unknown label raises."""
    s = labels.astype("string").str.strip()
    s = s.where(s != "", pd.NA)
    if first_token:
        s = s.str.split("/").str[0]
    out = s.map(_MAP)
    bad = s.notna() & out.isna()
    if bad.any():
        raise UnmappedValueError(f"{what}: unmapped position labels {sorted(map(str, s[bad].unique()))[:12]}")
    return out.astype("string")
