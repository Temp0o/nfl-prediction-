"""Explicit table schemas and deterministic CSV.gz I/O.

Every processed table declares its columns, nullable dtypes, key, and *timing class*:

  static     fixed for all time (team name, player birth date)
  pre_game   known before kickoff (schedule, rest days, scheduled kickoff)
  at_kickoff known only around kickoff (actual starting QB, observed weather): never a pregame feature
  post_game  describes what happened in the game itself: usable only for *later* games, after result availability
  meta       bookkeeping (ids, flags, provenance)

A null means "missing or unavailable", never zero. `null_semantics` says which, per column, and `available_from_season`
gates columns the source does not provide in earlier eras. Nothing here ever fills a null.

Writes are deterministic: rows sorted by key, '\n' line endings, gzip with a fixed header (mtime 0, no file name),
so identical data always produces byte-identical files.
"""
from __future__ import annotations

import gzip
import io
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

DTYPES = ("string", "Int64", "Float64", "boolean", "datetime")
TIMING = ("static", "pre_game", "at_kickoff", "post_game", "meta")
NULL_SEMANTICS = ("missing", "unavailable_era", "not_applicable", "unavailable_at_cutoff")


class SchemaError(ValueError):
    pass


@dataclass(frozen=True)
class Col:
    name: str
    dtype: str
    doc: str = ""
    timing: str = "meta"
    nullable: bool = True
    null_semantics: str = "missing"
    available_from_season: int | None = None  # null before this season is expected (unavailable), not an error

    def __post_init__(self):
        if self.dtype not in DTYPES:
            raise SchemaError(f"{self.name}: unknown dtype {self.dtype!r}")
        if self.timing not in TIMING:
            raise SchemaError(f"{self.name}: unknown timing {self.timing!r}")
        if self.null_semantics not in NULL_SEMANTICS:
            raise SchemaError(f"{self.name}: unknown null_semantics {self.null_semantics!r}")


@dataclass(frozen=True)
class TableSchema:
    name: str
    columns: tuple[Col, ...]
    key: tuple[str, ...]
    description: str = ""
    group: str = "core"          # 'core' (independent pipeline) | 'market' (isolated)
    sort: tuple[str, ...] = ()   # defaults to key

    def __post_init__(self):
        names = [c.name for c in self.columns]
        if len(set(names)) != len(names):
            raise SchemaError(f"{self.name}: duplicate column names")
        missing = [k for k in self.key if k not in names]
        if missing:
            raise SchemaError(f"{self.name}: key columns not in schema: {missing}")

    @property
    def names(self) -> list[str]:
        return [c.name for c in self.columns]

    def col(self, name: str) -> Col:
        for c in self.columns:
            if c.name == name:
                return c
        raise KeyError(name)

    # ------------------------------------------------------------------ enforcement
    def enforce(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return df cast to the declared dtypes, columns in schema order, rows sorted. Raises on any violation."""
        missing = [c for c in self.names if c not in df.columns]
        extra = [c for c in df.columns if c not in self.names]
        if missing or extra:
            raise SchemaError(f"{self.name}: missing columns {missing}, unexpected columns {extra}")
        out = pd.DataFrame(index=range(len(df)))
        for c in self.columns:
            out[c.name] = _cast(df[c.name].reset_index(drop=True), c, self.name)
        for c in self.columns:
            if not c.nullable and out[c.name].isna().any():
                raise SchemaError(f"{self.name}.{c.name}: {int(out[c.name].isna().sum())} nulls in a non-nullable column")
        out = out.sort_values(list(self.sort or self.key), kind="mergesort", na_position="last").reset_index(drop=True)
        dup = out.duplicated(list(self.key), keep=False)
        if dup.any():
            ex = out.loc[dup, list(self.key)].head(3).to_dict("records")
            raise SchemaError(f"{self.name}: {int(dup.sum())} rows share a key, e.g. {ex}")
        return out

    def empty(self) -> pd.DataFrame:
        return self.enforce(pd.DataFrame({c.name: [] for c in self.columns}))


def _cast(s: pd.Series, c: Col, table: str) -> pd.Series:
    try:
        if c.dtype == "string":
            return s.astype("string").str.strip().replace("", pd.NA).astype("string")
        if c.dtype == "datetime":
            ts = pd.to_datetime(s, utc=True, errors="raise").astype("datetime64[ns, UTC]")
            return ts.dt.floor("s")  # stored at 1-second resolution (source timestamps are no finer)
        if c.dtype == "boolean":
            return s.astype("boolean")
        num = pd.to_numeric(s, errors="raise")
        if c.dtype == "Int64":
            if num.notna().any() and not (num.dropna() % 1 == 0).all():
                raise SchemaError("non-integer values in an integer column")
            return num.astype("Int64")
        return num.astype("Float64")
    except SchemaError as e:
        raise SchemaError(f"{table}.{c.name}: {e}") from None
    except (ValueError, TypeError) as e:
        raise SchemaError(f"{table}.{c.name}: cannot cast to {c.dtype}: {e}") from None


def observed_zero(values: pd.Series, present: pd.Series, zero) -> pd.Series:
    """The ONLY sanctioned place where an absent aggregate becomes 0.

    Used when the source is known to be complete for the entity (the game has play-by-play) and an event type simply
    did not occur, e.g. a team with no penalty rows in a game committed no penalties. `present` marks entities with
    an aggregate; the rest are observed zeros. A test scans the package so no other zero-fill can creep in."""
    return values.where(present, zero)


# ---------------------------------------------------------------------- I/O
def _serialise(df: pd.DataFrame, schema: TableSchema) -> bytes:
    out = df.copy()
    for c in schema.columns:
        if c.dtype == "datetime":
            iso = out[c.name].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            out[c.name] = iso.where(out[c.name].notna(), None)
    buf = io.StringIO()
    out.to_csv(buf, index=False, na_rep="", lineterminator="\n")
    return buf.getvalue().encode("utf-8")


def gzip_bytes(raw: bytes) -> bytes:
    """Deterministic gzip: fixed mtime, no embedded file name."""
    return gzip.compress(raw, compresslevel=6, mtime=0)


def write_table(df: pd.DataFrame, schema: TableSchema, path: Path) -> pd.DataFrame:
    df = schema.enforce(df)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(gzip_bytes(_serialise(df, schema)))
    tmp.replace(path)
    return df


def read_table(path: Path, schema: TableSchema) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{schema.name}: {path} does not exist (run `nflpred data build`)")
    dtypes = {c.name: ("string" if c.dtype == "datetime" else c.dtype) for c in schema.columns}
    df = pd.read_csv(path, dtype=dtypes, keep_default_na=False, na_values=[""])
    return schema.enforce(df)


def table_path(root: Path, schema: TableSchema) -> Path:
    return Path(root) / f"{schema.name}.csv.gz"
