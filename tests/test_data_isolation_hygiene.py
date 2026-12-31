"""Structural guarantees of the data layer: market isolation, no hidden zero-fill, documentation in sync, and
reproducible builds. The first three are static scans of the package; the last rebuilds the real tables."""
import dataclasses
import re
import shutil
from pathlib import Path

import pandas as pd
import pytest

from data_helpers import build, pbp_row, raw_game
from nflpred.config import load_config
from nflpred.data import docs
from nflpred.data.schema import table_path
from nflpred.data.settings import load_data_cfg
from nflpred.data.tables import games, registry
from nflpred.models.base import MARKET_PATTERN

PKG = Path(__file__).resolve().parents[1] / "nflpred" / "data"
SOURCES = sorted(p for p in PKG.rglob("*.py"))
MARKET_WORDS = re.compile(r"market_game_lines|MARKET_LINES|build_market|spread_line|total_line|moneyline|vegas_", re.I)


def test_no_core_table_has_a_market_column():
    bad = [(s.name, c) for s in registry.ALL_SCHEMAS if s.group == "core" for c in s.names if MARKET_PATTERN.search(c)]
    assert not bad, bad
    market = [s for s in registry.ALL_SCHEMAS if s.group == "market"]
    assert [s.name for s in market] == ["market_game_lines"]


def test_schedule_reader_never_selects_a_market_column():
    assert not [c for c in games.GAME_SOURCE_COLS if MARKET_PATTERN.search(c)]


def test_market_columns_in_the_raw_schedule_cannot_reach_dim_game():
    cfg = load_config()
    dcfg = load_data_cfg(cfg)
    rows = [raw_game("2023_01_DET_KC", spread_line=-3.5, total_line=48.5, home_moneyline=-170, away_moneyline=150)]
    dg = build(cfg, dcfg, rows, [pbp_row("2023_01_DET_KC", "2023-09-08T03:40:00Z")])
    assert not [c for c in dg.reset_index().columns if MARKET_PATTERN.search(c)]


def test_only_the_designated_modules_mention_market_data():
    """The market table is built in dims.py, wired in registry.py and audited in validate.py; pbp.py names the columns it refuses
    to read in a comment. Anything else mentioning market data is a new door into the independent pipeline."""
    allowed = {"tables/dims.py", "tables/registry.py", "validate.py", "tables/pbp.py"}
    hits = {str(p.relative_to(PKG)) for p in SOURCES if MARKET_WORDS.search(p.read_text())}
    assert hits <= allowed, f"unexpected market references in {sorted(hits - allowed)}"
    # pbp.py's only mention is the explanatory comment, never code
    code = [l for l in (PKG / "tables" / "pbp.py").read_text().splitlines() if MARKET_WORDS.search(l) and not l.lstrip().startswith("#")]
    assert not code, code


ZERO_FILL = re.compile(r"fillna\(\s*(0|0\.0|False)\s*[,)]|fill_value\s*=\s*(0|0\.0)\b|replace\(\s*(np\.nan|pd\.NA|None)\s*,\s*0\b")


def test_no_zero_fill_outside_the_sanctioned_helper():
    """A missing value must never silently become 0. The one sanctioned conversion is schema.observed_zero."""
    # validate.py is exempt: it only builds report pivots (a status never seen in a season is a genuine count of zero table rows)
    offenders = [f"{p.relative_to(PKG)}:{i}: {l.strip()}" for p in SOURCES if p.name != "validate.py"
                 for i, l in enumerate(p.read_text().splitlines(), 1) if ZERO_FILL.search(l) and not l.lstrip().startswith("#")]
    assert not offenders, "\n".join(offenders)
    text = (PKG / "schema.py").read_text()
    assert "def observed_zero" in text


def test_observed_zero_is_applied_only_where_a_count_is_known_to_be_zero():
    """Every call site passes an explicit 'present' mask; the helper is the only code that turns absence into 0."""
    calls = [(p.relative_to(PKG), l.strip()) for p in SOURCES for l in p.read_text().splitlines() if "observed_zero(" in l and "def " not in l]
    assert calls, "expected observed_zero call sites"
    for path, line in calls:
        assert re.search(r"observed_zero\([^,]+,[^,]+,\s*[^)]+\)", line), (path, line)


def test_data_dictionary_is_current():
    committed = (Path(__file__).resolve().parents[1] / "docs" / "DATA_DICTIONARY.md").read_text(encoding="utf-8")
    assert committed == docs.render(), "docs/DATA_DICTIONARY.md is stale; run: python -m nflpred data docs"


def test_every_column_declares_a_timing_and_a_gate_only_where_it_is_era_limited():
    for s in registry.ALL_SCHEMAS:
        for c in s.columns:
            assert c.timing in ("static", "pre_game", "at_kickoff", "post_game", "meta")
            if c.available_from_season is not None:
                assert c.nullable and c.null_semantics == "unavailable_era", (s.name, c.name)


def test_post_game_and_at_kickoff_columns_are_never_declared_pre_game():
    """Spot-check the classes that matter most for leakage."""
    by = {s.name: s for s in registry.ALL_SCHEMAS}
    for col in ("home_score", "away_score", "overtime"):
        assert by["dim_game"].col(col).timing == "post_game"
    for col in ("home_qb_id", "away_qb_id", "temp", "wind", "roof", "referee"):
        assert by["dim_game"].col(col).timing == "at_kickoff"
    # what happened in a game is post_game; the only pre_game columns of the per-game tables are scheduled facts
    scheduled = {"is_home", "neutral_site", "rest_days"}
    for t in ("team_game", "qb_game", "player_game_snaps"):
        for c in by[t].columns:
            assert c.timing in ("post_game", "meta") or c.name in scheduled, (t, c.name, c.timing)
        assert {c.name for c in by[t].columns if c.timing == "pre_game"} <= scheduled, t


# ------------------------------------------------------------------ real data (skipped when the local data is absent)
REAL = load_data_cfg(load_config())
needs_data = pytest.mark.skipif(not (REAL.core_dir / "dim_game.csv.gz").exists(), reason="Phase 1 data not built (python -m nflpred data update && build)")


@needs_data
@pytest.mark.data
@pytest.mark.slow
def test_full_rebuild_reproduces_the_existing_tables_byte_for_byte(tmp_path):
    """Incremental builds and a from-scratch build over the same raw files give identical bytes."""
    from nflpred.data import build as build_mod
    cfg = load_config()
    root = tmp_path / "v1"
    root.mkdir()
    (root / "raw").symlink_to(REAL.raw_dir, target_is_directory=True)
    dcfg = dataclasses.replace(REAL, root=root)
    assert build_mod.build_all(cfg, dcfg, full=True, log=lambda *_: None) == 0
    for s in registry.ALL_SCHEMAS:
        got = table_path(dcfg.market_dir if s.group == "market" else dcfg.core_dir, s).read_bytes()
        want = table_path(REAL.market_dir if s.group == "market" else REAL.core_dir, s).read_bytes()
        assert got == want, f"{s.name}: full rebuild differs from the existing table"


@needs_data
@pytest.mark.data
def test_real_tables_satisfy_the_structural_invariants():
    from nflpred.data.pregame import PregameData
    pg = PregameData(load_config(), REAL)
    dg = pg.table("dim_game")
    played = dg[dg.is_played]
    assert (played.result_available_at > played.kickoff_utc).all()
    # The previous result is known by the next game's cutoff. The one exception is recorded, not assumed: a result this computer itself downloaded late
    # (`observed_ingest`) counts from the download, so weeks without a refresh show up here and nowhere else.
    gaps, basis = pg.prior_result_gaps("final"), dg.set_index("game_id")
    late = basis.loc[gaps["prev_game_id"]]
    assert late["result_available_basis"].eq("observed_ingest").all() and (late["result_available_at"] > late["game_end_utc"] + pd.Timedelta(days=1)).all()
    assert dg.cutoff_early_utc.lt(dg.cutoff_final_utc).all()
    tg = pg.table("team_game")
    assert tg.groupby("game_id").size().eq(2).all()
    era = [c for c in tg.columns if c.endswith(("air_yards_sum", "air_yards_n", "cpoe_sum", "cpoe_n"))]
    assert era and tg[tg.season < 2006][era].isna().all().all() and tg[tg.season >= 2006][era].notna().all().all()
    with pytest.raises(Exception):
        pg.table("market_game_lines")
