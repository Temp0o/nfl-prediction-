"""Every table, in dependency order, with the inputs that decide whether it must be rebuilt."""
from __future__ import annotations

import pandas as pd

from ...config import Config
from ...provenance import stable_hash
from .. import ledger
from ..build import Step, _step, file_sha, parts_hash, read_parts
from ..schema import TableSchema
from ..settings import DataCfg
from . import assemble, depth, dims, games, injuries, pbp, positions, snaps

ALL_SCHEMAS: list[TableSchema] = [
    dims.DIM_TEAM, dims.DIM_TEAM_ALIAS, positions.DIM_POSITION, dims.DIM_PLAYER, games.DIM_GAME, assemble.TEAM_GAME,
    assemble.QB_GAME, snaps.PLAYER_GAME_SNAPS, injuries.INJURY_REPORT, injuries.INJURY_COVERAGE, depth.DEPTH_CHART,
    dims.MARKET_LINES,
]


def _raw_hashes(dcfg: DataCfg, source: str) -> dict:
    d = dcfg.raw_dir / source
    return {p.name: file_sha(p) for p in sorted(d.iterdir()) if not p.name.endswith(".meta.json") and p.is_file()} if d.exists() else {}


def _ledger_hash(dcfg: DataCfg, kind: str) -> str:
    p = dcfg.ledger_dir / f"{kind}.jsonl"
    return file_sha(p) if p.exists() else "none"


def build_tables(cfg: Config, dcfg: DataCfg, state: dict, full: bool, log=print) -> dict[str, Step]:
    core, market = dcfg.core_dir, dcfg.market_dir
    steps: dict[str, Step] = {}

    def run(schema, out_dir, inputs, builder):
        st = _step(state, schema.name, schema, out_dir, inputs, builder, full)
        steps[schema.name] = st
        log(f"  {schema.name:20s} {'built' if st.rebuilt else 'up to date'}")
        return st

    games_raw_sha = _raw_hashes(dcfg, "games")
    players_sha = _raw_hashes(dcfg, "players")
    run(dims.DIM_TEAM, core, {}, dims.build_dim_team)
    run(dims.DIM_TEAM_ALIAS, core, {}, dims.build_dim_team_alias)
    run(positions.DIM_POSITION, core, {}, positions.build_dim_position)

    def read_players():
        return pd.read_csv(dcfg.raw_dir / "players" / "players.csv", dtype={"gsis_id": "string", "pfr_id": "string"}, low_memory=False)
    dim_player = run(dims.DIM_PLAYER, core, {"players": players_sha},
                     lambda: dims.build_dim_player(read_players()))

    def read_games():
        return pd.read_csv(dcfg.raw_dir / "games" / "games.csv", low_memory=False)
    run(dims.MARKET_LINES, market, {"games": games_raw_sha}, lambda: dims.build_market(read_games()))

    snap_hashes = _raw_hashes(dcfg, "snap_counts")
    pbp_game = read_parts(dcfg, pbp.PBP_GAME_SCHEMA, state)
    asof_cfg = {"result": dcfg.section("result_availability"), "asof": cfg.raw["asof"]}
    dim_game = run(games.DIM_GAME, core,
                   {"games": games_raw_sha, "parts": parts_hash(state), "snaps": snap_hashes, "cfg": asof_cfg,
                    "ledger": _ledger_hash(dcfg, "pbp_games")},
                   lambda: games.build_dim_game(read_games(), pbp_game, snaps.game_ids(dcfg),
                                                 ledger.read(dcfg, "pbp_games"), cfg, dcfg))
    dg = dim_game.load()
    run(assemble.TEAM_GAME, core, {"dim_game": dim_game.sha256, "parts": parts_hash(state)},
        lambda: assemble.assemble_team_game(read_parts(dcfg, pbp.TEAM_GAME_PART, state), dg))
    run(assemble.QB_GAME, core, {"dim_game": dim_game.sha256, "parts": parts_hash(state)},
        lambda: assemble.assemble_qb_game(read_parts(dcfg, pbp.QB_GAME_PART, state), dg))
    run(snaps.PLAYER_GAME_SNAPS, core, {"snaps": snap_hashes, "dim_player": dim_player.sha256},
        lambda: snaps.build_snaps(dcfg, dim_player.load()))
    inj = run(injuries.INJURY_REPORT, core,
              {"injuries": _raw_hashes(dcfg, "injuries"), "dim_game": dim_game.sha256, "inj": dcfg.section("injuries"),
               "ledger": _ledger_hash(dcfg, "injury_rows")},
              lambda: injuries.build_injuries(dcfg, dg))
    run(injuries.INJURY_COVERAGE, core, {"injury_report": inj.sha256, "dim_game": dim_game.sha256},
        lambda: injuries.build_coverage(inj.load(), dg))
    run(depth.DEPTH_CHART, core, {"depth": _raw_hashes(dcfg, "depth_charts"), "cfg": dcfg.section("depth_charts")},
        lambda: depth.build_depth(dcfg))
    return steps
