"""Shared builders for the Phase 1 data tests (imported by name: pytest puts tests/ on sys.path)."""
import pandas as pd

from nflpred.data.tables import games


def raw_game(game_id, gameday="2023-09-07", gametime="20:20", home="KC", away="DET", home_score=21, away_score=20, **over):
    row = {c: None for c in games.GAME_SOURCE_COLS}
    row.update(game_id=game_id, season=int(gameday[:4]), game_type="REG", week=1, gameday=gameday, gametime=gametime,
               home_team=home, away_team=away, home_score=home_score, away_score=away_score, location="Home", overtime=0,
               div_game=0)
    row.update(over)
    return row


def pbp_row(game_id, last):
    return {"game_id": game_id, "n_plays": 150, "last_time_utc": pd.Timestamp(last) if last else pd.NaT}


def build(cfg, dcfg, raw_rows, pbp_rows, first_seen=None, snaps=()):
    pbp_game = pd.DataFrame(pbp_rows, columns=["game_id", "n_plays", "last_time_utc"])
    if len(pbp_game):
        pbp_game["last_time_utc"] = pd.to_datetime(pbp_game["last_time_utc"], utc=True)
    fs = pd.DataFrame(first_seen or [], columns=["game_id", "first_seen_at"])
    out = games.build_dim_game(pd.DataFrame(raw_rows), pbp_game, set(snaps), fs, cfg, dcfg)
    return out.set_index("game_id")
