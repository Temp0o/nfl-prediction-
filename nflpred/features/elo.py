"""Elo as an explicit, chain-based, point-in-time feature group.

`elo_chain` replays v0's Elo (src/features.py::add_elo, frozen) over all games in v0's order and records, for every
game, each team's rating before the game (after v0's lazy season reversion) and after it. A team's rating depends
only on earlier games of that team and its opponents, so the chain is causal: nothing stored for a game depends on a
later game.

`elo_asof` answers "what was each team's rating at this game's cutoff?": the post-game rating of the team's latest
game whose *score* was available strictly before the cutoff (score tier of `availability.py`), plus the season
reversion v0 applies lazily. When the previous game is available (always true at the final cutoff) this equals v0's
pre-game rating exactly; at the early cutoff a stale previous game makes the rating one game old, and says so in
`elo_*_stale`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .pit import BuildContext, last_available
from .registry import register


@dataclass(frozen=True)
class EloParams:
    k: float = 20.0
    home_adv: float = 55.0
    revert: float = 0.33
    init: float = 1500.0


def elo_chain(games: pd.DataFrame, p: EloParams = EloParams()) -> pd.DataFrame:
    """Per-game Elo, v0 arithmetic and order. Needs game_id, season, gameday, home_team, away_team, home_score,
    away_score, neutral_site. Unplayed games get pre-game ratings and no update.

    Returns one row per game (indexed by game_id): pre_home, pre_away, post_home, post_away, played."""
    g = games.sort_values(["gameday", "game_id"], kind="stable")
    neutral = g["neutral_site"].fillna(False).astype(bool).to_numpy()
    hs = g["home_score"].astype("float64").to_numpy()
    as_ = g["away_score"].astype("float64").to_numpy()
    elo: dict[str, float] = {}
    last_season: dict[str, int] = {}
    pre_h, pre_a, post_h, post_a = [], [], [], []
    for i, (home, away, season) in enumerate(zip(g["home_team"], g["away_team"], g["season"])):
        for t in (home, away):
            if t not in elo:
                elo[t] = p.init
            if last_season.get(t) is not None and last_season[t] != season:
                elo[t] = elo[t] * (1 - p.revert) + p.init * p.revert
            last_season[t] = season
        eh, ea = elo[home], elo[away]
        pre_h.append(eh)
        pre_a.append(ea)
        if np.isnan(hs[i]):
            post_h.append(eh)
            post_a.append(ea)
            continue
        adv = 0.0 if neutral[i] else p.home_adv
        exp_h = 1 / (1 + 10 ** (-(eh + adv - ea) / 400))
        margin = hs[i] - as_[i]
        s_h = 1.0 if margin > 0 else 0.5 if margin == 0 else 0.0
        elo_diff = (eh + adv - ea) * (1 if margin >= 0 else -1)
        mult = np.log(abs(margin) + 1) * 2.2 / (elo_diff * 0.001 + 2.2)
        delta = p.k * mult * (s_h - exp_h)
        elo[home] += delta
        elo[away] -= delta
        post_h.append(elo[home])
        post_a.append(elo[away])
    return pd.DataFrame({"game_id": g["game_id"].to_numpy(), "pre_home": pre_h, "pre_away": pre_a,
                         "post_home": post_h, "post_away": post_a, "played": ~np.isnan(hs)}).set_index("game_id")


def _long(history: pd.DataFrame, chain: pd.DataFrame, known_col: str) -> pd.DataFrame:
    """One row per (team, played game): kickoff, season, the team's post-game rating and when the score became known."""
    h = history.merge(chain[["post_home", "post_away"]], left_on="game_id", right_index=True, validate="1:1")
    cols = ["game_id", "season", "kickoff_utc", known_col]
    home = h[cols + ["home_team", "post_home"]].rename(columns={"home_team": "team", "post_home": "post", known_col: "known_at"})
    away = h[cols + ["away_team", "post_away"]].rename(columns={"away_team": "team", "post_away": "post", known_col: "known_at"})
    return pd.concat([home, away], ignore_index=True)


def elo_asof(ctx: BuildContext, p: EloParams = EloParams()) -> pd.DataFrame:
    """Elo features for every game in ctx.targets at ctx's cutoff. Score-tier availability."""
    hist = ctx.history
    chain = elo_chain(hist, p)
    chain_long = _long(hist, chain, "score_available_at")
    t = ctx.targets
    out = pd.DataFrame(index=t["game_id"].to_numpy())
    for side in ("home", "away"):
        tl = pd.DataFrame({"game_id": t["game_id"].to_numpy(), "team": t[f"{side}_team"].to_numpy(),
                           "kickoff_utc": t["kickoff_utc"].to_numpy(), "cutoff_utc": t["cutoff_utc"].to_numpy()})
        src = last_available(chain_long, tl)
        out[f"elo_{side}"] = _rating_from_source(src, chain_long, t["season"].to_numpy(), p)
        out[f"elo_{side}_stale"] = src["n_unseen"].to_numpy()
    adv = np.where(t["neutral_site"].fillna(False).astype(bool).to_numpy(), 0.0, p.home_adv)
    out["elo_diff"] = out["elo_home"] - out["elo_away"] + adv
    return out[["elo_home", "elo_away", "elo_diff", "elo_home_stale", "elo_away_stale"]]


def _rating_from_source(src: pd.DataFrame, chain_long: pd.DataFrame, target_season: np.ndarray, p: EloParams) -> np.ndarray:
    key = chain_long.set_index(["team", "game_id"])
    rating = np.full(len(src), p.init, dtype="float64")
    has = src["src_game_id"].notna().to_numpy()
    if has.any():
        idx = pd.MultiIndex.from_arrays([src.loc[has, "team"], src.loc[has, "src_game_id"]])
        post = key["post"].reindex(idx).to_numpy()
        src_season = key["season"].reindex(idx).to_numpy()
        post = np.where(src_season != target_season[has], post * (1 - p.revert) + p.init * p.revert, post)
        rating[has] = post
    return rating


register(name="elo", version="1", fn=elo_asof, tier="score",
         columns=("elo_home", "elo_away", "elo_diff", "elo_home_stale", "elo_away_stale"),
         description="v0 Elo (k=20, home advantage 55, season reversion 0.33, margin multiplier), as of the cutoff",
         why="Strong, simple baseline for team strength; the L0/B0 anchor")
