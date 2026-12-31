"""What the page shows about a game besides the forecasts: every score since 1999, season figures with ranks, quarterback lines, leaders, stadium, coaches, rest.

Context for the reader, never a forecast input, and it reads no betting line. For each game only earlier games count, so a finished week shows what was known before it was played.
"""
from __future__ import annotations

import pandas as pd

from ..config import Config
from ..data.pregame import PregameData
from ..data.settings import load_data_cfg

RETRACTABLE = {"ATL97", "DAL00", "HOU00", "IND00", "PHO00"}
ROUND = {"REG": "", "WC": "W", "DIV": "D", "CON": "C", "SB": "S"}
# key, what the page calls it, is more better?, how many decimals
FIGURES = (("points", "Points scored", True, 1), ("allowed", "Points allowed", False, 1), ("yards", "Yards gained", True, 0), ("yards_allowed", "Yards allowed", False, 0),
           ("pass_yards", "Passing yards", True, 0), ("rush_yards", "Rushing yards", True, 0), ("pass_value", "Value per pass play", True, 2), ("rush_value", "Value per run", True, 2),
           ("pass_value_allowed", "Value allowed per pass play", False, 2), ("rush_value_allowed", "Value allowed per run", False, 2), ("turnovers", "Turnovers won minus lost", True, 0), ("sacks", "Sacks made", True, 1),
           ("sacks_taken", "Sacks taken", False, 1), ("penalty_yards", "Penalty yards", False, 0))


def scores(games: pd.DataFrame) -> dict:
    """{season: {"start": first game day, "games": "week,away,home,away points,home points,day,flags;..."}}, oldest first. Flags: n neutral field, o overtime, W D C S the playoff round. No points yet: not played."""
    d = games.assign(day=pd.to_datetime(games["gameday"])).sort_values(["season", "day", "game_id"])
    out = {}
    for s, x in d.groupby("season"):
        start, rows = x["day"].min(), []
        for r in x.itertuples():
            played = r.is_played is True or r.is_played == 1
            pts = (f"{int(r.away_score)}", f"{int(r.home_score)}") if played else ("", "")
            flags = ("n" if r.neutral_site is True or r.neutral_site == 1 else "") + ("o" if played and r.overtime == 1 else "") + ROUND[r.game_type]
            rows.append(f"{int(r.week)},{r.away_team},{r.home_team},{pts[0]},{pts[1]},{(r.day - start).days},{flags}")
        out[str(int(s))] = {"start": f"{start:%Y-%m-%d}", "games": ";".join(rows)}
    return out


def season_figures(tg: pd.DataFrame) -> pd.DataFrame:
    """One row per team over the given games: per-game figures, efficiency per play (expected points), and ranks among the teams (1 is best)."""
    s = tg.groupby("team").sum(numeric_only=True)
    n = tg.groupby("team").size()
    f = pd.DataFrame({"games": n, "points": s["points_for"] / n, "allowed": s["points_against"] / n,
                      "yards": (s["off_pass_yards"] - s["off_sack_yards_lost"] + s["off_rush_yards"]) / n, "yards_allowed": (s["def_pass_yards"] - s["def_sack_yards_lost"] + s["def_rush_yards"]) / n,
                      "pass_yards": (s["off_pass_yards"] - s["off_sack_yards_lost"]) / n, "rush_yards": s["off_rush_yards"] / n,
                      "pass_value": s["off_dropback_epa_sum"] / s["off_dropback_n"], "rush_value": s["off_rush_epa_sum"] / s["off_rush_n"],
                      "pass_value_allowed": s["def_dropback_epa_sum"] / s["def_dropback_n"], "rush_value_allowed": s["def_rush_epa_sum"] / s["def_rush_n"],
                      "turnovers": s["def_interceptions"] + s["def_fumbles_lost"] - s["off_interceptions"] - s["off_fumbles_lost"],
                      "sacks": s["def_sacks"] / n, "sacks_taken": s["off_sacks"] / n, "penalty_yards": s["penalty_yards"] / n})
    for k, _, more, _ in FIGURES:
        f[k + "_rank"] = f[k].rank(ascending=not more, method="min")
    return f


def split(tg: pd.DataFrame, team: str, home: bool) -> dict:
    x = tg[(tg["team"] == team) & (tg["is_home"].astype(bool) == home) & ~tg["neutral_site"].astype(bool)]
    m = x["points_for"] - x["points_against"]
    return {"won": int((m > 0).sum()), "lost": int((m < 0).sum()), "tied": int((m == 0).sum())}


def quarterback(qg: pd.DataFrame, names: pd.DataFrame, name: str | None, team: str) -> dict | None:
    """This season's passing line of the player the forecast expects, found by name (the saved forecast keeps the name only)."""
    ids = names.index[names["display_name"] == name] if name else []
    x = qg[qg["qb_id"].isin(ids)]
    if not len(x):
        return None
    if x["qb_id"].nunique() > 1:                                                  # two players of one name: the one who has played for this team
        here = x[x["team"] == team]["qb_id"].unique()
        if len(here) != 1:
            return None
        x = x[x["qb_id"] == here[0]]
    s = x.sum(numeric_only=True)
    if s["attempts"] < 1:
        return None
    return {"teams": int(x["team"].nunique()), "games": int(len(x)), "starts": int(x["started"].astype(bool).sum()), "completions": int(s["completions"]), "attempts": int(s["attempts"]), "yards": int(s["pass_yards"]), "td": int(s["pass_td"]),
            "int": int(s["interceptions"]), "sacks": int(s["sacks"]), "value": round(float(s["epa_sum"] / s["epa_n"]), 3) if s["epa_n"] else None}


def player_games(cfg: Config, season: int, names: pd.DataFrame) -> pd.DataFrame:
    """Rushing and receiving per player and game from the season's play-by-play."""
    path = load_data_cfg(cfg).raw_dir / "pbp" / f"play_by_play_{season}.csv.gz"
    use = ["game_id", "posteam", "two_point_attempt", "rusher_player_id", "receiver_player_id", "rushing_yards", "receiving_yards", "rush_touchdown", "pass_touchdown", "complete_pass"]
    p = pd.read_csv(path, usecols=use, dtype={"rusher_player_id": "string", "receiver_player_id": "string", "posteam": "string", "game_id": "string"})
    p = p[p["two_point_attempt"] != 1]
    r = p[p["rusher_player_id"].notna()].groupby(["game_id", "posteam", "rusher_player_id"]).agg(n=("rushing_yards", "size"), yards=("rushing_yards", "sum"), td=("rush_touchdown", "sum")).reset_index().rename(columns={"rusher_player_id": "id"})
    c = p[p["receiver_player_id"].notna()].groupby(["game_id", "posteam", "receiver_player_id"]).agg(n=("complete_pass", "sum"), yards=("receiving_yards", "sum"), td=("pass_touchdown", "sum")).reset_index().rename(columns={"receiver_player_id": "id"})
    out = pd.concat([r.assign(kind="run"), c.assign(kind="catch")]).rename(columns={"posteam": "team"})
    out["name"] = out["id"].map(names["display_name"])
    return out


def leaders(pl: pd.DataFrame, team: str) -> list[dict]:
    """The team's leading runner and its two leading receivers over the given games."""
    out = []
    for kind, k in (("run", 1), ("catch", 2)):
        x = pl[(pl["team"] == team) & (pl["kind"] == kind)]
        if not len(x):
            continue
        x = x.groupby(["id", "name"]).agg(games=("game_id", "nunique"), n=("n", "sum"), yards=("yards", "sum"), td=("td", "sum")).reset_index()
        out += [{"kind": kind, "name": r.name, "games": int(r.games), "n": int(r.n), "yards": int(r.yards), "td": int(r.td)} for r in x.nlargest(k, ["yards", "n"]).itertuples(index=False)]
    return out


def held(pg: PregameData, games: pd.DataFrame) -> list[dict]:
    """How much is on file and how far back it goes. `used`: whether the football model uses it (yes, for quarterbacks only, or tested without gain)."""
    inj = pg.research_table("injury_report")                                        # only counted, never used
    snaps, qb, tg = (pg.table(t) for t in ("player_game_snaps", "qb_game", "team_game"))
    done = games[games["is_played"].fillna(False).astype(bool)]
    span = lambda d: [int(d["season"].min()), int(d["season"].max())]  # noqa: E731
    return [{"what": "Final scores", "rows": len(done), "seasons": span(done), "used": "yes"}, {"what": "Plays, added up per team and game", "rows": int(done["pbp_n_plays"].fillna(0).sum()), "seasons": span(tg), "used": "yes"},
            {"what": "Quarterback games", "rows": len(qb), "seasons": span(qb), "used": "yes"}, {"what": "Injury report entries", "rows": len(inj), "seasons": span(inj), "used": "quarterbacks"},
            {"what": "Playing time per player and game", "rows": len(snaps), "seasons": span(snaps), "used": "tested"},
            {"what": "Weather measured at games", "rows": int(done["temp"].notna().sum()), "seasons": span(done[done["temp"].notna()]), "used": "tested"}]


def gather(cfg: Config, wanted: list[dict], season: int) -> dict:
    """{"games": {game_id: facts}, "scores": every game since 1999, "held": what is on file, "figures": labels}. `wanted`: the page's games, with `teams` where the forecast named a quarterback."""
    pg = PregameData(cfg, load_data_cfg(cfg))
    games, tg, qg, names = pg.table("dim_game"), pg.table("team_game"), pg.table("qb_game"), pg.table("dim_player").drop_duplicates("gsis_id").set_index("gsis_id")
    kick = pd.to_datetime(games["kickoff_utc"], utc=True)
    info = games.assign(kick=kick).set_index("game_id")
    tg, qg = tg[tg["season"] == season], qg[qg["season"] == season]
    pl = player_games(cfg, season, names)
    out, cache = {}, {}
    for g in wanted:
        gid = g["game_id"]
        if gid not in info.index:
            continue
        i, t0 = info.loc[gid], pd.Timestamp(g["kickoff_utc"])
        before = set(info.index[(info["season"] == season) & (info["kick"] < t0)])
        key = len(before)
        if key not in cache:
            cache[key] = (tg[tg["game_id"].isin(before)], qg[qg["game_id"].isin(before)], pl[pl["game_id"].isin(before)])
            cache[key] += (season_figures(cache[key][0]) if len(cache[key][0]) else None,)
        a, q, p, f = cache[key]
        text = lambda v: None if pd.isna(v) else str(v)  # noqa: E731
        num = lambda v: None if pd.isna(v) else round(float(v), 1)  # noqa: E731
        played = bool(i["is_played"]) if not pd.isna(i["is_played"]) else False
        roof = "retractable" if i["stadium_id"] in RETRACTABLE and not played else text(i["roof"])
        x = {"roof": roof, "surface": text(i["surface"]), "referee": text(i["referee"]), "temp": num(i["temp"]) if played else None, "wind": num(i["wind"]) if played else None, "round": ROUND[i["game_type"]]}
        for s, team in (("home", g["home"]), ("away", g["away"])):
            fig = None
            if f is not None and team in f.index:
                r = f.loc[team]
                fig = {"games": int(r["games"]), **{k: [round(float(r[k]), d), int(r[k + "_rank"])] for k, _, _, d in FIGURES}}
            x[s] = {"coach": text(i[f"{s}_coach"]), "rest": None if pd.isna(i[f"{s}_rest"]) else int(i[f"{s}_rest"]), "split": split(a, team, s == "home"), "figures": fig,
                    "qb": quarterback(q, names, ((g.get("teams") or {}).get(s, {}).get("quarterback") or {}).get("name"), team), "leaders": leaders(p, team)}
        out[gid] = x
    return {"games": out, "scores": scores(games), "held": held(pg, games), "figures": [[k, label, more, d] for k, label, more, d in FIGURES]}
