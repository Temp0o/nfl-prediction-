"""Leak-free pre-game features.

Every feature for a game uses only information available BEFORE kickoff:
Elo ratings, rolling averages of each team's *previous* games, rest, injury
report counts, QB changes, and (optionally) the betting market.

Outputs data/processed/features.csv (completed games) and
features_upcoming.csv (scheduled games).
"""
import warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "data" / "processed"

STAT_COLS = ["passing_epa", "rushing_epa", "allowed_passing_epa", "allowed_rushing_epa",
             "yards_per_attempt", "yards_per_carry", "turnovers", "takeaways",
             "sacks_suffered", "penalty_yards", "passing_first_downs", "rushing_first_downs"]


# ---------- Elo ----------
def add_elo(g: pd.DataFrame, k=20.0, home_adv=55.0, revert=0.33) -> pd.DataFrame:
    """Pre-game Elo with margin-of-victory multiplier; ratings regress to mean each season."""
    elo, last_season = {}, {}
    pre_h, pre_a = [], []
    for r in g.itertuples():
        for t in (r.home_team, r.away_team):
            if t not in elo:
                elo[t] = 1500.0
            if last_season.get(t) is not None and last_season[t] != r.season:
                elo[t] = elo[t] * (1 - revert) + 1500.0 * revert
            last_season[t] = r.season
        eh, ea = elo[r.home_team], elo[r.away_team]
        pre_h.append(eh); pre_a.append(ea)
        if pd.isna(r.home_score):
            continue
        adv = 0.0 if r.neutral_site else home_adv
        exp_h = 1 / (1 + 10 ** (-(eh + adv - ea) / 400))
        margin = r.home_score - r.away_score
        s_h = 1.0 if margin > 0 else 0.5 if margin == 0 else 0.0
        elo_diff = (eh + adv - ea) * (1 if margin >= 0 else -1)
        mult = np.log(abs(margin) + 1) * 2.2 / (elo_diff * 0.001 + 2.2)
        delta = k * mult * (s_h - exp_h)
        elo[r.home_team] += delta
        elo[r.away_team] -= delta
    g["elo_home"], g["elo_away"] = pre_h, pre_a
    g["elo_diff"] = g["elo_home"] - g["elo_away"] + np.where(g["neutral_site"] == 1, 0, home_adv)
    return g


# ---------- Rolling team form ----------
def team_long(g: pd.DataFrame) -> pd.DataFrame:
    """One row per team per game, from that team's perspective."""
    rows = []
    for side, opp in (("home", "away"), ("away", "home")):
        d = pd.DataFrame({"game_id": g["game_id"], "gameday": g["gameday"], "season": g["season"],
                          "team": g[f"{side}_team"],
                          "pts_for": g[f"{side}_score"], "pts_against": g[f"{opp}_score"]})
        for c in STAT_COLS:
            col = f"{side}_{c}"
            d[c] = g[col] if col in g else np.nan
        rows.append(d)
    return pd.concat(rows).sort_values(["team", "gameday", "game_id"]).reset_index(drop=True)


def add_rolling(g: pd.DataFrame, spans=(4, 12)) -> pd.DataFrame:
    t = team_long(g)
    cols = ["pts_for", "pts_against"] + STAT_COLS
    t["win"] = (t["pts_for"] > t["pts_against"]).astype(float).where(t["pts_for"].notna())
    cols.append("win")
    grp = t.groupby("team")
    feats = {}
    for span in spans:
        for c in cols:
            # shift(1): only games strictly before this one
            feats[f"{c}_ew{span}"] = grp[c].transform(lambda s: s.shift(1).ewm(span=span, min_periods=2).mean())
    feats["games_played_before"] = grp.cumcount()
    f = pd.concat([t[["game_id", "team"]], pd.DataFrame(feats)], axis=1)
    for side in ("home", "away"):
        s = f.rename(columns={"team": f"{side}_team", **{c: f"{side}_{c}" for c in feats}})
        g = g.merge(s, on=["game_id", f"{side}_team"], how="left")
    for span in spans:
        for c in cols:
            g[f"d_{c}_ew{span}"] = g[f"home_{c}_ew{span}"] - g[f"away_{c}_ew{span}"]
    return g


# ---------- QB change ----------
def add_qb_change(g: pd.DataFrame) -> pd.DataFrame:
    for side in ("home", "away"):
        g[f"{side}_qb_changed"] = 0
    long = pd.concat([
        g[["game_id", "gameday", "home_team", "home_qb_name"]].set_axis(["game_id", "gameday", "team", "qb"], axis=1).assign(side="home"),
        g[["game_id", "gameday", "away_team", "away_qb_name"]].set_axis(["game_id", "gameday", "team", "qb"], axis=1).assign(side="away"),
    ]).sort_values(["team", "gameday", "game_id"])
    long["prev_qb"] = long.groupby("team")["qb"].shift(1)
    long["changed"] = ((long["qb"] != long["prev_qb"]) & long["prev_qb"].notna() & long["qb"].notna()).astype(int)
    for side in ("home", "away"):
        m = long[long.side == side].set_index("game_id")["changed"]
        g[f"{side}_qb_changed"] = g["game_id"].map(m).fillna(0).astype(int)
    return g


def add_qb_rating(g: pd.DataFrame, k=8.0, home_adv=55.0) -> pd.DataFrame:
    """Per-QB rating learned from how much each team over/under-performs the team-Elo
    expectation when that QB starts. New QBs start at 0 (league-average replacement)."""
    qb, n = {}, {}
    ph, pa, nh, na = [], [], [], []
    for r in g.itertuples():
        hq, aq = r.home_qb_name, r.away_qb_name
        rh, ra = qb.get(hq, 0.0), qb.get(aq, 0.0)
        ph.append(rh); pa.append(ra); nh.append(n.get(hq, 0)); na.append(n.get(aq, 0))
        if pd.isna(r.home_score):
            continue
        adv = 0.0 if r.neutral_site else home_adv
        exp_h = 1 / (1 + 10 ** (-(r.elo_home + adv - r.elo_away + rh - ra) / 400))
        margin = r.home_score - r.away_score
        s_h = 1.0 if margin > 0 else 0.5 if margin == 0 else 0.0
        d = k * (s_h - exp_h) * np.log(abs(margin) + 1) * 0.9
        if isinstance(hq, str):
            qb[hq] = rh + d; n[hq] = n.get(hq, 0) + 1
        if isinstance(aq, str):
            qb[aq] = ra - d; n[aq] = n.get(aq, 0) + 1
    g["qb_home"], g["qb_away"] = ph, pa
    g["qb_diff"] = g["qb_home"] - g["qb_away"]
    g["qb_exp_diff"] = np.log1p(pd.Series(nh, index=g.index)) - np.log1p(pd.Series(na, index=g.index))
    g["elo_qb_diff"] = g["elo_diff"] + g["qb_diff"]
    return g


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    done = pd.read_csv(P / "games_enriched.csv", parse_dates=["gameday"])
    up = pd.read_csv(P / "games_upcoming.csv", parse_dates=["gameday"])
    allg = pd.concat([done, up], ignore_index=True).sort_values(["gameday", "game_id"]).reset_index(drop=True)
    allg = add_elo(allg)
    allg = add_qb_rating(allg)
    allg = add_rolling(allg)
    allg = add_qb_change(allg)
    allg["rest_diff"] = allg["home_rest"] - allg["away_rest"]
    allg["is_playoff"] = (allg["game_type"] != "REG").astype(int)
    # market-implied expected margin (home perspective); null-safe
    allg["market_margin"] = allg["spread_line"]
    for c in ["inj_out", "inj_out_qb", "inj_out_skill", "inj_out_ol"]:
        allg[f"d_{c}"] = allg[f"home_{c}"] - allg[f"away_{c}"]
    keep_stats = [c for c in allg.columns if c.startswith(("home_pts", "away_pts"))]
    played = allg["home_score"].notna()
    return allg[played].reset_index(drop=True), allg[~played].reset_index(drop=True)


if __name__ == "__main__":
    d, u = build()
    d.to_csv(P / "features.csv", index=False)
    u.to_csv(P / "features_upcoming.csv", index=False)
    print(d.shape, u.shape)
    print(d[["elo_diff", "d_passing_epa_ew12", "market_margin"]].describe().round(2).to_string())
