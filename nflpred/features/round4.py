"""Round 4 candidate features (experiments only: not registered, not used by any live model).

Every function takes a `BuildContext` and returns one row per target game, indexed by game_id. Results reach a feature only through
`available_prefix` or the ratings machinery, i.e. only if they were available strictly before the target's cutoff. The game being predicted
contributes schedule facts only (teams, date, venue, rest). See docs/research/PREREG_ROUND4_2026-12-30.md for why each exists.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .elo import elo_chain
from .pit import BuildContext, available_prefix, to_ns
from .ratings import Obs, RatingSpec, _sorted, frozen_specs, margin_observations, offdef_observations, ratings_table, team_index

ELO_POINTS = 25.0                 # Elo points per point of margin, the usual conversion
FORM_WINDOWS = (3, 5, 8, 10)
FORM_MAX_AGE_DAYS = 400           # "last k games" never reaches back more than about a season
DAY_NS = 86_400 * 10 ** 9

# Venue codes start with a city; distances only need the city. (latitude, longitude, time zone)
CITIES = {
    "ATL": (33.76, -84.40, "America/New_York"), "BAL": (39.28, -76.62, "America/New_York"), "BOS": (42.09, -71.26, "America/New_York"),
    "BRG": (30.41, -91.18, "America/Chicago"), "BUF": (42.77, -78.79, "America/New_York"), "CAR": (35.23, -80.85, "America/New_York"),
    "CHI": (41.86, -87.62, "America/Chicago"), "CIN": (39.10, -84.52, "America/New_York"), "CLE": (41.51, -81.70, "America/New_York"),
    "DAL": (32.75, -97.09, "America/Chicago"), "DEN": (39.74, -105.02, "America/Denver"), "DET": (42.34, -83.05, "America/New_York"),
    "GNB": (44.50, -88.06, "America/Chicago"), "HOU": (29.68, -95.41, "America/Chicago"), "IND": (39.76, -86.16, "America/Indiana/Indianapolis"),
    "JAX": (30.32, -81.64, "America/New_York"), "KAN": (39.05, -94.48, "America/Chicago"), "LAX": (33.95, -118.34, "America/Los_Angeles"),
    "LON": (51.56, -0.28, "Europe/London"), "MEX": (19.30, -99.15, "America/Mexico_City"), "MIA": (25.96, -80.24, "America/New_York"),
    "MIN": (44.97, -93.26, "America/Chicago"), "NAS": (36.17, -86.77, "America/Chicago"), "NOR": (29.95, -90.08, "America/Chicago"),
    "NYC": (40.81, -74.07, "America/New_York"), "OAK": (37.75, -122.20, "America/Los_Angeles"), "PHI": (39.90, -75.17, "America/New_York"),
    "PHO": (33.53, -112.26, "America/Phoenix"), "PIT": (40.45, -80.02, "America/New_York"), "SAN": (29.42, -98.48, "America/Chicago"),
    "SDG": (32.78, -117.12, "America/Los_Angeles"), "SEA": (47.60, -122.33, "America/Los_Angeles"), "SFO": (37.40, -121.97, "America/Los_Angeles"),
    "STL": (38.63, -90.19, "America/Chicago"), "TAM": (27.98, -82.50, "America/New_York"), "VEG": (36.09, -115.18, "America/Los_Angeles"),
    "WAS": (38.91, -76.86, "America/New_York"), "FRA": (50.07, 8.65, "Europe/Berlin"), "GER": (48.22, 11.62, "Europe/Berlin"),
    "MUN": (48.22, 11.62, "Europe/Berlin"), "MAD": (40.45, -3.69, "Europe/Madrid"), "MEL": (-37.82, 144.98, "Australia/Melbourne"),
    "PAR": (48.92, 2.36, "Europe/Paris"), "RIO": (-22.91, -43.23, "America/Sao_Paulo"), "SAO": (-23.55, -46.47, "America/Sao_Paulo"),
}


# ------------------------------------------------------------------ each team's past games, seen from the team
def _team_past(ctx: BuildContext) -> pd.DataFrame:
    """One row per (team, played game): margin, margin beyond what the two pregame Elo ratings implied, EPA per play for and against."""
    if "r4_team_past" in ctx.scratch:
        return ctx.scratch["r4_team_past"]
    h = ctx.history
    chain = elo_chain(h)
    adv = np.where(h["neutral_site"].fillna(False).astype(bool), 0.0, 55.0)
    pre_h, pre_a = chain["pre_home"].reindex(h["game_id"]).to_numpy(), chain["pre_away"].reindex(h["game_id"]).to_numpy()
    margin = (h["home_score"].astype("float64") - h["away_score"].astype("float64")).to_numpy()
    resid = margin - (pre_h + adv - pre_a) / ELO_POINTS
    base = {"game_id": h["game_id"].to_numpy(), "season": h["season"].astype("int64").to_numpy(), "kickoff_utc": h["kickoff_utc"].to_numpy(),
            "known_at": h["stats_available_at"].to_numpy(), "neutral": h["neutral_site"].fillna(False).astype(bool).to_numpy()}
    home = pd.DataFrame({**base, "team": h["home_team"].to_numpy(), "opp": h["away_team"].to_numpy(), "is_home": True, "margin": margin, "resid": resid,
                         "opp_elo": pre_a, "coach": h["home_coach"].to_numpy()})
    away = pd.DataFrame({**base, "team": h["away_team"].to_numpy(), "opp": h["home_team"].to_numpy(), "is_home": False, "margin": -margin, "resid": -resid,
                         "opp_elo": pre_h, "coach": h["away_coach"].to_numpy()})
    out = pd.concat([home, away], ignore_index=True)
    if ctx.team_game is not None:
        t = ctx.team_game
        f = lambda c: t[c].astype("float64")  # noqa: E731
        epa = pd.DataFrame({"game_id": t["game_id"], "team": t["team"],
                            "epa_net": (f("off_dropback_epa_sum") + f("off_rush_epa_sum")) / (f("off_dropback_n") + f("off_rush_n"))
                            - (f("def_dropback_epa_sum") + f("def_rush_epa_sum")) / (f("def_dropback_n") + f("def_rush_n"))})
        out = out.merge(epa, on=["game_id", "team"], how="left", validate="1:1")
    else:
        out["epa_net"] = np.nan
    ctx.scratch["r4_team_past"] = out
    return out


def _side_targets(ctx: BuildContext, side: str) -> pd.DataFrame:
    t = ctx.targets
    return pd.DataFrame({"game_id": t["game_id"].to_numpy(), "team": t[f"{side}_team"].to_numpy(), "kickoff_utc": t["kickoff_utc"].to_numpy(),
                         "cutoff_utc": t["cutoff_utc"].to_numpy()})


def _last_k_mean(chain: pd.DataFrame, targets: pd.DataFrame, cols: list[str], k: int, max_age_days: float | None = FORM_MAX_AGE_DAYS,
                 min_games: int = 1) -> pd.DataFrame:
    """Mean of each column over the last k usable games of the target's team (NaN if fewer than min_games)."""
    cs, r = available_prefix(chain, targets, "team")
    kick, tk = to_ns(cs["kickoff_utc"]), to_ns(targets["kickoff_utc"])
    vals = {c: cs[c].to_numpy(dtype="float64", na_value=np.nan) for c in cols}
    out = {c: np.full(len(targets), np.nan) for c in cols}
    for i, (s, na) in enumerate(zip(r["start"].to_numpy(), r["n_avail"].to_numpy())):
        lo, hi = s + max(0, na - k), s + na
        if max_age_days is not None:
            while lo < hi and tk[i] - kick[lo] > max_age_days * DAY_NS:
                lo += 1
        if hi - lo < min_games:
            continue
        for c in cols:
            v = vals[c][lo:hi]
            v = v[np.isfinite(v)]
            if len(v) >= min_games:
                out[c][i] = v.mean()
    return pd.DataFrame(out, index=targets["game_id"].to_numpy())


def form(ctx: BuildContext, k: int) -> pd.DataFrame:
    """Home minus away: last-k mean of margin beyond expectation (opponent-adjusted form) and of net EPA per play."""
    past = _team_past(ctx)
    s = {side: _last_k_mean(past, _side_targets(ctx, side), ["resid", "epa_net"], k) for side in ("home", "away")}
    return pd.DataFrame({f"form{k}_resid": s["home"]["resid"] - s["away"]["resid"], f"form{k}_epa": s["home"]["epa_net"] - s["away"]["epa_net"]})


def venue_split(ctx: BuildContext) -> pd.DataFrame:
    """Does this home team do better at home, and this away team worse away, than their ratings and the usual home edge say?"""
    past = _team_past(ctx)
    past = past[~past["neutral"]]
    h = _last_k_mean(past[past["is_home"]], _side_targets(ctx, "home"), ["resid"], 12, max_age_days=800, min_games=4)["resid"]
    a = _last_k_mean(past[~past["is_home"]], _side_targets(ctx, "away"), ["resid"], 12, max_age_days=800, min_games=4)["resid"]
    return pd.DataFrame({"split_home": h, "split_away": a})


def versus_strength(ctx: BuildContext) -> pd.DataFrame:
    """Home minus away: margin beyond expectation in the last 8 games against above-average, and against below-average, opponents."""
    past = _team_past(ctx)
    out = {}
    for name, sub in (("strong", past[past["opp_elo"] >= 1500.0]), ("weak", past[past["opp_elo"] < 1500.0])):
        s = {side: _last_k_mean(sub, _side_targets(ctx, side), ["resid"], 8, min_games=2)["resid"] for side in ("home", "away")}
        out[f"vs_{name}"] = s["home"] - s["away"]
    return pd.DataFrame(out)


def head_to_head(ctx: BuildContext) -> pd.DataFrame:
    """Shrunken mean margin beyond expectation of the home team over the last 6 meetings of the pair in four years (0 if they have not met)."""
    past = _team_past(ctx).copy()
    past["team"] = past["team"] + "|" + past["opp"]
    t = ctx.targets
    tt = _side_targets(ctx, "home")
    tt["team"] = (t["home_team"] + "|" + t["away_team"]).to_numpy()
    cs, r = available_prefix(past, tt, "team")
    kick, tk, v = to_ns(cs["kickoff_utc"]), to_ns(tt["kickoff_utc"]), cs["resid"].to_numpy()
    out = np.zeros(len(tt))
    for i, (s, na) in enumerate(zip(r["start"].to_numpy(), r["n_avail"].to_numpy())):
        sel = [v[j] for j in range(s + max(0, na - 6), s + na) if tk[i] - kick[j] <= 1461 * DAY_NS]
        out[i] = sum(sel) / (len(sel) + 3.0)
    return pd.DataFrame({"h2h_resid": out}, index=tt["game_id"].to_numpy())


def coaching(ctx: BuildContext) -> pd.DataFrame:
    """Tenure of the coach of each team's latest completed game (games with that team, log), and whether it is his first season there.
    The coach of the game itself is recorded with the result, so it is not used; a week-1 debut therefore still shows the previous coach."""
    past = _team_past(ctx).sort_values(["team", "kickoff_utc"], kind="stable").reset_index(drop=True)
    past["n_with"] = past.groupby(["team", "coach"]).cumcount() + 1
    past["first_season"] = past.groupby(["team", "coach"])["season"].transform("min")
    past["debut"] = ((past["season"] == past["first_season"]) & (past["season"] > int(past["season"].min()))).astype("float64")
    past["log_n"] = np.log1p(past["n_with"].astype("float64"))
    s = {side: _last_k_mean(past, _side_targets(ctx, side), ["log_n", "debut"], 1) for side in ("home", "away")}
    return pd.DataFrame({"coach_tenure_diff": s["home"]["log_n"] - s["away"]["log_n"], "coach_debut_home": s["home"]["debut"],
                         "coach_debut_away": s["away"]["debut"]})


# ------------------------------------------------------------------ travel (schedule facts only)
def _miles(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    la1, lo1, la2, lo2 = (np.radians(x) for x in (a[:, 0], a[:, 1], b[:, 0], b[:, 1]))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(h))


def _city(stadium_id: str) -> str:
    c = str(stadium_id)[:3]
    if c not in CITIES:
        raise KeyError(f"no location for venue {stadium_id!r}: add its city to CITIES")
    return c


def travel(ctx: BuildContext) -> pd.DataFrame:
    """Thousands of miles to the venue for each team, time zones the away team crosses (east positive), a body-clock flag for early kickoffs, and
    whether the away team also played away the week before. A team's base is the venue of most of its non-neutral home games that season."""
    t = ctx.targets.reset_index(drop=True)
    homes = t[~t["neutral_site"].fillna(False).astype(bool)]
    base = homes.groupby(["home_team", "season"])["stadium_id"].agg(lambda s: s.mode().iloc[0]).to_dict()
    latest = {team: base[(team, s)] for team, s in sorted(base, key=lambda k: k[1])}
    venue = [_city(x) for x in t["stadium_id"]]
    own = {side: [_city(base.get((tm, s), latest.get(tm))) for tm, s in zip(t[f"{side}_team"], t["season"])] for side in ("home", "away")}
    xy = lambda cs: np.array([CITIES[c][:2] for c in cs], dtype="float64")  # noqa: E731
    kick = t["kickoff_utc"].dt.tz_convert("UTC")
    off = lambda c, k: k.astimezone(ZoneInfo(CITIES[c][2])).utcoffset().total_seconds() / 3600  # noqa: E731
    shift = np.array([off(v, k) - off(o, k) for v, o, k in zip(venue, own["away"], kick)])
    body = np.array([k.astimezone(ZoneInfo(CITIES[o][2])).hour for o, k in zip(own["away"], kick)])
    prev: dict[str, tuple] = {}
    streak = np.zeros(len(t))
    for i in np.argsort(to_ns(t["kickoff_utc"]), kind="stable"):
        s, aw, ho = int(t.at[i, "season"]), t.at[i, "away_team"], t.at[i, "home_team"]
        streak[i] = float(prev.get(aw) == (s, "away"))
        prev[aw], prev[ho] = (s, "away"), (s, "home")
    return pd.DataFrame({"travel_away_kmi": _miles(xy(own["away"]), xy(venue)) / 1000, "travel_home_kmi": _miles(xy(own["home"]), xy(venue)) / 1000,
                         "tz_shift_away": shift, "early_body_clock_away": ((shift >= 2) & (body <= 11)).astype("float64"),
                         "away_second_straight_road": streak}, index=t["game_id"].to_numpy())


def late_season(frame: pd.DataFrame) -> pd.DataFrame:
    """Interactions with the calendar, from columns already in the frame: does rating information count more late or in the playoffs?"""
    late = np.clip((frame["week"].to_numpy(float) - 9.0) / 8.0, -1, 1)
    return pd.DataFrame({"elo_x_late": frame["elo_diff"].to_numpy() * late / 100, "elo_x_playoff": frame["elo_diff"].to_numpy() * frame["is_playoff"].to_numpy() / 100,
                         "margin_x_late": frame["score_margin_edge"].to_numpy() * late / 10}, index=frame["game_id"].to_numpy())


# ------------------------------------------------------------------ ratings on statistics that team_game does not hold
EXTRA_COLUMNS = ("game_id", "posteam", "defteam", "third_down_converted", "third_down_failed", "fourth_down_converted", "fourth_down_failed", "fixed_drive",
                 "drive_inside20", "fixed_drive_result", "special", "epa", "qb_dropback", "sack", "qb_hit")


def extra_team_game(path: Path) -> pd.DataFrame:
    """Per team-game offence: conversions on third and fourth down, red-zone trips and touchdowns, pressures (sack or hit) and special-teams EPA."""
    p = pd.read_csv(path, usecols=list(EXTRA_COLUMNS), low_memory=False)
    p = p[p["posteam"].notna()]
    n = lambda c: pd.to_numeric(p[c], errors="coerce").fillna(0.0)  # noqa: E731
    key = [p["game_id"], p["posteam"]]
    att = n("third_down_converted") + n("third_down_failed") + n("fourth_down_converted") + n("fourth_down_failed")
    conv = n("third_down_converted") + n("fourth_down_converted")
    db = n("qb_dropback")
    press = ((n("sack") + n("qb_hit")) > 0).astype("float64") * db
    out = pd.DataFrame({"late_down_n": att.groupby(key).sum(), "late_down_conv": conv.groupby(key).sum(), "press_db": db.groupby(key).sum(), "press_n": press.groupby(key).sum()})
    if pd.to_numeric(p["qb_hit"], errors="coerce").notna().sum() == 0 or n("qb_hit").sum() == 0:
        out["press_n"] = np.nan                                                     # hits not recorded that season: unknown, not zero
    d = p[(n("drive_inside20") == 1)].drop_duplicates(["game_id", "posteam", "fixed_drive"])
    dk = [d["game_id"], d["posteam"]]
    out["rz_trips"] = d.groupby(dk).size().reindex(out.index).fillna(0.0)
    out["rz_td"] = (d["fixed_drive_result"] == "Touchdown").groupby(dk).sum().reindex(out.index).fillna(0.0)
    st = p[n("special") == 1]
    e = pd.to_numeric(st["epa"], errors="coerce").fillna(0.0)
    own = e.groupby([st["game_id"], st["posteam"]]).sum()
    opp = e.groupby([st["game_id"], st["defteam"]]).sum()
    out["st_epa_net"] = own.reindex(out.index).fillna(0.0) - opp.reindex(out.index).fillna(0.0)
    out.index.names = ["game_id", "team"]
    return out.reset_index()


RATE_RECIPES = {"late_down": ("late_down_conv", "late_down_n", 30.0), "red_zone": ("rz_td", "rz_trips", 15.0), "pressure": ("press_n", "press_db", 150.0)}


def rate_rating(ctx: BuildContext, extra: pd.DataFrame, name: str) -> pd.DataFrame:
    """Opponent-adjusted offence and defence ratings for a rate, with F2's frozen decay and a penalty in the rate's own attempts."""
    num, den, lam = RATE_RECIPES[name]
    tg = ctx.team_game[["game_id", "team", "opponent", "season", "is_home", "neutral_site"]].merge(extra[["game_id", "team", num, den]], on=["game_id", "team"], how="inner")
    fake = tg.assign(off_dropback_epa_sum=tg[num], off_dropback_n=tg[den])
    spec = replace(frozen_specs(ctx.p2)["pass_epa"], name=name, recipe="pass_epa", lam=lam)
    tidx = team_index(ctx.targets)
    obs = offdef_observations(replace(ctx, team_game=fake), "pass_epa", "stats", tidx)
    return ratings_table(obs, spec, ctx.targets, tidx)[[f"{name}_edge"]]


def special_teams(ctx: BuildContext, extra: pd.DataFrame) -> pd.DataFrame:
    h = ctx.history.merge(extra[["game_id", "team", "st_epa_net"]], left_on=["game_id", "home_team"], right_on=["game_id", "team"], how="inner")
    tidx = team_index(ctx.targets)
    obs = _sorted(Obs(h["game_id"].to_numpy(), h["season"].astype("int64").to_numpy(), to_ns(h["kickoff_utc"]), to_ns(h["stats_available_at"]),
                      h["home_team"].map(tidx).to_numpy("int64"), h["away_team"].map(tidx).to_numpy("int64"),
                      np.where(h["neutral_site"].fillna(False).astype(bool), 0.0, 1.0), h["st_epa_net"].to_numpy("float64"), np.ones(len(h))))
    spec = RatingSpec("special", "margin", "margin", "stats", 365.0, 1.0, 18.0)
    return ratings_table(obs, spec, ctx.targets, tidx)[["special_edge"]]


# ------------------------------------------------------------------ Spec A and Spec B of the round-3 research note
def kalman(ctx: BuildContext) -> pd.DataFrame:
    """Bayesian state-space margin ratings with uncertainty (Spec A; constants as published by shaanpatel-data/nfl-pricing-engine, MIT, tuned by
    its author on 2002-2011, so 2009-2011 is not clean for it). kal_z is the expected margin in units of its full predictive sd."""
    obs_var, carry, season_sd, init_sd, sd_margin = 13.0 ** 2, 0.709, 3.733, 27.71, 12.925
    tidx = team_index(ctx.targets)
    n = len(tidx)
    o = margin_observations(ctx, tidx)
    t = ctx.targets
    C = np.eye(n) - 1.0 / n
    m = np.zeros(n + 1)
    m[n] = 2.5
    P = np.zeros((n + 1, n + 1))
    P[:n, :n] = init_sd ** 2 * C
    P[n, n] = 1.0
    cut, seas = to_ns(t["cutoff_utc"]), t["season"].astype("int64").to_numpy()
    hi, ai = t["home_team"].map(tidx).to_numpy(), t["away_team"].map(tidx).to_numpy()
    neu = t["neutral_site"].fillna(False).astype(bool).to_numpy()
    mu, sd = np.full(len(t), np.nan), np.full(len(t), np.nan)
    state_season, j = int(seas.min()), 0

    def roll(s):
        nonlocal state_season, m, P
        while state_season < s:
            m[:n] *= carry
            P[:n, :n] = carry ** 2 * P[:n, :n] + season_sd ** 2 * C
            P[:n, n] *= carry
            P[n, :n] *= carry
            P[n, n] += 0.25
            state_season += 1
    for i in np.argsort(cut, kind="stable"):
        while j < len(o.y) and o.avail_ns[j] < cut[i]:
            roll(int(o.season[j]))
            x = np.zeros(n + 1)
            x[o.a[j]], x[o.b[j]], x[n] = 1.0, -1.0, o.h[j]
            Px = P @ x
            K = Px / (x @ Px + obs_var)
            m += K * (o.y[j] - x @ m)
            P -= np.outer(K, Px)
            P = (P + P.T) / 2
            j += 1
        roll(int(seas[i]))
        x = np.zeros(n + 1)
        x[hi[i]], x[ai[i]], x[n] = 1.0, -1.0, 0.0 if neu[i] else 1.0
        mu[i], sd[i] = x @ m, np.sqrt(sd_margin ** 2 + x @ P @ x)
    return pd.DataFrame({"kal_mu": mu, "kal_sd": sd, "kal_z": mu / sd}, index=t["game_id"].to_numpy())


def cleaned_margin(ctx: BuildContext, points: float = 2.262) -> pd.DataFrame:
    """Spec B: F1 refitted on past margins with the effect of a backup quarterback removed. Uses the realised starter of PAST games only."""
    h = ctx.history.sort_values("kickoff_utc", kind="stable").reset_index(drop=True)
    counts: dict[tuple, dict] = {}
    back = {"home": np.zeros(len(h)), "away": np.zeros(len(h))}
    for i in range(len(h)):
        for side in ("home", "away"):
            c = counts.setdefault((h.at[i, f"{side}_team"], int(h.at[i, "season"])), {})
            q = h.at[i, f"{side}_qb_id"]
            if sum(c.values()) >= 2 and isinstance(q, str):
                back[side][i] = float(q != max(sorted(c), key=c.get))
            if isinstance(q, str):
                c[q] = c.get(q, 0) + 1
    adj = h.copy()
    adj["home_score"] = adj["home_score"].astype("float64") + points * (back["home"] - back["away"])
    c2 = replace(ctx, history=adj)
    tidx = team_index(ctx.targets)
    return ratings_table(margin_observations(c2, tidx), replace(frozen_specs(ctx.p2)["score_margin"], name="clean_margin"), ctx.targets, tidx)[["clean_margin_edge"]]


def luck_margin(ctx: BuildContext, points: float = 2.4) -> pd.DataFrame:
    """F1 refitted on past margins with `points` removed per net turnover, because turnover margin barely repeats. Statistics-tier availability."""
    tg = ctx.team_game
    give = (tg["off_interceptions"].astype("float64") + tg["off_fumbles_lost"].astype("float64")).groupby([tg["game_id"], tg["team"]]).sum()
    h = ctx.history.copy()
    of = lambda side: give.reindex(pd.MultiIndex.from_arrays([h["game_id"], h[f"{side}_team"]])).to_numpy()  # noqa: E731
    net = np.nan_to_num(of("away") - of("home"))                                      # turnovers the home team gained; unknown counts as none
    h["home_score"] = h["home_score"].astype("float64") - points * net
    h["score_available_at"] = h["stats_available_at"]
    tidx = team_index(ctx.targets)
    spec = replace(frozen_specs(ctx.p2)["score_margin"], name="luck_margin")
    return ratings_table(margin_observations(replace(ctx, history=h), tidx), spec, ctx.targets, tidx)[["luck_margin_edge"]]


def qb_change(ctx: BuildContext) -> pd.DataFrame:
    """The expected quarterback's value minus the value of the quarterbacks who started the games behind the team's rating (weights: F1's frozen decay).
    F9 says how good the expected starter is; this says how far he differs from what the rating already contains."""
    from . import qb
    spec = frozen_specs(ctx.p2)["score_margin"]
    q = ctx.qb_game
    started = q[q["started"].fillna(False).astype(bool)][["game_id", "team", "qb_id"]]
    chain = started.merge(ctx.history[["game_id", "season", "kickoff_utc", "stats_available_at"]], on="game_id", how="inner", validate="m:1").rename(columns={"stats_available_at": "known_at"})
    mix = qb.expected_starter_mixture(ctx).set_index(["game_id", "side"])["e_value"]
    out = {}
    for side in ("home", "away"):
        tt = _side_targets(ctx, side)
        cs, r = available_prefix(chain, tt, "team")
        kick, tk, who, seas = to_ns(cs["kickoff_utc"]), to_ns(tt["kickoff_utc"]), cs["qb_id"].to_numpy(), cs["season"].to_numpy(int)
        ts = ctx.targets["season"].astype(int).to_numpy()
        row, ids, wts = [], [], []
        for i, (s, na) in enumerate(zip(r["start"].to_numpy(), r["n_avail"].to_numpy())):
            acc: dict = {}
            for j in range(s + na - 1, s - 1, -1):
                if ts[i] - seas[j] > spec.max_seasons_back:
                    break
                acc[who[j]] = acc.get(who[j], 0.0) + 2.0 ** (-(tk[i] - kick[j]) / DAY_NS / spec.half_life_days)
            for k, w in acc.items():
                row.append(i), ids.append(k), wts.append(w)
        v = qb.value_lookup(ctx, ids, tt["cutoff_utc"].iloc[row])["value"].to_numpy()
        row, wts = np.array(row, dtype=int), np.array(wts)
        ok = np.isfinite(v)
        num, den = np.bincount(row[ok], wts[ok] * v[ok], minlength=len(tt)), np.bincount(row[ok], wts[ok], minlength=len(tt))
        built = np.divide(num, den, out=np.full(len(tt), np.nan), where=den > 0)
        out[side] = mix.reindex(pd.MultiIndex.from_arrays([tt["game_id"], np.full(len(tt), side)])).to_numpy() - built
    return pd.DataFrame({"qb_change_diff": out["home"] - out["away"]}, index=ctx.targets["game_id"].to_numpy())


def _past_starter_values(ctx: BuildContext) -> pd.DataFrame:
    """For every PLAYED game, the value of each side's realised starter as it was known at that game's own cutoff. Indexed by game_id."""
    from . import qb
    q = ctx.qb_game
    st = q[q["started"].fillna(False).astype(bool)].drop_duplicates(["game_id", "team"]).set_index(["game_id", "team"])["qb_id"]
    t = ctx.targets[["game_id", "cutoff_utc", "home_team", "away_team"]]
    t = t[t["game_id"].isin(ctx.history["game_id"])]
    out = {}
    for side in ("home", "away"):
        ids = st.reindex(pd.MultiIndex.from_arrays([t["game_id"], t[f"{side}_team"]])).to_numpy(dtype=object)
        out[side] = qb.value_lookup(ctx, ids, t["cutoff_utc"])["value"].to_numpy()
    return pd.DataFrame(out, index=t["game_id"].to_numpy())


def qb_neutral_rating(ctx: BuildContext, lam_qb: float = 10.0) -> pd.DataFrame:
    """margin = eta*home + r[home] - r[away] + beta*(starter value home - away) on past games, with F1's frozen decay and penalty; returns r_home - r_away + eta."""
    from .ratings import _decay_weights, group_targets
    spec = frozen_specs(ctx.p2)["score_margin"]
    tidx = team_index(ctx.targets)
    n = len(tidx)
    o = margin_observations(ctx, tidx)
    v = _past_starter_values(ctx)
    x = np.nan_to_num((v["home"] - v["away"]).reindex(o.game_id).to_numpy())
    t = ctx.targets
    hi, ai = t["home_team"].map(tidx).to_numpy(int), t["away_team"].map(tidx).to_numpy(int)
    neu, seas, cut = t["neutral_site"].fillna(False).astype(bool).to_numpy(), t["season"].astype(int).to_numpy(), to_ns(t["cutoff_utc"])
    edge = np.full(len(t), np.nan)
    pen = np.r_[0.0, np.full(n, spec.lam), lam_qb]
    for kav, rows in group_targets(o, t):
        if kav == 0:
            continue
        w = _decay_weights(o, slice(0, kav), spec, int(cut[rows].min()), int(seas[rows].min()))
        k = np.flatnonzero(w > 0)
        if len(k) == 0:
            continue
        X = np.zeros((len(k), n + 2))
        X[:, 0], X[:, n + 1] = o.h[k], x[k]
        X[np.arange(len(k)), 1 + o.a[k]] += 1.0
        X[np.arange(len(k)), 1 + o.b[k]] -= 1.0
        th = np.linalg.solve((X.T * w[k]) @ X + np.diag(pen) + 1e-9 * np.eye(n + 2), (X.T * w[k]) @ o.y[k])
        edge[rows] = th[1 + hi[rows]] - th[1 + ai[rows]] + np.where(neu[rows], 0.0, th[0])
    return pd.DataFrame({"qb_neutral_edge": edge}, index=t["game_id"].to_numpy())


def qb_experience(ctx: BuildContext) -> pd.DataFrame:
    from . import qb
    h, a = qb._by_side(ctx, "n_eff_c1")
    return pd.DataFrame({"qb_experience_diff": np.log1p(h) - np.log1p(a)}, index=ctx.targets["game_id"].to_numpy())
