"""Inputs tested in round 6 (docs/research/PREREG_ROUND6_2026-12-31.md). Experimental: nothing here is used by a live model unless that report says it was adopted.

Quarterback value, second version. The first version (`qb.py`) counts passing only. This one can also count the quarterback's own runs, judge a passing game against the
defence it was played against, and start an unknown quarterback from his draft position. Which of these to use, and the constants, are chosen on 1999-2008 alone (seasons
that are only ever training data) by how well the value known BEFORE a start predicts the offence's efficiency IN it: no game result is read.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import qb
from .pit import BuildContext, to_ns
from .ratings import DAY_NS, RatingSpec, frozen_specs, rating_group_fn

UNDRAFTED = 260.0               # a pick after the last one
MIN_PASS_PLAYS = 5              # runs count only for a player who acted as a quarterback in that game, not for a runner who threw one pass
DEF_HALF_LIFE, DEF_PRIOR = 365.0, 300.0


@dataclass(frozen=True)
class QBSpec:
    runs: str = "none"          # "none" | "scrambles" | "all"
    opponent: bool = False      # judge each game against what that defence usually allows
    half_life: float = 730.0
    prior: float = 300.0
    draft: bool = False


# ------------------------------------------------------------------ quarterback runs, from the raw play file
def quarterback_runs(path: Path) -> pd.DataFrame:
    p = pd.read_csv(path, usecols=["game_id", "rusher_player_id", "play_type", "qb_scramble", "qb_kneel", "rushing_yards", "rush_touchdown", "two_point_attempt"], low_memory=False)
    p = p[(p["play_type"] == "run") & p["rusher_player_id"].notna() & (p["qb_kneel"].fillna(0) == 0) & (p["two_point_attempt"].fillna(0) == 0)]
    kind = np.where(p["qb_scramble"].fillna(0) == 1, "scr", "run")
    out = pd.DataFrame({"game_id": p["game_id"].astype(str), "qb_id": p["rusher_player_id"].astype(str)})
    for k in ("scr", "run"):
        m = kind == k
        out[f"{k}_n"], out[f"{k}_yards"], out[f"{k}_td"] = m.astype(float), np.where(m, p["rushing_yards"].fillna(0), 0.0), np.where(m, p["rush_touchdown"].fillna(0), 0.0)
    return out.groupby(["game_id", "qb_id"], as_index=False).sum()


def draft_x(players: pd.DataFrame) -> pd.Series:
    pick = pd.to_numeric(players["draft_pick"], errors="coerce").astype("float64").fillna(UNDRAFTED)
    return pd.Series(np.log(pick.to_numpy()), index=players["gsis_id"].astype(str)).groupby(level=0).first()


# ------------------------------------------------------------------ value engine
def events(ctx: BuildContext, runs: pd.DataFrame, spec: QBSpec) -> pd.DataFrame:
    """One row per quarterback-game of a played game, ordered by when its statistics became available."""
    q = ctx.qb_game.drop(columns=[c for c in ("season", "week") if c in ctx.qb_game.columns])
    h = ctx.history[["game_id", "season", "kickoff_utc", "stats_available_at", "home_team", "away_team"]]
    e = q.merge(h, on="game_id", how="inner", validate="m:1").merge(runs, on=["game_id", "qb_id"], how="left", validate="m:1")

    def f(c):
        return e[c].astype("Float64").astype("float64").to_numpy()
    den = f("attempts") + f("sacks")
    num = f("pass_yards") - f("sack_yards_lost") + 20.0 * f("pass_td") - 45.0 * f("interceptions")
    for k in {"none": (), "scrambles": ("scr",), "all": ("scr", "run")}[spec.runs]:
        on = den >= MIN_PASS_PLAYS
        num = num + np.where(on, np.nan_to_num(f(f"{k}_yards")) + 20.0 * np.nan_to_num(f(f"{k}_td")), 0.0)
        den = den + np.where(on, np.nan_to_num(f(f"{k}_n")), 0.0)
    ok = np.isfinite(den) & np.isfinite(num) & (den > 0)
    e = e.assign(num=num, den=den, opp=np.where(e["team"] == e["home_team"], e["away_team"], e["home_team"]))[ok]
    return e.sort_values(["stats_available_at", "kickoff_utc", "qb_id"], kind="stable").reset_index(drop=True)


def sums(ev: pd.DataFrame, spec: QBSpec, qb_ids, cutoffs) -> pd.DataFrame:
    """What each requested quarterback had done, decayed, strictly before each requested cutoff; plus the league and novice means then."""
    ids = np.asarray(qb_ids, dtype=object)
    cut = to_ns(pd.Series(cutoffs).reset_index(drop=True))
    a_ns, num, den, who, opp = to_ns(ev["stats_available_at"]), ev["num"].to_numpy(), ev["den"].to_numpy(), ev["qb_id"].to_numpy(), ev["opp"].to_numpy()
    H, HD = spec.half_life * DAY_NS, DEF_HALF_LIFE * DAY_NS
    out = {k: np.full(len(ids), np.nan) for k in ("S", "N", "league", "novice")}
    state: dict = {}
    defence: dict = {}
    g, nv, p = [0.0, 0.0, 0], [0.0, 0.0, 0], 0
    for i in np.argsort(cut, kind="stable"):
        c = cut[i]
        while p < len(ev) and a_ns[p] < c:
            t, q = a_ns[p], who[p]
            y = num[p]
            if spec.opponent and g[1] > 0:                                     # what this defence had allowed BEFORE this game, shrunk to the league mean
                d = defence.get(opp[p])
                if d is not None:
                    w = 2.0 ** (-(t - d[2]) / HD)
                    y -= den[p] * d[0] * w / (d[1] * w + DEF_PRIOR)            # d[0] holds yards above the league mean
            lg = g[0] / g[1] if g[1] > 0 else None
            if spec.opponent and lg is not None:
                d = defence.setdefault(opp[p], [0.0, 0.0, t])
                w = 2.0 ** (-(t - d[2]) / HD)
                d[0], d[1], d[2] = d[0] * w + num[p] - lg * den[p], d[1] * w + den[p], t
            st = state.setdefault(q, [0.0, 0.0, t, 0.0])
            new = st[3] < qb.NOVICE_CAREER_N
            w = 2.0 ** (-(t - st[2]) / H)
            st[0], st[1], st[2], st[3] = st[0] * w + y, st[1] * w + den[p], t, st[3] + den[p]
            for acc, on in ((g, True), (nv, new)):
                if on:
                    w = 2.0 ** (-(t - acc[2]) / H) if acc[2] else 1.0
                    acc[0], acc[1], acc[2] = acc[0] * w + y, acc[1] * w + den[p], t
            p += 1
        q = ids[i]
        if g[1] <= 0 or nv[1] <= 0 or q is None or pd.isna(q):
            continue
        st = state.get(q)
        w = 2.0 ** (-(c - st[2]) / H) if st else 0.0
        out["S"][i], out["N"][i] = (st[0] * w, st[1] * w) if st else (0.0, 0.0)
        out["league"][i], out["novice"][i] = g[0] / g[1], nv[0] / nv[1]
    return pd.DataFrame(out)


def value(s: pd.DataFrame, spec: QBSpec, ids, draft: pd.Series, slope: float, centre: float) -> np.ndarray:
    start = s["novice"].to_numpy()
    if spec.draft:
        start = start + slope * (pd.Series(np.asarray(ids, dtype=object)).map(draft).fillna(np.log(UNDRAFTED)).to_numpy(float) - centre)
    return (s["S"].to_numpy() + spec.prior * start) / (s["N"].to_numpy() + spec.prior) - s["league"].to_numpy()


@contextmanager
def second_version(ctx: BuildContext, ev: pd.DataFrame, spec: QBSpec, draft: pd.Series, slope: float, centre: float):
    """Inside this block the frozen expected-starter code runs unchanged on the new values."""
    old, kept = qb.value_lookup, ctx.scratch.pop("mixture", None)

    def lookup(_ctx, ids, cutoffs):
        s = sums(ev, spec, ids, cutoffs)
        return pd.DataFrame({"value": value(s, spec, ids, draft, slope, centre), "n_eff": s["N"], "v_novice": s["novice"] - s["league"], "league": s["league"]})
    qb.value_lookup = lookup
    try:
        yield
    finally:
        qb.value_lookup = old
        ctx.scratch.pop("mixture", None)
        if kept is not None:
            ctx.scratch["mixture"] = kept


# ------------------------------------------------------------------ other candidates
def extra_ratings(ctx: BuildContext) -> pd.DataFrame:
    """Success rate, and efficiency while the game is close. Settings: those already frozen for the same kind of rating."""
    base = frozen_specs(ctx.p2)
    pa, ru = base["pass_epa"], base["rush_epa"]
    specs = [RatingSpec(n, "offdef", n, "stats", b.half_life_days, b.season_carry, b.lam, b.max_seasons_back, True)
              for n, b in (("pass_success", pa), ("rush_success", ru), ("pass_epa_comp", pa), ("rush_epa_comp", ru))]
    return pd.concat([rating_group_fn(s)(ctx)[[f"{s.name}_edge"]] for s in specs], axis=1)


def snap_injuries(ctx: BuildContext, snaps: pd.DataFrame, last: int = 4) -> pd.DataFrame:
    """Share of the offence's and the defence's playing time lost to players ruled Out or Doubtful before the cutoff (quarterbacks excluded: they have their own term).
    A player's share is his mean over his last `last` games with known snaps before the cutoff. NaN without a usable report or before snap counts exist (2013): never zero."""
    status, rows = ctx.injuries
    usable = set(zip(status.loc[status["availability"] == "available", "game_id"], status.loc[status["availability"] == "available", "team"]))
    s = snaps[snaps["gsis_id"].notna()][["game_id", "gsis_id", "offense_pct", "defense_pct"]].merge(ctx.history[["game_id", "stats_available_at"]], on="game_id", how="inner")
    s = s.sort_values(["gsis_id", "stats_available_at"], kind="stable").reset_index(drop=True)
    t_ns, share = to_ns(s["stats_available_at"]), s[["offense_pct", "defense_pct"]].astype("float64").fillna(0.0).to_numpy()
    span = {k: (v[0], v[-1] + 1) for k, v in s.groupby("gsis_id").indices.items()}
    t = ctx.targets
    cut = dict(zip(t["game_id"], to_ns(t["cutoff_utc"])))
    out = rows[rows["report_status"].astype(str).str.upper().isin(["OUT", "DOUBTFUL"]) & (rows["position_group"].astype(str) != "QB") & rows["game_id"].isin(cut)]
    lost: dict = {}
    for g, tm, pid in out[["game_id", "team", "gsis_id"]].drop_duplicates().itertuples(index=False):
        if pid not in span:
            continue
        a, b = span[pid]
        k = a + int(np.searchsorted(t_ns[a:b], cut[g], side="left"))
        if k > a:
            lost[(g, tm)] = lost.get((g, tm), np.zeros(2)) + share[max(a, k - last):k].mean(axis=0)
    first = int(ctx.history.loc[ctx.history["game_id"].isin(s["game_id"]), "season"].min()) if len(s) else 9999
    late = t["season"].astype(int).to_numpy() > first                          # the first season with snaps has no history of its own at the start
    side = {x: np.array([lost.get((g, tm), np.zeros(2)) if (g, tm) in usable else np.full(2, np.nan) for g, tm in zip(t["game_id"], t[f"{x}_team"])]) for x in ("home", "away")}
    d = np.where(late[:, None], side["home"] - side["away"], np.nan)
    return pd.DataFrame({"snaps_lost_off_diff": d[:, 0], "snaps_lost_def_diff": d[:, 1]}, index=t["game_id"].to_numpy())
