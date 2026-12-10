"""Opponent-adjusted team ratings: time-decayed ridge regressions fitted only on results available at the cutoff.

Two model kinds share one machinery.

offdef  y = mu + o[offense] + d[defense] + eta*h + noise, weighted by plays (or 1 for points). o is how much better
        than average a team's offense is, d how much WORSE than average its defense is (positive d = leaky), so a
        matchup's expected value is mu + o[a] + d[b]. h is +1 for the home offense, -1 for the away offense, 0 at a
        neutral site. Used for pass/rush EPA per play (stats tier) and for points (score tier).
margin  margin = eta*(not neutral) + r[home] - r[away] + noise. One rating per team (score tier).

Weights: base * 2^(-age_days / half_life) * season_carry^(seasons back). Ridge penalties shrink toward the league
mean (0), so a team with little data sits near average and says so through its effective weight `n_*`. A fit uses
exactly the rows whose availability time is strictly before the cutoff; targets sharing the same available set share
one fit, with age measured from the earliest cutoff in the group (never later than any target's own cutoff).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..data.asof import LeakageError
from . import registry
from .pit import BuildContext, to_ns

DAY_NS = 86_400 * 10 ** 9


@dataclass(frozen=True)
class RatingSpec:
    name: str                    # column prefix, e.g. "pass_epa"
    kind: str                    # "offdef" | "margin"
    recipe: str                  # key of OFFDEF_RECIPES, or "margin"
    tier: str                    # "stats" | "score"
    half_life_days: float
    season_carry: float
    lam: float                   # ridge penalty on o and d (offdef) or on r (margin)
    max_seasons_back: int = 4
    instrument_lookahead_possible: bool = False

    def key(self) -> tuple:
        return (self.name, self.kind, self.recipe, self.tier, self.half_life_days, self.season_carry, self.lam, self.max_seasons_back)


def _safe_ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    den = den.astype("float64")
    return (num.astype("float64") / den).where(den > 0)


# (value fn, weight fn) over team_game rows; weight = number of plays behind the mean (0 or NaN rows are dropped)
OFFDEF_RECIPES = {
    "pass_epa": (lambda t: _safe_ratio(t["off_dropback_epa_sum"], t["off_dropback_n"]), lambda t: t["off_dropback_n"]),
    "rush_epa": (lambda t: _safe_ratio(t["off_rush_epa_sum"], t["off_rush_n"]), lambda t: t["off_rush_n"]),
    "pass_epa_comp": (lambda t: _safe_ratio(t["off_dropback_comp_epa_sum"], t["off_dropback_comp_n"]), lambda t: t["off_dropback_comp_n"]),
    "rush_epa_comp": (lambda t: _safe_ratio(t["off_rush_comp_epa_sum"], t["off_rush_comp_n"]), lambda t: t["off_rush_comp_n"]),
    "pass_epa_early": (lambda t: _safe_ratio(t["off_dropback_early_epa_sum"], t["off_dropback_early_n"]), lambda t: t["off_dropback_early_n"]),
    "rush_epa_early": (lambda t: _safe_ratio(t["off_rush_early_epa_sum"], t["off_rush_early_n"]), lambda t: t["off_rush_early_n"]),
    "pass_success": (lambda t: _safe_ratio(t["off_dropback_success_sum"], t["off_dropback_n"]), lambda t: t["off_dropback_n"]),
    "rush_success": (lambda t: _safe_ratio(t["off_rush_success_sum"], t["off_rush_n"]), lambda t: t["off_rush_n"]),
}


def _plays(t: pd.DataFrame) -> pd.Series:
    return t["off_dropback_n"].astype("float64") + t["off_rush_n"].astype("float64")


OFFDEF_RECIPES.update({
    "pass_explosive": (lambda t: _safe_ratio(t["off_explosive_pass"], t["off_dropback_n"]), lambda t: t["off_dropback_n"]),
    "rush_explosive": (lambda t: _safe_ratio(t["off_explosive_rush"], t["off_rush_n"]), lambda t: t["off_rush_n"]),
    "sack_rate": (lambda t: _safe_ratio(t["off_sacks"], t["off_dropback_n"]), lambda t: t["off_dropback_n"]),
    "turnover_rate": (lambda t: _safe_ratio(t["off_interceptions"].astype("float64") + t["off_fumbles_lost"].astype("float64"), _plays(t)), _plays),
    "penalty_rate": (lambda t: _safe_ratio(t["penalties"], _plays(t)), _plays),
    "cpoe": (lambda t: _safe_ratio(t["off_cpoe_sum"], t["off_cpoe_n"]), lambda t: t["off_cpoe_n"]),
    "air_yards": (lambda t: _safe_ratio(t["off_air_yards_sum"], t["off_air_yards_n"]), lambda t: t["off_air_yards_n"]),
})


@dataclass
class Obs:
    """Observation table, sorted by availability time. Arrays only; no outcome of any target game is reachable here."""
    game_id: np.ndarray
    season: np.ndarray
    kick_ns: np.ndarray
    avail_ns: np.ndarray
    a: np.ndarray               # offense team index (offdef) / home team index (margin)
    b: np.ndarray               # defense team index (offdef) / away team index (margin)
    h: np.ndarray               # +1/-1/0 home indicator (offdef) / 1 if not neutral (margin)
    y: np.ndarray
    w: np.ndarray               # base weight before decay


def team_index(dim_game: pd.DataFrame) -> dict[str, int]:
    return {t: i for i, t in enumerate(sorted(set(dim_game["home_team"]) | set(dim_game["away_team"])))}


def _sorted(o: Obs) -> Obs:
    order = np.lexsort((o.kick_ns, o.avail_ns))
    return Obs(*(getattr(o, f)[order] for f in ("game_id", "season", "kick_ns", "avail_ns", "a", "b", "h", "y", "w")))


def offdef_observations(ctx: BuildContext, recipe: str, tier: str, tidx: dict[str, int]) -> Obs:
    """Per-team-game observations from team_game (stats tier), or from points scored (recipe 'points', score tier)."""
    hist = ctx.history
    avail_col = "stats_available_at" if tier == "stats" else "score_available_at"
    if recipe == "points":
        h = hist
        rows = []
        for side, other, sign in (("home", "away", 1.0), ("away", "home", -1.0)):
            rows.append(pd.DataFrame({
                "game_id": h["game_id"].to_numpy(), "season": h["season"].astype("int64").to_numpy(),
                "kickoff_utc": h["kickoff_utc"], "avail": h[avail_col],
                "off": h[f"{side}_team"].to_numpy(), "def": h[f"{other}_team"].to_numpy(),
                "h": np.where(h["neutral_site"].fillna(False).astype(bool), 0.0, sign),
                "y": h[f"{side}_score"].astype("float64").to_numpy(), "w": 1.0}))
        t = pd.concat(rows, ignore_index=True)
    else:
        if ctx.team_game is None:
            raise ValueError("this rating needs ctx.team_game")
        val, wt = OFFDEF_RECIPES[recipe]
        tg = ctx.team_game
        meta = hist[["game_id", "kickoff_utc", avail_col]].rename(columns={avail_col: "avail"})
        tg = tg.merge(meta, on="game_id", how="inner", validate="m:1")      # only games the history says are played
        neutral = tg["neutral_site"].fillna(False).astype(bool).to_numpy()
        t = pd.DataFrame({"game_id": tg["game_id"].to_numpy(), "season": tg["season"].astype("int64").to_numpy(),
                          "kickoff_utc": tg["kickoff_utc"], "avail": tg["avail"],
                          "off": tg["team"].to_numpy(), "def": tg["opponent"].to_numpy(),
                          "h": np.where(neutral, 0.0, np.where(tg["is_home"].astype(bool), 1.0, -1.0)),
                          "y": val(tg).to_numpy(dtype="float64", na_value=np.nan),
                          "w": wt(tg).astype("float64").to_numpy()})
    t = t[np.isfinite(t["y"]) & (t["w"] > 0)]
    o = Obs(t["game_id"].to_numpy(), t["season"].to_numpy(), to_ns(t["kickoff_utc"]), to_ns(t["avail"]),
            t["off"].map(tidx).to_numpy("int64"), t["def"].map(tidx).to_numpy("int64"), t["h"].to_numpy("float64"),
            t["y"].to_numpy("float64"), t["w"].to_numpy("float64"))
    return _sorted(o)


def margin_observations(ctx: BuildContext, tidx: dict[str, int]) -> Obs:
    h = ctx.history
    neutral = h["neutral_site"].fillna(False).astype(bool).to_numpy()
    o = Obs(h["game_id"].to_numpy(), h["season"].astype("int64").to_numpy(), to_ns(h["kickoff_utc"]), to_ns(h["score_available_at"]),
            h["home_team"].map(tidx).to_numpy("int64"), h["away_team"].map(tidx).to_numpy("int64"),
            np.where(neutral, 0.0, 1.0), (h["home_score"].astype("float64") - h["away_score"].astype("float64")).to_numpy(),
            np.ones(len(h)))
    return _sorted(o)


# ------------------------------------------------------------------ fitting
def _decay_weights(o: Obs, rows: slice | np.ndarray, spec: RatingSpec, ref_ns: int, season: int) -> np.ndarray:
    age_days = (ref_ns - o.kick_ns[rows]) / DAY_NS
    back = season - o.season[rows]
    w = o.w[rows] * np.power(2.0, -np.clip(age_days, 0, None) / spec.half_life_days) * np.power(spec.season_carry, np.clip(back, 0, None))
    return np.where(back <= spec.max_seasons_back, w, 0.0)


def fit_offdef(a, b, h, y, w, n_teams: int, lam: float) -> dict:
    """Weighted ridge for y = mu + eta*h + o[a] + d[b]. Returns mu, eta, o, d and the effective weights per team."""
    k = 2 + 2 * n_teams
    X = np.zeros((len(y), k))
    X[:, 0] = 1.0
    X[:, 1] = h
    X[np.arange(len(y)), 2 + a] = 1.0
    X[np.arange(len(y)), 2 + n_teams + b] = 1.0
    XtW = X.T * w
    A = XtW @ X
    pen = np.zeros(k)
    pen[2:] = lam
    theta = np.linalg.solve(A + np.diag(pen) + 1e-9 * np.eye(k), XtW @ y)
    n_off = np.bincount(a, weights=w, minlength=n_teams)
    n_def = np.bincount(b, weights=w, minlength=n_teams)
    return {"mu": theta[0], "eta": theta[1], "o": theta[2:2 + n_teams], "d": theta[2 + n_teams:], "n_off": n_off, "n_def": n_def}


def fit_margin(a, b, h, y, w, n_teams: int, lam: float) -> dict:
    """Weighted ridge for margin = eta*h + r[a] - r[b]."""
    k = 1 + n_teams
    X = np.zeros((len(y), k))
    X[:, 0] = h
    X[np.arange(len(y)), 1 + a] += 1.0
    X[np.arange(len(y)), 1 + b] -= 1.0
    XtW = X.T * w
    pen = np.zeros(k)
    pen[1:] = lam
    theta = np.linalg.solve(XtW @ X + np.diag(pen) + 1e-9 * np.eye(k), XtW @ y)
    n = np.bincount(a, weights=w, minlength=n_teams) + np.bincount(b, weights=w, minlength=n_teams)
    return {"eta": theta[0], "r": theta[1:], "n": n}


def group_targets(obs: Obs, targets: pd.DataFrame) -> list[tuple[int, np.ndarray]]:
    """Targets sharing the same available set: (k_available, target row positions). Available = avail < cutoff."""
    k = np.searchsorted(obs.avail_ns, to_ns(targets["cutoff_utc"]), side="left")
    out = []
    for kv in np.unique(k):
        out.append((int(kv), np.flatnonzero(k == kv)))
    return out


def ratings_table(obs: Obs, spec: RatingSpec, targets: pd.DataFrame, tidx: dict[str, int]) -> pd.DataFrame:
    """Rating features for every target game. `targets` needs game_id, season, home_team, away_team, neutral_site,
    kickoff_utc, cutoff_utc. Columns depend on spec.kind (see below)."""
    n = len(tidx)
    hi = targets["home_team"].map(tidx).to_numpy("int64")
    ai = targets["away_team"].map(tidx).to_numpy("int64")
    neutral = targets["neutral_site"].fillna(False).astype(bool).to_numpy()
    season = targets["season"].astype("int64").to_numpy()
    cut = to_ns(targets["cutoff_utc"])
    nt = len(targets)
    pre = spec.name
    if spec.kind == "offdef":
        cols = {c: np.full(nt, np.nan) for c in ("o_home", "d_home", "o_away", "d_away", "n_home", "n_away", "hfa")}
    else:
        cols = {c: np.full(nt, np.nan) for c in ("r_home", "r_away", "n_home", "n_away", "hfa")}
    for kav, rows in group_targets(obs, targets):
        if kav == 0:
            continue                                   # nothing available: the features stay NaN (not zero)
        ref = int(cut[rows].min())
        s0 = int(season[rows].min())
        sl = slice(0, kav)
        w = _decay_weights(obs, sl, spec, ref, s0)
        keep = w > 0
        if not keep.any():
            continue
        args = (obs.a[sl][keep], obs.b[sl][keep], obs.h[sl][keep], obs.y[sl][keep], w[keep], n, spec.lam)
        if spec.kind == "offdef":
            f = fit_offdef(*args)
            cols["o_home"][rows], cols["d_home"][rows] = f["o"][hi[rows]], f["d"][hi[rows]]
            cols["o_away"][rows], cols["d_away"][rows] = f["o"][ai[rows]], f["d"][ai[rows]]
            cols["n_home"][rows], cols["n_away"][rows] = f["n_off"][hi[rows]], f["n_off"][ai[rows]]
        else:
            f = fit_margin(*args)
            cols["r_home"][rows], cols["r_away"][rows] = f["r"][hi[rows]], f["r"][ai[rows]]
            cols["n_home"][rows], cols["n_away"][rows] = f["n"][hi[rows]], f["n"][ai[rows]]
        cols["hfa"][rows] = f["eta"]
    out = pd.DataFrame({f"{pre}_{c}": v for c, v in cols.items()}, index=targets["game_id"].to_numpy())
    hfa = np.where(neutral, 0.0, out[f"{pre}_hfa"].to_numpy())
    if spec.kind == "offdef":
        # edge = (home offence vs away defence) - (away offence vs home defence), in units of y, incl. home field
        out[f"{pre}_edge"] = (out[f"{pre}_o_home"] + out[f"{pre}_d_away"]) - (out[f"{pre}_o_away"] + out[f"{pre}_d_home"]) + 2 * hfa
    else:
        out[f"{pre}_edge"] = out[f"{pre}_r_home"] - out[f"{pre}_r_away"] + hfa
    return out


def assert_fit_uses_only_available(obs: Obs, targets: pd.DataFrame) -> None:
    """Belt and braces: every observation prefix used by a target ends strictly before that target's cutoff."""
    cut = to_ns(targets["cutoff_utc"])
    k = np.searchsorted(obs.avail_ns, cut, side="left")
    last = np.where(k > 0, obs.avail_ns[np.maximum(k - 1, 0)], -1)
    if ((k > 0) & (last >= cut)).any():
        raise LeakageError("a rating fit would use an observation available at or after the cutoff")


# ------------------------------------------------------------------ feature-group adapter
def rating_columns(spec: RatingSpec) -> tuple[str, ...]:
    base = ("o_home", "d_home", "o_away", "d_away", "n_home", "n_away", "hfa", "edge") if spec.kind == "offdef" \
        else ("r_home", "r_away", "n_home", "n_away", "hfa", "edge")
    return tuple(f"{spec.name}_{c}" for c in base)


def rating_group_fn(spec: RatingSpec):
    """A registry-compatible function (ctx -> one row per target game) for one frozen rating specification."""
    def fn(ctx: BuildContext) -> pd.DataFrame:
        tidx = team_index(ctx.targets)
        obs = margin_observations(ctx, tidx) if spec.kind == "margin" else offdef_observations(ctx, spec.recipe, spec.tier, tidx)
        assert_fit_uses_only_available(obs, ctx.targets)
        return ratings_table(obs, spec, ctx.targets, tidx)
    fn.__name__ = f"ratings_{spec.name}"
    return fn


# ------------------------------------------------------------------ frozen families (F1, F2)
FAMILIES = {   # family -> (kind, recipe, tier, lambda grid key, instrument lookahead possible)
    "pass_epa": ("offdef", "pass_epa", "stats", "epa_pass", True),
    "rush_epa": ("offdef", "rush_epa", "stats", "epa_rush", True),
    "score_margin": ("margin", "margin", "score", "score_margin", False),
}


def frozen_specs(p2) -> dict[str, RatingSpec]:
    """The specifications frozen in [ratings.frozen] (chosen on the tune window only)."""
    r = p2.raw["ratings"]
    out = {}
    for fam, (kind, recipe, tier, _, la) in FAMILIES.items():
        f = r["frozen"][fam]
        out[fam] = RatingSpec(fam, kind, recipe, tier, float(f["half_life_days"]), float(f["season_carry"]), float(f["lambda"]),
                              int(r["max_seasons_back"]), la)
    return out


# Families that reuse a frozen specification (no further tuning: every extra tuned knob would be an extra comparison).
# The ridge shrinkage depends only on the penalty relative to the weights (plays), not on the units of the rate, so a
# penalty of 150 plays means the same prior strength for EPA, sack rate or turnover rate alike.
DERIVED = {   # family -> (recipe, frozen family whose hyper-parameters it reuses, instrument lookahead possible)
    "pass_epa_early": ("pass_epa_early", "pass_epa", True),
    "rush_epa_early": ("rush_epa_early", "rush_epa", True),
    "pass_explosive": ("pass_explosive", "pass_epa", False),
    "rush_explosive": ("rush_explosive", "rush_epa", False),
    "sack_rate": ("sack_rate", "pass_epa", False),
    "turnover_rate": ("turnover_rate", "pass_epa", False),
    "penalty_rate": ("penalty_rate", "pass_epa", False),
    "cpoe": ("cpoe", "pass_epa", True),
    "air_yards": ("air_yards", "pass_epa", False),
}


def derived_specs(p2) -> dict[str, RatingSpec]:
    from dataclasses import replace
    base = frozen_specs(p2)
    return {fam: replace(base[b], name=fam, recipe=recipe, instrument_lookahead_possible=la) for fam, (recipe, b, la) in DERIVED.items()}


def all_frozen_specs(p2) -> dict[str, RatingSpec]:
    return {**frozen_specs(p2), **derived_specs(p2)}


def _placeholder(fam: str) -> RatingSpec:
    if fam in DERIVED:
        recipe, _, la = DERIVED[fam]
        return RatingSpec(fam, "offdef", recipe, "stats", 1.0, 1.0, 1.0, 1, la)
    kind, recipe, tier, _, la = FAMILIES[fam]
    return RatingSpec(fam, kind, recipe, tier, 1.0, 1.0, 1.0, 1, la)


def _frozen_group(*fams: str):
    def fn(ctx: BuildContext) -> pd.DataFrame:
        specs = all_frozen_specs(ctx.p2)      # hyper-parameters are read from the frozen config at build time
        return pd.concat([rating_group_fn(specs[f])(ctx) for f in fams], axis=1)
    fn.__name__ = "ratings_" + "_".join(fams)
    return fn


def _register(name: str, fams: tuple[str, ...], tier: str, description: str, why: str, tags: tuple[str, ...] = ()) -> None:
    registry.register(name=name, version="1", fn=_frozen_group(*fams), tier=tier,
                      columns=tuple(c for f in fams for c in rating_columns(_placeholder(f))), description=description, why=why, tags=tags)


_LOOKAHEAD = ("instrument_lookahead_possible",)
_register("score_ridge", ("score_margin",), "score",
          "Opponent-adjusted team ratings from final scores: time-decayed ridge on margin, one rating per team (F1)",
          "Adjusts for strength of schedule and recency, which a running Elo does only implicitly; uses scores only, so it carries no EPA-instrument risk")
_register("epa_ratings", ("pass_epa", "rush_epa"), "stats",
          "Opponent-adjusted offence and defence ratings from pass and rush EPA per play, time-decayed ridge (F2). "
          "TAGGED instrument_lookahead_possible: published EPA was regenerated retroactively (docs/EPA_MEASUREMENT.md)",
          "Play-level efficiency is less noisy than final scores; any gain must be corroborated by the score-based group before it is believed",
          _LOOKAHEAD)
_register("early_down", ("pass_epa_early", "rush_epa_early"), "stats",
          "Early-down (1st/2nd down) pass and rush EPA ratings, same frozen ridge settings as F2 (F3). TAGGED instrument_lookahead_possible",
          "Early downs are less shaped by game script and garbage time than full-game EPA", _LOOKAHEAD)
_register("explosive_rates", ("pass_explosive", "rush_explosive"), "stats",
          "Explosive-play rate ratings (pass and rush), same frozen ridge settings as F2 (F4)",
          "Possible hidden signal for scoring variance; counts of long plays are noisy, so any value must survive shrinkage")
_register("sack_rates", ("sack_rate",), "stats",
          "Sack-rate rating (sacks per dropback taken by the offence, allowed/forced by the defence), frozen pass settings (F5)",
          "Proxy for pass protection and pass rush, which EPA averages over")
_register("turnover_penalty_rates", ("turnover_rate", "penalty_rate"), "stats",
          "Turnover and penalty rate ratings, frozen pass settings (F6)",
          "Mostly luck: included to test whether regression to the mean is handled, expected not to be kept")
_register("cpoe_air_yards", ("cpoe", "air_yards"), "stats",
          "Completion probability over expected and air-yards ratings, frozen pass settings (F7; data from 2006). "
          "TAGGED instrument_lookahead_possible (CPOE comes from a fitted model)",
          "Quarterback and receiver quality signal from tracked data", _LOOKAHEAD)
