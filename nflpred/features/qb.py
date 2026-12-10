"""Quarterback state at a cutoff: how good is each candidate starter, who is likely to start, and what that implies.

NEVER the actual starter. The quarterback who takes the first dropback of the target game is not known at either cutoff
(no timestamped inactives exist), so nothing here may read it; it exists only as a LABEL in `labels.py` and in explicitly
marked `oracle_*` diagnostics. Everything below is built from games whose statistics were available strictly before the
cutoff and from injury reports known strictly before it.

QB value. Efficiency of a passer in a game is adjusted net yards per attempt-plus-sack,
(pass yards - sack yards + 20 TD - 45 INT) / (attempts + sacks): counts and yards, so it carries no EPA-instrument risk.
A quarterback's value is the time-decayed (half-life 730 days, measured on the clock of when each result became available),
shrunk average of that efficiency above the league average:
    value = (S + m * mu_novice) / (N + m) - mu_league,
where S and N are the decayed efficiency numerator and denominator of that quarterback, m = 300 prior dropbacks, mu_league the
decayed league mean and mu_novice the decayed mean over quarterback-games played with fewer than 200 career dropbacks. A
quarterback never seen has value mu_novice - mu_league, which is below zero: unknown passers are on average worse than the
established ones. The constants are fixed, documented choices, not tuned.

Expected starter. For each team-game the carry-forward starter c1 is the starter of the team's latest game whose statistics
were available at the cutoff (so at the early cutoff it can be one game stale), and c2 the latest DIFFERENT starter within
800 days of c1. The probability that c1 starts is an empirical-Bayes table over (injury category of c1, season opener, stale
flag), fitted only on seasons already completed before the target's season. The injury category separates three situations
that must never be merged: c1 is on an available report with a status, c1 is NOT on an available report, and there is no usable
report at all (`unknown`: the absence of a report is never read as "healthy"). If c1 does not start, the replacement is c2 with the
empirically estimated probability r, otherwise an unknown (novice) quarterback.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.asof import LeakageError
from . import elo as _elo
from .context import _games_before
from .pit import BuildContext, available_prefix, to_ns
from .registry import register

DAY_NS = 86_400 * 10 ** 9
HALF_LIFE_DAYS = 730.0
PRIOR_STRENGTH = 300.0         # dropbacks of prior weight in the shrunk value
NOVICE_CAREER_N = 200.0        # fewer career dropbacks than this: a "novice" quarterback-game
C2_WINDOW_DAYS = 800           # the second candidate must have started within this many days of the first
MIN_TRAIN_SIDES = 300          # completed-season team-games needed before the starter model speaks (else NaN, never a default)
SMOOTH = 20.0                  # prior strength of every level of the empirical-Bayes starter table
P_FLOOR = 0.005               # P(c1 starts) is kept inside [P_FLOOR, 1 - P_FLOOR]: nested shrinkage of an all-zero cell otherwise drives it to ~1e-4
OUT_DOUBTFUL_PRIOR = 0.05      # league rule: a player designated Out (or Doubtful) is expected not to play; weak structural prior
CATEGORIES = ("out_doubtful", "questionable", "practice_flag", "listed_ok", "not_listed", "unknown")


def _need(ctx: BuildContext) -> pd.DataFrame:
    if ctx.qb_game is None:
        raise ValueError("this group needs ctx.qb_game")
    return ctx.qb_game


# ------------------------------------------------------------------ value engine
def _qb_events(ctx: BuildContext) -> pd.DataFrame:
    """One row per quarterback-game of a PLAYED game, ordered by when its statistics became available."""
    if "qb_events" in ctx.scratch:
        return ctx.scratch["qb_events"]
    q = _need(ctx)
    q = q.drop(columns=[c for c in ("season", "week") if c in q.columns])
    h = ctx.history[["game_id", "kickoff_utc", "stats_available_at"]]
    e = q.merge(h, on="game_id", how="inner", validate="m:1")

    def f(c):
        return e[c].astype("Float64").astype("float64")
    den = f("attempts") + f("sacks")
    num = f("pass_yards") - f("sack_yards_lost") + 20.0 * f("pass_td") - 45.0 * f("interceptions")
    ok = (np.isfinite(den) & np.isfinite(num) & (den > 0)).to_numpy()          # a row with a missing field is dropped, never zero-filled
    e = e[ok].assign(num=num[ok].to_numpy(), den=den[ok].to_numpy())
    e = e.sort_values(["stats_available_at", "kickoff_utc", "qb_id"], kind="stable").reset_index(drop=True)
    ctx.scratch["qb_events"] = e
    return e


def value_lookup(ctx: BuildContext, qb_ids, cutoffs: pd.Series) -> pd.DataFrame:
    """Value of each requested quarterback as known at each requested cutoff (strictly earlier availability only).

    qb_ids: sequence (None/NaN -> NaN row); cutoffs: tz-aware Series of the same length. Returns value, n_eff (decayed
    dropbacks behind it), v_novice (value of a quarterback never seen) and league (league mean efficiency). NaN where the
    engine has no history yet."""
    ev = _qb_events(ctx)
    qb_ids = np.asarray(qb_ids, dtype=object)
    n = len(qb_ids)
    cut = to_ns(pd.Series(cutoffs).reset_index(drop=True))
    a_ns, num, den, qbs = to_ns(ev["stats_available_at"]), ev["num"].to_numpy(), ev["den"].to_numpy(), ev["qb_id"].to_numpy()
    H = HALF_LIFE_DAYS * DAY_NS
    out = {k: np.full(n, np.nan) for k in ("value", "n_eff", "v_novice", "league")}
    state: dict = {}                              # qb -> [decayed S, decayed N, clock, career dropbacks]
    g = [0.0, 0.0, 0]                             # league: S, N, clock
    nv = [0.0, 0.0, 0]                            # novice: S, N, clock
    p = 0
    for i in np.argsort(cut, kind="stable"):
        c = cut[i]
        while p < len(ev) and a_ns[p] < c:        # strictly before the cutoff
            t, q = a_ns[p], qbs[p]
            st = state.get(q)
            if st is None:
                st = state[q] = [0.0, 0.0, t, 0.0]
            novice_game = st[3] < NOVICE_CAREER_N
            f = 2.0 ** (-(t - st[2]) / H)
            st[0], st[1], st[2], st[3] = st[0] * f + num[p], st[1] * f + den[p], t, st[3] + den[p]
            f = 2.0 ** (-(t - g[2]) / H) if g[2] else 1.0
            g[0], g[1], g[2] = g[0] * f + num[p], g[1] * f + den[p], t
            if novice_game:
                f = 2.0 ** (-(t - nv[2]) / H) if nv[2] else 1.0
                nv[0], nv[1], nv[2] = nv[0] * f + num[p], nv[1] * f + den[p], t
            p += 1
        q = qb_ids[i]
        if g[1] <= 0 or nv[1] <= 0 or q is None or (isinstance(q, float) and np.isnan(q)) or pd.isna(q):
            continue
        mu_l, mu_n = g[0] / g[1], nv[0] / nv[1]
        st = state.get(q)
        if st is None:
            S = N = 0.0
        else:
            f = 2.0 ** (-(c - st[2]) / H)
            S, N = st[0] * f, st[1] * f
        out["value"][i] = (S + PRIOR_STRENGTH * mu_n) / (N + PRIOR_STRENGTH) - mu_l
        out["n_eff"][i], out["v_novice"][i], out["league"][i] = N, mu_n - mu_l, mu_l
    return pd.DataFrame(out)


# ------------------------------------------------------------------ carry-forward starter state
def _injury_category(report, practice) -> str:
    r = "" if pd.isna(report) else str(report).upper()
    p = "" if pd.isna(practice) else str(practice).upper()
    if r in ("OUT", "DOUBTFUL") or p == "OUT":
        return "out_doubtful"
    if r == "QUESTIONABLE":
        return "questionable"
    if p in ("DNP", "LIMITED"):
        return "practice_flag"
    return "listed_ok"


def starter_state(ctx: BuildContext) -> pd.DataFrame:
    """One row per (target game, side): carry-forward starter c1, second candidate c2, staleness, opener flag and the
    injury category of c1 at this cutoff. Contains NO information about the target game's own starter."""
    if "starter_state" in ctx.scratch:
        return ctx.scratch["starter_state"]
    q = _need(ctx)
    t = ctx.targets.reset_index(drop=True)
    hb, ab = _games_before(t)
    sides = pd.concat([
        pd.DataFrame({"game_id": t["game_id"], "side": "home", "team": t["home_team"], "season": t["season"].astype("int64"),
                      "kickoff_utc": t["kickoff_utc"], "cutoff_utc": t["cutoff_utc"], "opener": hb == 0}),
        pd.DataFrame({"game_id": t["game_id"], "side": "away", "team": t["away_team"], "season": t["season"].astype("int64"),
                      "kickoff_utc": t["kickoff_utc"], "cutoff_utc": t["cutoff_utc"], "opener": ab == 0})], ignore_index=True)
    started = q[q["started"].fillna(False).astype(bool)][["game_id", "team", "qb_id"]]
    h = ctx.history[["game_id", "kickoff_utc", "stats_available_at"]]
    chain = started.merge(h, on="game_id", how="inner", validate="m:1").rename(columns={"stats_available_at": "known_at"})
    cs, r = available_prefix(chain, sides, "team")
    qb, kick = cs["qb_id"].to_numpy(), to_ns(cs["kickoff_utc"])
    n = len(sides)
    c1, c2 = np.full(n, None, dtype=object), np.full(n, None, dtype=object)
    start, n_av, n_bf = r["start"].to_numpy(), r["n_avail"].to_numpy(), r["n_before"].to_numpy()
    for i in range(n):
        if n_av[i] == 0:
            continue
        j = start[i] + n_av[i] - 1
        c1[i] = qb[j]
        for m in range(j - 1, start[i] - 1, -1):
            if kick[j] - kick[m] > C2_WINDOW_DAYS * DAY_NS:
                break
            if qb[m] != c1[i]:
                c2[i] = qb[m]
                break
    sides["c1"], sides["c2"], sides["stale"] = c1, c2, n_bf - n_av
    cat = np.full(n, "unknown", dtype=object)                 # no usable report: NOT healthy, a category of its own
    if ctx.injuries is not None:
        status, rows = ctx.injuries
        ok = set(zip(status.loc[status["availability"] == "available", "game_id"], status.loc[status["availability"] == "available", "team"]))
        look = {(g, tm, pid): (rs, ps) for g, tm, pid, rs, ps in zip(rows["game_id"], rows["team"], rows["gsis_id"], rows["report_status"], rows["practice_status"])}
        for i, (g, tm, c) in enumerate(zip(sides["game_id"], sides["team"], c1)):
            if c is not None and (g, tm) in ok:
                rep = look.get((g, tm, c))
                cat[i] = "not_listed" if rep is None else _injury_category(*rep)
    sides["category"] = cat
    ctx.scratch["starter_state"] = sides
    return sides


# ------------------------------------------------------------------ the starter model (empirical Bayes, completed seasons only)
def _smooth(n: float, k: float, prior: float) -> float:
    return (k + SMOOTH * prior) / (n + SMOOTH)


class _Tables:
    """Empirical-Bayes counts. P(c1 starts) is estimated hierarchically: the league rate, then the injury category (Out/Doubtful is
    shrunk toward OUT_DOUBTFUL_PRIOR instead, a structural league rule), then season-opener within category, then staleness within that."""

    def __init__(self) -> None:
        self.n = self.k = self.rn = self.rk = 0.0
        self.cat: dict = {}
        self.co: dict = {}
        self.cos: dict = {}

    def add(self, cat: str, opener: bool, stale: bool, c1_started: bool) -> None:
        y = float(c1_started)
        self.n += 1
        self.k += y
        for key, d in ((cat, self.cat), ((cat, opener), self.co), ((cat, opener, stale), self.cos)):
            a = d.get(key, (0.0, 0.0))
            d[key] = (a[0] + 1, a[1] + y)

    def add_replacement(self, was_c2: bool) -> None:
        self.rn += 1
        self.rk += float(was_c2)

    @property
    def ready(self) -> bool:
        return self.n >= MIN_TRAIN_SIDES

    def p_c1(self, cat: str, opener: bool, stale: bool) -> float:
        base = self.k / self.n
        n, k = self.cat.get(cat, (0.0, 0.0))
        p = _smooth(n, k, OUT_DOUBTFUL_PRIOR if cat == "out_doubtful" else base)
        n, k = self.co.get((cat, opener), (0.0, 0.0))
        p = _smooth(n, k, p)
        n, k = self.cos.get((cat, opener, stale), (0.0, 0.0))
        return float(min(max(_smooth(n, k, p), P_FLOOR), 1.0 - P_FLOOR))

    def r(self) -> float:
        return _smooth(self.rn, self.rk, 0.5)


def starter_probabilities(ctx: BuildContext) -> pd.DataFrame:
    """P(c1 starts) and r = P(the replacement is c2 | c1 does not start) per (game, side), from seasons completed before the
    target's season. NaN while fewer than MIN_TRAIN_SIDES labelled team-games exist."""
    if "starter_probs" in ctx.scratch:
        return ctx.scratch["starter_probs"]
    st = starter_state(ctx)
    q = _need(ctx)
    played = ctx.history[["game_id", "stats_available_at"]]
    actual = q[q["started"].fillna(False).astype(bool)][["game_id", "team", "qb_id"]].merge(played, on="game_id", validate="m:1")
    st = st.merge(actual.rename(columns={"qb_id": "_actual", "stats_available_at": "_label_known_at"}), on=["game_id", "team"], how="left", validate="m:1")
    st["stale_flag"] = st["stale"] > 0
    lab = st[st["c1"].notna() & st["_actual"].notna()]
    first_cut = st.groupby("season")["cutoff_utc"].min()
    t = _Tables()
    max_known = pd.NaT
    p1 = np.full(len(st), np.nan)
    rr = np.full(len(st), np.nan)
    ntr = np.zeros(len(st))
    for s in sorted(st["season"].unique()):
        idx = np.flatnonzero((st["season"] == s).to_numpy())
        if pd.notna(max_known) and max_known >= first_cut[s]:
            raise LeakageError(f"a label used to fit the starter model for season {s} was not yet known at the season's first cutoff")
        ntr[idx] = t.n
        if t.ready:
            for i, (cat, op, sf) in zip(idx, zip(st["category"].to_numpy()[idx], st["opener"].to_numpy()[idx], st["stale_flag"].to_numpy()[idx])):
                p1[i] = t.p_c1(cat, bool(op), bool(sf))
            rr[idx] = t.r()
        done = lab[lab["season"] == s]                                    # season s joins the training counts only AFTER it was predicted
        for cat, op, sf, y in zip(done["category"], done["opener"], done["stale_flag"], (done["c1"] == done["_actual"]).to_numpy()):
            t.add(cat, bool(op), bool(sf), bool(y))
        for was_c2 in (done.loc[(done["c1"] != done["_actual"]) & done["c2"].notna(), "c2"]
                       == done.loc[(done["c1"] != done["_actual"]) & done["c2"].notna(), "_actual"]).to_numpy():
            t.add_replacement(bool(was_c2))
        if len(done):
            mk = done["_label_known_at"].max()
            max_known = mk if pd.isna(max_known) else max(max_known, mk)
    out = st[["game_id", "side"]].copy()
    out["p_c1"], out["r_c2"], out["n_train"] = p1, rr, ntr
    ctx.scratch["starter_probs"] = out
    return out


# ------------------------------------------------------------------ mixture over who starts, and its implications
def expected_starter_mixture(ctx: BuildContext) -> pd.DataFrame:
    """Per (game, side): the three-point distribution over {c1, c2, unknown} and the value of each point."""
    if "mixture" in ctx.scratch:
        return ctx.scratch["mixture"]
    st = starter_state(ctx)
    pr = starter_probabilities(ctx)
    n = len(st)
    ids = np.concatenate([st["c1"].to_numpy(dtype=object), st["c2"].to_numpy(dtype=object)])
    cuts = pd.concat([st["cutoff_utc"], st["cutoff_utc"]], ignore_index=True)
    v = value_lookup(ctx, ids, cuts)
    v1, v2 = v["value"].to_numpy()[:n], v["value"].to_numpy()[n:]
    vn = v["v_novice"].to_numpy()[:n]
    p1, r = pr["p_c1"].to_numpy(), pr["r_c2"].to_numpy()
    has_c2 = st["c2"].notna().to_numpy() & np.isfinite(v2)
    p2 = np.where(has_c2, (1 - p1) * r, 0.0)
    p3 = 1.0 - p1 - p2
    e = p1 * v1 + p2 * np.where(has_c2, v2, 0.0) + p3 * vn
    var = p1 * (v1 - e) ** 2 + p2 * np.where(has_c2, v2 - e, 0.0) ** 2 + p3 * (vn - e) ** 2
    out = pd.DataFrame({"game_id": st["game_id"].to_numpy(), "side": st["side"].to_numpy(), "p1": p1, "p2": p2, "p3": p3,
                        "v1": v1, "v2": np.where(has_c2, v2, np.nan), "v_novice": vn, "e_value": e, "var": var,
                        "n_eff_c1": v["n_eff"].to_numpy()[:n]})
    ctx.scratch["mixture"] = out
    return out


def _by_side(ctx: BuildContext, col: str) -> tuple[np.ndarray, np.ndarray]:
    m = expected_starter_mixture(ctx).set_index(["game_id", "side"])[col]
    gid = ctx.targets["game_id"].to_numpy()
    return m.reindex(pd.MultiIndex.from_arrays([gid, np.full(len(gid), "home")])).to_numpy(), m.reindex(pd.MultiIndex.from_arrays([gid, np.full(len(gid), "away")])).to_numpy()


def qb_expected_value(ctx: BuildContext) -> pd.DataFrame:
    h, a = _by_side(ctx, "e_value")
    out = pd.DataFrame(index=ctx.targets["game_id"].to_numpy())
    out["qb_exp_value_home"], out["qb_exp_value_away"], out["qb_exp_value_diff"] = h, a, h - a
    return out


def qb_uncertainty(ctx: BuildContext) -> pd.DataFrame:
    p1h, p1a = _by_side(ctx, "p1")
    vh, va = _by_side(ctx, "var")
    elo_diff = _elo.elo_asof(ctx)["elo_diff"].reindex(ctx.targets["game_id"].to_numpy()).to_numpy(dtype="float64")
    out = pd.DataFrame(index=ctx.targets["game_id"].to_numpy())
    out["qb_p_prior_home"], out["qb_p_prior_away"] = p1h, p1a
    out["qb_sd_home"], out["qb_sd_away"] = np.sqrt(vh), np.sqrt(va)
    out["qb_unc_x_elo"] = elo_diff * (vh + va)         # more starter uncertainty should pull a large Elo edge toward even
    return out


register(name="qb_expected_value", version="1", fn=qb_expected_value, tier="mixed",
         columns=("qb_exp_value_home", "qb_exp_value_away", "qb_exp_value_diff"),
         description="Expected quarterback value of each side (F9): shrunk, time-decayed adjusted net yards per dropback above league, averaged over "
                     "the expected-starter distribution (carry-forward starter, previous different starter, unknown). Never the actual starter",
         why="Who plays quarterback swings points; the value of the passer expected to start is knowable at the cutoff, the actual starter is not")
register(name="qb_uncertainty", version="1", fn=qb_uncertainty, tier="mixed",
         columns=("qb_p_prior_home", "qb_p_prior_away", "qb_sd_home", "qb_sd_away", "qb_unc_x_elo"),
         description="How sure the cutoff is about who starts (F10): probability the carry-forward starter starts, standard deviation of quarterback "
                     "value under the mixture, and its interaction with the Elo difference",
         why="Starter uncertainty should make forecasts less extreme; a linear model can only express that through an interaction")
