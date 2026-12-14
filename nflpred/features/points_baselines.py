"""Pre-declared Phase 3 baselines for margin, total and team points (config/phase3.toml [baselines.definitions], docs/PHASE3_PLAN.md sections 7 and 7.1).

League-level baselines (Bm0, Bt0, Bt1, Bh0, Ba0) use only the finished seasons before the target game's season, so their value is constant within a season.
Team-pace baselines (Bt2, Bh1, Ba1) add shrunk team deviations from the target season's earlier games and use ONLY games whose scores were available strictly
before the target game's cutoff (`score_available_at`, the 36-hour rule), exactly like the ratings. A team with no such game gets deviation 0.

    Bt2 = Bt1_S + d_home + d_away,                 d_X = n_X / (n_X + 8) * (tbar_X - Bt1_S)         (tbar_X = mean total of X's available games)
    Bh1 = Bh0_S + s_n(home mean scored - L_S) + s_n(away mean allowed - L_S)       s_n(x) = n / (n + 8) * x,   L_S = (Bh0_S + Ba0_S) / 2
    Ba1 = Ba0_S + s_n(away mean scored - L_S) + s_n(home mean allowed - L_S)

The module reads no market column and no result that is not yet available at the target's cutoff."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .pit import BuildContext, to_ns

N0 = 8.0
FIRST_SEASON = 1999
COLUMNS = ("Bm0", "Bt0", "Bt1", "Bt2", "Bh0", "Ba0", "Bh1", "Ba1", "n_home", "n_away", "fit_max_avail_ns")


def league_means(history: pd.DataFrame, season: int, first_season: int = FIRST_SEASON) -> dict[str, float]:
    """Per-game means over the finished seasons first_season .. season-1 (Bt1: the last three of them). `history` needs season, home_score, away_score."""
    h = history[(history["season"] >= first_season) & (history["season"] < season)]
    if h.empty:
        return {k: np.nan for k in ("Bm0", "Bt0", "Bt1", "Bh0", "Ba0", "max_avail_ns")}
    hs, as_ = h["home_score"].astype("float64"), h["away_score"].astype("float64")
    last3 = h[h["season"] >= season - 3]
    return {"max_avail_ns": float(to_ns(h["score_available_at"]).max()), "Bm0": float((hs - as_).mean()), "Bt0": float((hs + as_).mean()), "Bh0": float(hs.mean()), "Ba0": float(as_.mean()),
            "Bt1": float((last3["home_score"].astype("float64") + last3["away_score"].astype("float64")).mean()) if len(last3) else np.nan}


def _team_games(history: pd.DataFrame) -> dict[tuple[int, str], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """(season, team) -> (availability ns sorted, cumulative points scored, cumulative points allowed)."""
    rows = []
    for side, other in (("home", "away"), ("away", "home")):
        rows.append(pd.DataFrame({"season": history["season"].astype("int64").to_numpy(), "team": history[f"{side}_team"].to_numpy(),
                                  "avail": to_ns(history["score_available_at"]), "scored": history[f"{side}_score"].astype("float64").to_numpy(),
                                  "allowed": history[f"{other}_score"].astype("float64").to_numpy()}))
    t = pd.concat(rows, ignore_index=True).sort_values(["season", "team", "avail"], kind="stable")
    out = {}
    for (s, team), g in t.groupby(["season", "team"], sort=False):
        out[(int(s), str(team))] = (g["avail"].to_numpy(), np.cumsum(g["scored"].to_numpy()), np.cumsum(g["allowed"].to_numpy()))
    return out


def _before(tg, season: int, team: str, cutoff_ns: int):
    """Number of the team's season games whose score was available strictly before the cutoff, and their summed points scored / allowed."""
    rec = tg.get((season, team))
    if rec is None:
        return 0, 0.0, 0.0, -np.inf
    n = int(np.searchsorted(rec[0], cutoff_ns, side="left"))
    return (n, float(rec[1][n - 1]), float(rec[2][n - 1]), float(rec[0][n - 1])) if n else (0, 0.0, 0.0, -np.inf)


def baseline_table(ctx: BuildContext, targets: pd.DataFrame | None = None, first_season: int = FIRST_SEASON) -> pd.DataFrame:
    """The baselines for every target game, indexed by game_id. Uses ctx.history (played games and their availability) and nothing else."""
    t = ctx.targets if targets is None else targets
    hist = ctx.history
    tg = _team_games(hist)
    cache: dict[int, dict[str, float]] = {}
    cut = to_ns(t["cutoff_utc"])
    out = {c: np.full(len(t), np.nan) for c in COLUMNS}
    seasons = t["season"].astype("int64").to_numpy()
    home, away = t["home_team"].to_numpy(), t["away_team"].to_numpy()
    for i in range(len(t)):
        s = int(seasons[i])
        if s not in cache:
            cache[s] = league_means(hist, s, first_season)
        lm = cache[s]
        nh, sh, ah, vh = _before(tg, s, str(home[i]), int(cut[i]))
        na, sa, aa, va = _before(tg, s, str(away[i]), int(cut[i]))
        out["fit_max_avail_ns"][i] = max(lm["max_avail_ns"], vh, va) if np.isfinite(lm["max_avail_ns"]) else np.nan
        for k in ("Bm0", "Bt0", "Bt1", "Bh0", "Ba0"):
            out[k][i] = lm[k]
        out["n_home"][i], out["n_away"][i] = nh, na
        if not np.isfinite(lm["Bt1"]):
            continue
        shrink = lambda n: n / (n + N0)
        d_home = shrink(nh) * ((sh + ah) / nh - lm["Bt1"]) if nh else 0.0
        d_away = shrink(na) * ((sa + aa) / na - lm["Bt1"]) if na else 0.0
        out["Bt2"][i] = lm["Bt1"] + d_home + d_away
        L = (lm["Bh0"] + lm["Ba0"]) / 2.0
        out["Bh1"][i] = lm["Bh0"] + (shrink(nh) * (sh / nh - L) if nh else 0.0) + (shrink(na) * (aa / na - L) if na else 0.0)
        out["Ba1"][i] = lm["Ba0"] + (shrink(na) * (sa / na - L) if na else 0.0) + (shrink(nh) * (ah / nh - L) if nh else 0.0)
    return pd.DataFrame(out, index=t["game_id"].to_numpy())[list(COLUMNS)]
