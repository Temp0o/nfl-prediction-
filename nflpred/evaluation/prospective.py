"""The prospective sample for the 65% target (docs/EVALUATION_65_DESIGN.md section 2.2, a PROPOSAL the owner has not adopted).

The function takes ledger entries as `serving.ledger.read_entries` returns them, and the schedule and outcomes of the games in the sample. It picks at most
one qualifying entry per game and builds the report:
1. the official primary-role entry, if there is one;
2. otherwise, only when the owner allows provisional fallbacks (design decision 6), the LAST provisional entry written before kickoff with
   games_ahead_home == games_ahead_away == 0;
3. otherwise the game is MISSING, and it counts as a wrong pick in the primary accuracy. Every game is in the denominator, so selective arming or
   non-issuance cannot subset the sample.

The function reads no file and writes nothing; the caller reads the ledger, read-only, and passes the entries. Log loss, Brier and calibration are computed
on the games that have an entry, never on invented probabilities for missing ones. Coverage is reported by tier. The result is labelled 'operationally
incomplete' if official coverage is below 90%.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import straight_up as SU

OFFICIAL, FALLBACK, MISSING = "official", "provisional_fallback", "missing"


def _ts(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def select_entries(entries: list[dict], games: pd.DataFrame, *, allow_provisional_fallback: bool, role: str = "primary") -> pd.DataFrame:
    """One row per game in `games` (columns game_id, kickoff_utc): source, p_home_win, prediction_id, issued_at, and whether the chosen entry was made for
    a different kickoff than the one played (a rescheduled game; it stays in the sample and is counted). Every entry must belong to `role` (the design
    scores the primary role only); an entry of another role is refused, never silently mixed in. A chosen entry without a usable probability raises
    later in the summary: a malformed official entry is an error to fix, not a game to drop."""
    by_game: dict[str, list[dict]] = {}
    for e in entries:
        if e.get("role", role) != role:
            raise ValueError(f"entry of role {e.get('role')!r} passed for role {role!r}: pass one role's ledger entries")
        if e.get("kind") == "prediction":
            by_game.setdefault(e["game_id"], []).append(e["prediction"])
    rows = []
    for g in games.itertuples(index=False):
        ko = _ts(g.kickoff_utc)
        cands = [p for p in by_game.get(g.game_id, []) if _ts(p["issued_at"]) < ko]
        off = [p for p in cands if p.get("status") == "official"]
        chosen, src = None, MISSING
        if off:
            chosen, src = max(off, key=lambda p: _ts(p["issued_at"])), OFFICIAL      # the ledger allows at most one; max() is only defensive
        elif allow_provisional_fallback:
            prov = [p for p in cands if p.get("status") == "provisional" and p.get("games_ahead_home") == 0 and p.get("games_ahead_away") == 0]
            if prov:
                chosen, src = max(prov, key=lambda p: _ts(p["issued_at"])), FALLBACK
        rows.append({"game_id": g.game_id, "source": src, "p_home_win": float(chosen["p_home_win"]) if chosen else np.nan,
                     "prediction_id": chosen.get("prediction_id") if chosen else None, "issued_at": chosen.get("issued_at") if chosen else None,
                     "kickoff_changed": bool(chosen is not None and _ts(chosen["kickoff_utc"]) != ko)})
    return pd.DataFrame(rows)


def prospective_report(entries: list[dict], games: pd.DataFrame, *, allow_provisional_fallback: bool, primary_tier: bool, market_p_home=None,
                       market_spread=None, target: float = 0.65, n_boot: int = 4000, level: float = 0.95, seed: int = 20261215,
                       alpha_one_sided: float = 0.05, role: str = "primary") -> dict:
    """`games`: game_id, kickoff_utc, season, week, margin (home minus away), is_playoff, for EVERY game of the sample. Returns coverage, the primary
    accuracy and label over all games (a missing entry counts as wrong), the probability metrics on the covered games, and an official-only figure."""
    g = games.reset_index(drop=True)
    sel = select_entries(entries, g, allow_provisional_fallback=allow_provisional_fallback, role=role)
    d = g.join(sel.drop(columns=["game_id"]))
    nt = d["margin"].to_numpy(float) != 0
    cov = {src: int(((d["source"] == src) & nt).sum()) for src in (OFFICIAL, FALLBACK, MISSING)}
    n = int(nt.sum())
    out: dict = {"n_games": int(len(d)), "n_non_tie": n, "coverage": cov, "official_share": cov[OFFICIAL] / n if n else float("nan"),
                 "allow_provisional_fallback": allow_provisional_fallback, "n_kickoff_changed": int((d["kickoff_changed"] & nt).sum())}
    out["operationally_incomplete"] = bool(n and out["official_share"] < 0.9)
    # primary: every non-tie game; a missing entry is a wrong pick (its probability is set to the wrong side only for this count)
    home_won = d["margin"].to_numpy(float) > 0
    p_primary = np.where(d["source"] == MISSING, np.where(home_won, 0.0, 1.0), d["p_home_win"].to_numpy(float))
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):              # the probability metrics of this call are discarded below
        prim = SU.straight_up_summary(d["margin"], p_primary, d["season"], d["week"], tier="prospective", primary_tier=primary_tier, is_playoff=d["is_playoff"],
                                      target=target, n_boot=n_boot, level=level, seed=seed, alpha_one_sided=alpha_one_sided)
    keep = ("n", "correct", "accuracy", "exact", "exact_one_sided_95_lower", "alpha_one_sided", "cluster_bootstrap", "label", "target_met_point_estimate", "by_season", "n_ties_excluded")
    out["primary_all_games"] = {k: prim[k] for k in keep}
    for k in ("by_season",):
        for v in out["primary_all_games"][k].values():
            v.pop("logloss", None), v.pop("brier", None)
    has = (d["source"] != MISSING).to_numpy()
    mp = None if market_p_home is None else np.asarray(market_p_home, dtype=float)
    ms = None if market_spread is None else np.asarray(market_spread, dtype=float)
    for name, mask in (("covered_games", has), ("official_only", (d["source"] == OFFICIAL).to_numpy())):
        if mask.sum() and (d.loc[mask, "margin"] != 0).any():
            r = SU.straight_up_summary(d.loc[mask, "margin"], d.loc[mask, "p_home_win"], d.loc[mask, "season"], d.loc[mask, "week"], tier="prospective",
                                       primary_tier=False, is_playoff=d.loc[mask, "is_playoff"], market_p_home=None if mp is None else mp[mask],
                                       market_spread=None if ms is None else ms[mask], target=target, n_boot=n_boot, level=level, seed=seed,
                                       alpha_one_sided=alpha_one_sided)
            r["label"] = None                                                        # only the all-games figure carries the label
            out[name] = r
        else:
            out[name] = None
    return out
