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
LOOK_ALPHA = {1: 0.02, 2: 0.03}                     # design 2.9: Look 1 (2027-28, about 570 games) and Look 2 (about 1,770 games)
ACCUMULATING = "prospective: accumulating, no claim"


def _ts(x) -> pd.Timestamp:
    """UTC timestamp. A naive time is refused: read as UTC, a local time would move an entry across kickoff (as `types.utc` also refuses)."""
    t = pd.Timestamp(x)
    if t.tzinfo is None:
        raise ValueError(f"timestamp {x!r} has no time zone: refused, because a naive time hides which side of kickoff it is on")
    return t.tz_convert("UTC")


def _is_zero(x) -> bool:
    """True only for a numeric zero: None, a missing field and booleans (False == 0 in Python) do not make a provisional entry eligible."""
    return x is not None and not isinstance(x, (bool, np.bool_)) and x == 0


def select_entries(entries: list[dict], games: pd.DataFrame, *, allow_provisional_fallback: bool, role: str = "primary") -> pd.DataFrame:
    """One row per game in `games` (columns game_id, kickoff_utc): source, p_home_win, prediction_id, issued_at, and whether the chosen entry was made for
    a different kickoff than the one played (a rescheduled game; it stays in the sample and is counted). Every entry must belong to `role` (the design
    scores the primary role only); an entry of another role is refused, never silently mixed in. A chosen entry without a usable probability raises
    later in the summary: a malformed official entry is an error to fix, not a game to drop."""
    if len(games) == 0:
        raise ValueError("no games: the prospective sample is empty")
    if games["game_id"].duplicated().any():
        raise ValueError("games lists a game more than once: each game is counted once")
    by_game: dict[str, list[dict]] = {}
    for e in entries:
        inner = e.get("prediction", {}).get("role", role) if isinstance(e.get("prediction"), dict) else role
        if e.get("role") != role or inner != role:
            raise ValueError(f"entry of role {e.get('role')!r} (prediction role {inner!r}) passed for role {role!r}: pass one role's ledger entries")
        if e.get("kind") == "prediction":
            by_game.setdefault(e["game_id"], []).append(e["prediction"])
    rows = []
    for g in games.itertuples(index=False):
        ko = _ts(g.kickoff_utc)
        for p in by_game.get(g.game_id, []):
            if p.get("issued_at") is None:
                raise ValueError(f"entry for game {g.game_id!r} has no issued_at: an entry without an issue time cannot be placed before kickoff")
        cands = [p for p in by_game.get(g.game_id, []) if _ts(p["issued_at"]) < ko]
        off = [p for p in cands if p.get("status") == "official"]
        chosen, src = None, MISSING
        if off:
            chosen, src = max(off, key=lambda p: _ts(p["issued_at"])), OFFICIAL      # the ledger allows at most one; max() is only defensive
        elif allow_provisional_fallback:
            prov = [p for p in cands if p.get("status") == "provisional" and _is_zero(p.get("games_ahead_home")) and _is_zero(p.get("games_ahead_away"))]
            if prov:
                chosen, src = max(prov, key=lambda p: _ts(p["issued_at"])), FALLBACK
        if chosen is not None:
            pv = chosen.get("p_home_win")
            if pv is None or isinstance(pv, bool) or not np.isfinite(float(pv)):
                raise ValueError(f"entry {chosen.get('prediction_id')!r} for game {g.game_id!r} has no usable probability (p_home_win={pv!r})")
        rows.append({"game_id": g.game_id, "source": src, "p_home_win": float(chosen["p_home_win"]) if chosen else np.nan,
                     "prediction_id": chosen.get("prediction_id") if chosen else None, "issued_at": chosen.get("issued_at") if chosen else None,
                     "kickoff_changed": bool(chosen is not None and _ts(chosen["kickoff_utc"]) != ko)})
    return pd.DataFrame(rows)


def prospective_report(entries: list[dict], games: pd.DataFrame, *, allow_provisional_fallback: bool, primary_tier: bool, look: int | None,
                       market_p_home=None, market_spread=None, target: float = 0.65, n_boot: int = 4000, level: float = 0.95, seed: int = 20261215,
                       role: str = "primary") -> dict:
    """`games`: game_id, kickoff_utc, season, week, margin (home minus away), is_playoff, for EVERY game of the sample. Returns coverage, the primary
    accuracy and label over all games (a missing entry counts as wrong), the probability metrics on the covered games, and an official-only figure.

    `look` is required: 1 or 2 (design 2.9; one-sided alpha 0.02 or 0.03), or None for the annual descriptive table, which is labelled
    'accumulating, no claim'. Only a primary-role, primary-tier figure at a look can satisfy the requirement; a shadow model never does. If official
    coverage is below 90% the label says 'operationally incomplete' (design 2.2)."""
    if len(games) == 0:
        raise ValueError("no games: the prospective sample is empty")
    if look is not None and look not in LOOK_ALPHA:
        raise ValueError(f"look must be 1, 2 or None, not {look!r}")
    alpha_one_sided = LOOK_ALPHA.get(look, 0.05)
    primary_tier = bool(primary_tier and role == "primary")
    g = games.reset_index(drop=True)
    sel = select_entries(entries, g, allow_provisional_fallback=allow_provisional_fallback, role=role)
    d = g.join(sel.drop(columns=["game_id"]))
    margin = d["margin"].to_numpy(dtype="float64", na_value=np.nan)
    if not np.isfinite(margin).all():
        raise ValueError("margin must be a finite number for every game: an unplayed game or a missing result cannot be scored")
    d["margin"] = margin
    nt = margin != 0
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
    out["look"] = look
    if look is None:
        out["primary_all_games"]["label"], out["primary_all_games"]["target_met_point_estimate"] = ACCUMULATING, None
    elif out["operationally_incomplete"] and out["primary_all_games"]["label"]:
        out["primary_all_games"]["label"] += " (operationally incomplete: official coverage below 90%)"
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
            r["label"], r["target_met_point_estimate"] = None, None                  # only the all-games figure carries the label or a claim
            out[name] = r
        else:
            out[name] = None
    return out
