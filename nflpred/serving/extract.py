"""Build the per-game input extracts for a prediction run at one `as_of` (docs/PHASE3_PLAN.md section 9.1).

Everything the model saw, plus where each input came from and when it became known, is written into a plain dict that is embedded in the
prediction's ledger entry. The values come from the as-of feature frame (`pit.build_frame`), the provenance table (basis and `known_at`
per record, `max_input_known_at` computed from the records used) and the schedule witness; nothing is supplied from outside.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..features import pit
from ..features import provenance as prov
from ..phase3_config import EstimatedRule, load_phase3_config
from ..predictions.engine import EXTRACT_VERSION
from ..predictions.types import iso

B0_GROUPS = ["elo", "context"]


def _num(v):
    return None if v is None or (isinstance(v, float) and not np.isfinite(v)) or pd.isna(v) else float(v)


def _t(v):
    return None if v is None or pd.isna(v) else iso(pd.Timestamp(v).to_pydatetime())


def _sched_value(name: str, v):
    if name == "kickoff_utc":
        return iso(pd.Timestamp(v).to_pydatetime())
    if v is None or v is pd.NA or (not isinstance(v, str) and pd.isna(v)):
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, str):
        return v
    f = float(v)
    return int(f) if f.is_integer() else f


def _availability_block(p, rule: EstimatedRule) -> dict:
    """Decision D12: which records the prediction relied on whose availability time is only ESTIMATED (explicitly identified, by use), how many, and the
    latest conservative upper bound on when any of them could have become available. `binding_game_id` is the record that sets that latest bound."""
    records = {"elo_home": [], "elo_away": [], "indoor": [str(g) for g in p["indoor_est_ids"]], "rating": []}
    bounds: list[tuple[pd.Timestamp, str]] = []
    n_unbounded = int(p["indoor_est_unbounded"])
    for s in ("home", "away"):
        if p[f"elo_{s}_src_basis"] == prov.RULE_EVENT_LAG_ESTIMATED:
            gid = str(p[f"elo_{s}_src_game"])
            records[f"elo_{s}"].append(gid)
            ub = p[f"elo_{s}_src_upper_bound"]
            n_unbounded += int(bool(p[f"elo_{s}_src_unbounded"]))
            if not pd.isna(ub):
                bounds.append((pd.Timestamp(ub), gid))
    if not pd.isna(p["indoor_est_upper_bound"]):
        bounds.append((pd.Timestamp(p["indoor_est_upper_bound"]), "indoor roof history"))
    latest = max(bounds, key=lambda b: b[0]) if bounds else None
    n = sum(len(v) for v in records.values())
    return {"rule": rule.as_dict(),
            "estimated": {"n": n, "records": records, "n_unbounded": n_unbounded, "max_upper_bound": _t(latest[0]) if latest else None,
                          "binding_game_id": latest[1] if latest else None}}


def build_extracts(ctx: pit.BuildContext, features: tuple[str, ...], witness: pd.DataFrame, groups: list[str] | None = None) -> dict[str, dict]:
    """One extract per target game of an as-of context. `witness` is `provenance.schedule_witness(...)` for those games. `groups` are the
    registered feature groups the model's features come from (default: B0's)."""
    if ctx.cutoff != "asof" or ctx.schedule is None:
        raise ValueError("extracts are built from an as-of context")
    ff = pit.build_frame(ctx, list(groups or B0_GROUPS)).df.set_index("game_id")
    rule = load_phase3_config().estimated_rule
    pv = prov.provenance_table(ctx, rule)
    ahead = prov.games_ahead(ctx)
    n_hist, h_hash = prov.history_fingerprint(ctx)
    t = ctx.targets.set_index("game_id")
    as_of = pd.Timestamp(ctx.targets["cutoff_utc"].iloc[0]) if len(ctx.targets) else None
    out = {}
    for gid in t.index:
        r, p, a, w, tr = ff.loc[gid], pv.loc[gid], ahead.loc[gid], witness.loc[gid], t.loc[gid]
        sched = {f: _sched_value(f, tr[f]) for f in prov.SCHEDULE_FIELDS}
        out[gid] = {
            "version": EXTRACT_VERSION, "game_id": gid, "home_team": str(tr["home_team"]), "away_team": str(tr["away_team"]),
            "kickoff_utc": iso(pd.Timestamp(tr["kickoff_utc"]).to_pydatetime()), "as_of": iso(as_of.to_pydatetime()),
            "features": {f: _num(r[f]) for f in features},
            "elo": {s: {"rating": _num(r[f"elo_{s}"]), "src_game_id": (None if p[f"elo_{s}_src_game"] is None or pd.isna(p[f"elo_{s}_src_game"])
                                                                     else str(p[f"elo_{s}_src_game"])),
                        "known_at": _t(p[f"elo_{s}_src_known_at"]), "basis": str(p[f"elo_{s}_src_basis"]), "stale": int(p[f"elo_{s}_stale"])}
                    for s in ("home", "away")},
            "indoor": {"n_avail": int(p["indoor_n_avail"]), "max_known_at": _t(p["indoor_max_known_at"]), "n_estimated": int(p["indoor_n_estimated"]),
                       "n_disallowed_basis": int(p["indoor_n_disallowed_basis"])},
            "history": {"n_games": int(n_hist), "hash": h_hash},
            "schedule": sched, "schedule_hash": str(w["schedule_hash"]), "schedule_witnessed": bool(w["witnessed"]),
            "schedule_witness_reason": str(w["reason"]),
            "games_ahead": {"home": int(a["games_ahead_home"]), "away": int(a["games_ahead_away"])},
            "bases_allowed": bool(p["bases_allowed"]), "n_estimated_inputs": int(p["n_estimated_inputs"]),
            "n_history_after_cutoff": int(p["n_history_after_cutoff"]), "max_input_known_at": _t(p["max_input_known_at"]),
            "availability": _availability_block(p, rule),
        }
        listed = out[gid]["availability"]["estimated"]["n"]
        if listed != out[gid]["n_estimated_inputs"]:
            raise ValueError(f"{gid}: the estimated records listed ({listed}) differ from the estimated inputs counted ({out[gid]['n_estimated_inputs']})")
    return out
