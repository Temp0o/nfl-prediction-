"""G1 review report: a plain-text account of an in-memory provisional pass. Not a ledger; nothing here is an official record."""
from __future__ import annotations

from collections import Counter

from ..predictions.artifact import ModelArtifact
from ..predictions.engine import Outcome, provenance_summary
from ..predictions.types import iso


def render_g1(art: ModelArtifact, outcomes: dict[str, Outcome], extracts: dict[str, dict], meta: dict, info) -> str:
    rows = sorted(outcomes.values(), key=lambda o: extracts[o.game_id]["kickoff_utc"])
    status = Counter(o.status for o in rows)
    reasons = Counter(r for o in rows for r in o.reasons)
    proj = sum(1 for o in rows if o.prediction is not None and o.prediction.projection)
    L = ["# Phase 3 G1 review: provisional pass (in memory, not a ledger)", "",
         "Every prediction below is `provisional`: nothing was recorded in any ledger, nothing was scored, and no reserved window was touched.",
         "", "## Provenance of this run", "",
         f"- data snapshot `{info.snapshot_id}`, created {iso(info.created_at)}; data horizon {iso(info.data_horizon)} "
         f"({info.n_raw_files} raw files, fetch kinds {dict(info.raw_fetch_kinds)})",
         f"- as_of = data horizon = {iso(meta['as_of'])}; issued_at = {iso(meta['issued_at'])}",
         f"- model `{art.model_id}` ({art.model_name} {art.model_version}); trained on seasons {art.train['first_season']}-{art.train['last_season']} "
         f"(n classifier {art.train['n_classifier']}, n margin {art.train['n_margin']}); latest training result known at {art.train['max_known_at']}; "
         f"code commit `{art.code_commit[:12]}`",
         f"- schedule witness: {meta['witness_snapshot_id'] or 'none'} ({meta['witness_reason']})",
         f"- games not yet kicked off at as_of: {meta['n_targets']}; started before this run (not recorded): {len(meta['started_before_issue'])}",
         f"- history games usable at as_of: {meta['n_history_games']}", "", "## Status", "",
         f"- statuses: {dict(status)}; projections (a team has unplayed games ahead): {proj}",
         f"- reasons not official: {dict(reasons)}", "",
         "No game can be `official` in this pass: official status needs issuance at or after the game's own final cutoff, a witnessed schedule "
         "and no games ahead for either team.", "", "## Predictions", "",
         "| game | kickoff (UTC) | p(home) | margin | sd | ahead h/a | basis (h/a) | max input known | degraded | status |",
         "|---|---|---:|---:|---:|---|---|---|---|---|"]
    for o in rows:
        x = extracts[o.game_id]
        if o.prediction is None:
            L.append(f"| {o.game_id} | {x['kickoff_utc'][:16]} | - | - | - | {x['games_ahead']['home']}/{x['games_ahead']['away']} | - | - | - | withheld: {o.reasons[0][:60]} |")
            continue
        p = o.prediction
        L.append(f"| {o.game_id} | {x['kickoff_utc'][:16]} | {p.p_home_win:.3f} | {p.margin_mean:+.1f} | {p.margin_sd:.2f} | "
                 f"{p.games_ahead_home}/{p.games_ahead_away} | {x['elo']['home']['basis'][5:]}/{x['elo']['away']['basis'][5:]} | "
                 f"{iso(p.max_input_known_at)[:16]} | {len(p.degraded)} | {p.status} |")
    first = next((o for o in rows if o.prediction is not None), None)
    if first is not None:
        L += ["", "## One entry in full (as it would be recorded)", "", "```json", _dump({"prediction": first.prediction.to_dict(),
              "provenance_summary": provenance_summary(extracts[first.game_id])}), "```"]
    return "\n".join(L) + "\n"


def _dump(obj) -> str:
    import json
    return json.dumps(obj, indent=1, sort_keys=True, allow_nan=False)
