"""Depth-chart override of who is EXPECTED to start, for the proposed "QB+" challenger (docs/research/STATS_MEMO_ROUND3_2026-12-16.md).

NOT part of B0, F1 or any registered model. F9's expected starter is the previous game's starter; the timestamped depth charts (2025 on) name the
quarterback more often. The wording is fixed by the memo, without looking at results: QB1 on the last depth-chart snapshot before the cutoff, unless
that player is listed Out or Doubtful at the cutoff, in which case QB2. Where there is no snapshot, F9's own rule stands.

On a side with a chart, a player listed Out or Doubtful is also never offered as the replacement candidate. "Out or Doubtful" is F9's frozen
category, which includes a practice status of Out.

The override replaces the candidate inside F9's existing expected-starter step (`ctx.scratch["starter_state"]`), so F9's value engine, starter tables
and column are used unchanged. Like every F9 input it never reads the target game's actual starter.
"""
from __future__ import annotations

import pandas as pd

from ..data.asof import LeakageError
from . import qb
from .pit import BuildContext


def chart_quarterbacks(depth_rows: pd.DataFrame) -> pd.DataFrame:
    """(game_id, team, qb1, qb2, chart_known_at) from `PregameData.depth_asof` rows: already the last snapshot before each game's cutoff."""
    if not len(depth_rows):                              # depth_asof gives no rows and no columns when the chart table failed validation
        return pd.DataFrame(columns=["game_id", "team", "qb1", "qb2", "chart_known_at"])
    q = depth_rows[(depth_rows["slot"] == "QB") & depth_rows["depth_rank"].isin([1, 2]) & depth_rows["gsis_id"].notna()]
    if q.duplicated(["game_id", "team", "depth_rank"]).any():
        raise ValueError("a depth-chart snapshot names two quarterbacks at the same rank")
    if q.empty:
        return pd.DataFrame(columns=["game_id", "team", "qb1", "qb2", "chart_known_at"])
    wide = q.pivot(index=["game_id", "team"], columns="depth_rank", values="gsis_id").rename(columns={1: "qb1", 2: "qb2"})
    wide["chart_known_at"] = q.groupby(["game_id", "team"])["known_at"].max()
    wide = wide.reset_index()
    for c in ("qb1", "qb2"):
        if c not in wide:
            wide[c] = None
    return wide[["game_id", "team", "qb1", "qb2", "chart_known_at"]]


def apply_override(ctx: BuildContext, depth_rows: pd.DataFrame) -> dict:
    """Replace the expected starter of every side that has a chart. Must run before any F9 quantity is computed on `ctx`.

    Returns counts: sides with a chart, sides whose expected starter changed, sides moved to QB2 because QB1 was ruled out."""
    if "starter_probs" in ctx.scratch or "mixture" in ctx.scratch:
        raise ValueError("the override must be applied before the starter probabilities are computed on this context")
    st = qb.starter_state(ctx).copy()
    chart = chart_quarterbacks(depth_rows)
    merged = st[["game_id", "team", "cutoff_utc"]].merge(chart, on=["game_id", "team"], how="left", validate="m:1")
    late = merged["chart_known_at"].notna() & (merged["chart_known_at"] >= merged["cutoff_utc"])
    if late.any():
        raise LeakageError(f"{int(late.sum())} depth-chart snapshot(s) are not strictly before the cutoff")

    report, has_report = {}, set()
    if ctx.injuries is not None:
        status, rows = ctx.injuries
        has_report = set(zip(status.loc[status["availability"] == "available", "game_id"], status.loc[status["availability"] == "available", "team"]))
        report = {(g, tm, pid): (rs, ps) for g, tm, pid, rs, ps in zip(rows["game_id"], rows["team"], rows["gsis_id"], rows["report_status"],
                                                                       rows["practice_status"])}

    def category(g, team, who) -> str:                                   # the same categories as qb.starter_state
        if (g, team) not in has_report:
            return "unknown"
        rep = report.get((g, team, who))
        return "not_listed" if rep is None else qb._injury_category(*rep)

    n_chart = n_changed = n_backup = 0
    c1, c2, cat = st["c1"].to_numpy(dtype=object).copy(), st["c2"].to_numpy(dtype=object).copy(), st["category"].to_numpy(dtype=object).copy()
    for i, (g, team, qb1, qb2) in enumerate(zip(merged["game_id"], merged["team"], merged["qb1"], merged["qb2"])):
        if pd.isna(qb1):
            continue
        n_chart += 1
        who, kind = qb1, category(g, team, qb1)
        if kind == "out_doubtful" and not pd.isna(qb2):
            who, kind = qb2, category(g, team, qb2)
            n_backup += 1
        others = (c2[i],)
        if pd.isna(c1[i]) or who != c1[i]:
            n_changed += 1
            others = (c1[i], c2[i])                                      # the previous starter first, else the old second candidate
            c1[i] = who
        # the replacement candidate is never the expected starter, nor a player listed Out or Doubtful
        c2[i] = next((x for x in others if not pd.isna(x) and x != who and category(g, team, x) != "out_doubtful"), None)
        cat[i] = kind
    st["c1"], st["c2"], st["category"] = c1, c2, cat
    ctx.scratch["starter_state"] = st
    return {"sides_with_chart": n_chart, "sides_changed": n_changed, "sides_moved_to_qb2": n_backup}
