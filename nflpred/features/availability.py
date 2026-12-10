"""When does a finished game's information become usable? Two tiers that are never assumed to coincide.

stats tier : play-by-play derived statistics (EPA, success, sacks, ...). Phase 1 rule, `result_available_at`
             (game end + 36 h). Never changed here.
score tier : final scores (Elo, score-margin ridge). Follows the Phase 1 rule by default. The labelled sensitivity
             study (`ScoreRule(delay_hours=d)`) moves ONLY this tier to game end + d hours, and only for games
             whose end time is observed from play-by-play and whose Phase 1 result time came from that observed
             end. Estimated game ends keep the conservative rule, so no availability time is ever invented.

`prior_gap_table` reproduces the Phase 1 "18.5%" statistic with its causes: a gap is *schedule-forced* when the
previous game had not even finished at the cutoff, and *rule-induced* when it had finished but the buffer had not
elapsed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import AsOfCfg
from .config import Phase2Cfg

SLOTS = ("Thu", "Fri", "Sat", "Sun early", "Sun late", "Sun night", "Mon", "Other")


@dataclass(frozen=True)
class ScoreRule:
    """delay_hours=None: scores follow the Phase 1 rule (the default). Otherwise game end + delay (sensitivity only)."""
    delay_hours: float | None = None

    @property
    def name(self) -> str:
        return "phase1" if self.delay_hours is None else f"game_end_plus_{self.delay_hours:g}h"


PHASE1_RULE = ScoreRule(None)


def game_availability(dim_game: pd.DataFrame, rule: ScoreRule, p2: Phase2Cfg) -> pd.DataFrame:
    """One row per game: stats_available_at (always the Phase 1 rule), score_available_at and its basis."""
    need = {"game_id", "result_available_at", "result_available_basis", "game_end_utc", "game_end_basis"}
    missing = need - set(dim_game.columns)
    if missing:
        raise ValueError(f"dim_game lacks {sorted(missing)}")
    out = dim_game[["game_id"]].copy()
    stats = dim_game["result_available_at"]
    out["stats_available_at"] = stats
    out["score_available_at"] = stats
    out["score_basis"] = np.where(stats.notna(), "phase1_rule", "not_played")
    if rule.delay_hours is not None:
        fast = ((dim_game["game_end_basis"] == p2.fast_end_basis)
                & (dim_game["result_available_basis"] == p2.fast_result_basis) & dim_game["game_end_utc"].notna())
        shifted = dim_game["game_end_utc"] + pd.Timedelta(hours=rule.delay_hours)
        out["score_available_at"] = shifted.where(fast, stats)
        out["score_basis"] = np.where(fast, f"game_end_plus_{rule.delay_hours:g}h", out["score_basis"])
        both = out["score_available_at"].notna() & stats.notna()
        if (out.loc[both, "score_available_at"] > stats[both]).any():
            raise ValueError("a score became available later than its statistics; the sensitivity delay must be <= the Phase 1 buffer")
    return out


def kickoff_slot(kickoff_utc: pd.Series, tz: str) -> pd.Series:
    """Broadcast slot of a game from its local kickoff: Thu, Fri, Sat, Sun early (<15:00), Sun late (<19:00), Sun night, Mon."""
    et = pd.to_datetime(kickoff_utc, utc=True).dt.tz_convert(tz)
    dow = et.dt.dayofweek
    hour = et.dt.hour + et.dt.minute / 60
    cond = [dow == 3, dow == 4, dow == 5, (dow == 6) & (hour < 15), (dow == 6) & (hour < 19), dow == 6, dow == 0]
    return pd.Series(np.select(cond, list(SLOTS[:7]), "Other"), index=kickoff_utc.index)


def prior_gap_table(dim_game: pd.DataFrame, avail: pd.DataFrame, cutoff: str, asof: AsOfCfg, p2: Phase2Cfg) -> pd.DataFrame:
    """One row per played team-game that has an earlier game. `cutoff` is 'early' or 'final'.

    Columns include stats_gap / score_gap (previous result not available strictly before the cutoff), forced (the
    previous game had not finished by the cutoff) and the previous game's slot and end basis."""
    col = {"early": "cutoff_early_utc", "final": "cutoff_final_utc"}.get(cutoff)
    if col is None:
        raise ValueError("cutoff must be 'early' or 'final'")
    played = dim_game[dim_game["is_played"]].merge(avail, on="game_id", validate="1:1")
    keep = ["game_id", "season", "kickoff_utc", col, "game_end_utc", "game_end_basis", "stats_available_at", "score_available_at"]
    long = pd.concat([played[keep + ["home_team"]].rename(columns={"home_team": "team"}),
                      played[keep + ["away_team"]].rename(columns={"away_team": "team"})], ignore_index=True)
    long = long.rename(columns={col: "cutoff_utc"}).sort_values(["team", "kickoff_utc"], kind="stable").reset_index(drop=True)
    g = long.groupby("team", sort=False)
    for c in ("game_id", "kickoff_utc", "game_end_utc", "game_end_basis", "stats_available_at", "score_available_at"):
        long["prev_" + c] = g[c].shift()
    out = long[long["prev_game_id"].notna()].copy()
    out["stats_gap"] = out["prev_stats_available_at"] >= out["cutoff_utc"]
    out["score_gap"] = out["prev_score_available_at"] >= out["cutoff_utc"]
    out["forced"] = out["prev_game_end_utc"] >= out["cutoff_utc"]
    out["prev_slot"] = kickoff_slot(out["prev_kickoff_utc"], asof.timezone)
    out["window"] = [p2.window_of(int(s)) for s in out["season"]]
    return out.reset_index(drop=True)


def _share(df: pd.DataFrame, col: str) -> dict:
    n = int(len(df))
    k = int(df[col].sum())
    return {"n": n, "gap": k, "share": (k / n) if n else float("nan")}


def gap_report(dim_game: pd.DataFrame, asof: AsOfCfg, p2: Phase2Cfg) -> dict:
    """Everything the availability report states, as plain data (frames converted to records by `render_markdown`)."""
    base = game_availability(dim_game, PHASE1_RULE, p2)
    early = prior_gap_table(dim_game, base, "early", asof, p2)
    final = prior_gap_table(dim_game, base, "final", asof, p2)
    scored = early[early["season"] >= p2.window("tune")[0]]
    rep: dict = {}
    rep["early_all"] = _share(early, "stats_gap")
    rep["final_all"] = _share(final, "stats_gap")
    rep["early_scored"] = _share(scored, "stats_gap")
    gaps = early[early["stats_gap"]]
    rep["forced"] = int(gaps["forced"].sum())
    rep["rule_induced"] = int((~gaps["forced"]).sum())
    rep["by_window"] = (early.groupby("window").apply(lambda d: pd.Series(_share(d, "stats_gap")), include_groups=False)
                        .reindex(["warmup", "tune", "confirm", "validation", "contaminated", "live"]).dropna(how="all"))
    sc = scored.groupby("prev_slot").apply(lambda d: pd.Series({**_share(d, "stats_gap")}), include_groups=False)
    sc["share_of_all_gaps"] = sc["gap"] / sc["gap"].sum()
    rep["by_prev_slot_scored"] = sc.reindex([s for s in SLOTS if s in sc.index])
    rep["by_end_basis_2005plus"] = (early[early["season"] >= 2005].groupby("prev_game_end_basis")
                                    .apply(lambda d: pd.Series(_share(d, "stats_gap")), include_groups=False))
    per_game = early.groupby("game_id")["stats_gap"].sum()
    per_game = per_game[per_game.index.isin(scored["game_id"])]
    rep["stale_teams_per_game_scored"] = per_game.value_counts(normalize=True).sort_index().to_dict()
    # Score-tier sensitivity (D1): only the score tier moves; the stats tier stays on the Phase 1 rule.
    rows = [{"score_rule": "phase1 (36h; default)", **_share(scored, "stats_gap")}]
    for d in p2.score_delays:
        av = game_availability(dim_game, ScoreRule(d), p2)
        t = prior_gap_table(dim_game, av, "early", asof, p2)
        t = t[t["season"] >= p2.window("tune")[0]]
        rows.append({"score_rule": f"scores at game end + {d:g}h", **_share(t, "score_gap")})
    rep["score_sensitivity_early_scored"] = pd.DataFrame(rows).set_index("score_rule")
    rep["stats_tier_early_scored_unchanged"] = rep["early_scored"]
    # How a Phase 1 buffer change would look (descriptive; the buffer itself is NOT changed).
    buf = []
    for b in (0, 6, 12, 24, 36, 48):
        a = scored["prev_game_end_utc"] + pd.Timedelta(hours=b)
        buf.append({"buffer_hours": b, "gap_share": float((a >= scored["cutoff_utc"]).mean())})
    rep["buffer_sensitivity_scored"] = pd.DataFrame(buf).set_index("buffer_hours")
    return rep


def _md_table(df: pd.DataFrame, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    cols = [df.index.name or ""] + list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        cells = [str(idx)]
        for c in df.columns:
            v = row[c]
            if c in fmt:
                cells.append(fmt[c].format(v))
            elif c in ("n", "gap"):
                cells.append(f"{int(v):,}")
            elif isinstance(v, (float, np.floating)):
                cells.append(f"{v:.4f}" if abs(v) < 10 else f"{v:.0f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_markdown(rep: dict) -> str:
    pct = lambda d: f"{d['gap']:,} of {d['n']:,} ({d['share']:.1%})"
    out = ["# Phase 2 availability report", "",
           "Generated by `python -m nflpred phase2 availability`. Read-only: no Phase 1 table or rule is changed.", "",
           "## Prior-result gap (a team-game whose previous game's result is not usable at the cutoff)", "",
           f"- early cutoff, all seasons: {pct(rep['early_all'])}",
           f"- early cutoff, scored seasons (2009+): {pct(rep['early_scored'])}",
           f"- final cutoff, all seasons: {pct(rep['final_all'])}",
           f"- of the early-cutoff gaps: **{rep['forced']} forced by the schedule** (previous game still unfinished at the cutoff), "
           f"{rep['rule_induced']:,} caused by the 36 h buffer rule", "",
           "### By window (early cutoff)", "", _md_table(rep["by_window"], {"share": "{:.1%}"}), "",
           "### By slot of the previous game (early cutoff, scored seasons)", "",
           _md_table(rep["by_prev_slot_scored"], {"share": "{:.1%}", "share_of_all_gaps": "{:.1%}"}), "",
           "### By how the previous game's end was obtained (early cutoff, 2005+)", "",
           _md_table(rep["by_end_basis_2005plus"], {"share": "{:.1%}"}), "",
           "### Teams with a stale prior result per game (early cutoff, scored seasons)", "",
           ", ".join(f"{int(k)} teams: {v:.1%}" for k, v in rep["stale_teams_per_game_scored"].items()), "",
           "## Sensitivity (descriptive; the Phase 1 rule is unchanged)", "",
           "Score tier only (stats tier stays on the 36 h rule, so its gap stays "
           f"{rep['early_scored']['share']:.1%}):", "",
           _md_table(rep["score_sensitivity_early_scored"], {"share": "{:.2%}"}), "",
           "Hypothetical uniform buffer (for reference only):", "",
           _md_table(rep["buffer_sensitivity_scored"], {"gap_share": "{:.2%}"}), ""]
    return "\n".join(out)
