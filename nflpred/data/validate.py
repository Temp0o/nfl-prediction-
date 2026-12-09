"""Automated validation of the Phase 1 data layer.

`nflpred data validate` writes data/v1/reports/<UTC>/:
    summary.json          machine-readable verdict + counts
    checks.csv            every check with level (ERROR | WARN | INFO), pass/fail and detail
    coverage_matrix.csv   per season: games, play-by-play, team/QB rows, snaps, injuries, depth charts
    report.md             human-readable summary
    recon_scores.csv      EVERY game whose score differs between the schedule file and play-by-play
    recon_team_stats.csv  EVERY team-game statistic that differs from nflverse's team-stats table, classified
    recon_qb_vs_team.csv  EVERY team-game where QB rows do not add up to the team row
    recon_starters.csv    EVERY game where our first-dropback QB differs from the schedule file's listed starter
    injury_timing.csv     per-season injury timestamp coverage and lead time before kickoff

A mismatch is `explained` only when an explicit, reproducible rule accounts for it (the rule name is written next to it);
otherwise it is `unexplained`. Nothing is rounded away: aggregates are computed from these files, not instead of them.
ERROR checks block snapshot creation; WARN checks are reported.
"""
from __future__ import annotations

import datetime as dt
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from ..provenance import sha256_file, utc_now_iso
from .build import PBP_PATTERN, load_state, raw_files
from ..models.base import MARKET_PATTERN
from .ids import TEAM_ALIASES, map_teams
from .pregame import PregameData
from .schema import read_table, table_path
from .settings import DataCfg
from .snapshot import SnapshotStore
from .tables import assemble, depth, dims, games, injuries, pbp, registry, snaps

LEVELS = ("ERROR", "WARN", "INFO")
STATS_TEAM_PATTERN = r"stats_team_week_(\d{4})\.csv\.gz"
CORE_STATS = ("attempts", "completions", "pass_yards", "pass_td", "int", "sacks", "carries", "rush_yards", "rush_td")


@dataclass
class Check:
    name: str
    level: str
    ok: bool
    detail: str = ""
    group: str = ""


@dataclass
class Ctx:
    cfg: Config
    dcfg: DataCfg
    tables: dict
    out: Path | None = None
    checks: list = field(default_factory=list)

    def add(self, name, level, ok, detail="", group=""):
        self.checks.append(Check(name, level, bool(ok), detail, group))
        return ok


def _load(dcfg: DataCfg) -> dict:
    out = {}
    for s in registry.ALL_SCHEMAS:
        out[s.name] = read_table(table_path(dcfg.market_dir if s.group == "market" else dcfg.core_dir, s), s)
    return out


# ============================================================ structure
def check_structure(c: Ctx) -> None:
    T = c.tables
    for s in registry.ALL_SCHEMAS:  # read_table already enforced dtypes, non-null columns and key uniqueness
        c.add(f"schema_and_keys:{s.name}", "ERROR", True, f"{len(T[s.name]):,} rows", "structure")
    bad = [col for s in registry.ALL_SCHEMAS if s.group == "core" for col in s.names if MARKET_PATTERN.search(col)]
    c.add("market_columns_absent_from_core_tables", "ERROR", not bad, f"offending columns: {bad}" if bad else "no core column matches the market pattern", "market")
    bad_read = [col for col in pbp.PBP_COLUMNS if MARKET_PATTERN.search(col) or col.startswith("vegas")]
    c.add("market_columns_never_read_from_pbp", "ERROR", not bad_read, f"{bad_read}" if bad_read else f"{len(pbp.PBP_COLUMNS)} play-by-play columns read, none market-derived", "market")

    dg, tg, qb = T["dim_game"], T["team_game"], T["qb_game"]
    played_pbp = dg[dg.is_played & dg.has_pbp]
    per_game = tg.groupby("game_id").size()
    c.add("team_game_two_rows_per_pbp_game", "ERROR", set(per_game.index) == set(played_pbp.game_id) and (per_game == 2).all(),
          f"{len(per_game)} games with team rows; {len(played_pbp)} played games with play-by-play", "structure")
    c.add("qb_game_games_known", "ERROR", qb.game_id.isin(dg.game_id).all(), "", "structure")
    missing_pbp = dg[dg.is_played & ~dg.has_pbp]
    c.add("played_games_without_pbp", "WARN", missing_pbp.empty, f"{len(missing_pbp)}: {missing_pbp.game_id.tolist()}", "coverage")
    no_snap = dg[dg.is_played & (dg.season >= 2013) & ~dg.has_snaps]
    c.add("played_games_since_2013_without_snaps", "WARN", no_snap.empty, f"{len(no_snap)}: {no_snap.game_id.tolist()[:10]}", "coverage")
    sn = T["player_game_snaps"]
    c.add("snaps_games_known", "ERROR", sn.game_id.isin(dg.game_id).all(), f"{int((~sn.game_id.isin(dg.game_id)).sum())} snap rows with an unknown game", "structure")
    qid = qb.qb_id.isin(T["dim_player"].gsis_id)
    c.add("qb_ids_in_player_dimension", "WARN", qid.mean() > 0.999, f"{qid.mean():.5%} of QB rows map to dim_player ({int((~qid).sum())} do not)", "ids")
    matched = (sn.id_match_method == "pfr_crosswalk").mean()
    c.add("snap_ids_crosswalk_rate", "WARN", matched > 0.99, f"{matched:.3%} of snap rows mapped PFR -> GSIS; unmatched rows keep a null id", "ids")
    inj = T["injury_report"]
    unmatched = inj[inj.game_id.isna()]
    c.add("injury_rows_matched_to_a_game", "WARN", len(unmatched) / len(inj) < 0.01,
          f"{len(unmatched)} of {len(inj)} injury rows ({len(unmatched) / len(inj):.3%}) have no game that week (bye or week mismatch)", "ids")
    ageless = T["depth_chart"]
    c.add("weekly_depth_never_timestamped", "ERROR", ageless[ageless.regime == "weekly_2001_2024"].known_at.isna().all(),
          "weekly depth rows carry no known_at, so no pregame accessor can return them", "timing")


# ============================================================ era gating, missing vs zero
def check_missing_vs_zero(c: Ctx) -> None:
    tg, qb = c.tables["team_game"], c.tables["qb_game"]
    g = pbp.GATE_SEASON
    for name, df in (("team_game", tg), ("qb_game", qb)):
        cols = [x for x in df.columns if x.endswith(("air_yards_sum", "air_yards_n", "cpoe_sum", "cpoe_n"))]
        early_null = df.loc[df.season < g, cols].isna().all().all()
        late_nonnull = df.loc[df.season >= g, cols].notna().mean().min()
        c.add(f"era_gate_null_before_{g}:{name}", "ERROR", early_null, f"{len(cols)} era-gated columns are entirely null before {g} (unavailable, not zero)", "missing_vs_zero")
        c.add(f"era_gate_populated_from_{g}:{name}", "ERROR", late_nonnull == 1.0, f"min non-null share from {g}: {late_nonnull:.4f}", "missing_vs_zero")
    numeric = tg.select_dtypes(include="number").columns
    neg = [col for col in numeric if (col.endswith("_n") or col.startswith(("off_pass_att", "off_compl"))) and (tg[col] < 0).any()]
    c.add("counts_non_negative", "ERROR", not neg, f"{neg}", "missing_vs_zero")
    unclass = tg.off_n_unclassified.sum() / max(1, (tg.off_dropback_n + tg.off_rush_n).sum())
    c.add("unclassified_scrimmage_plays_share", "WARN", unclass < 0.001, f"{unclass:.5%} of scrimmage plays are neither dropback nor designed rush", "missing_vs_zero")
    miss = tg.off_n_epa_missing.sum()
    c.add("scrimmage_plays_with_null_epa", "WARN", miss == 0, f"{int(miss)} plays excluded because EPA is null in the source", "missing_vs_zero")
    snaps_df = c.tables["player_game_snaps"]
    c.add("snap_counts_have_no_nulls", "ERROR", not snaps_df[["offense_snaps", "defense_snaps", "st_snaps"]].isna().any().any(), "", "missing_vs_zero")
    cov = c.tables["injury_coverage"]
    cp = cov.status.value_counts().to_dict()
    c.add("injury_missing_is_not_zero", "INFO", True, f"team-game coverage statuses: {cp}. 'no_report_rows' means missing, never 'healthy'.", "missing_vs_zero")


# ============================================================ timing
def check_timing(c: Ctx) -> None:
    pg = PregameData(c.cfg, c.dcfg)
    pg.__dict__["_tables"] = {s.name: c.tables[s.name] for s in registry.ALL_SCHEMAS if s.group == "core"}
    dg = c.tables["dim_game"]
    played = dg[dg.is_played]
    c.add("played_games_have_result_availability", "ERROR", played.result_available_at.notna().all(), f"{len(played)} played games", "timing")
    basis = played.result_available_basis.value_counts().to_dict()
    c.add("result_availability_basis_counts", "INFO", True, f"{basis}", "timing")
    c.add("game_end_basis_counts", "INFO", True, f"{played.game_end_basis.value_counts().to_dict()}", "timing")
    c.add("result_available_after_kickoff", "ERROR", (played.result_available_at > played.kickoff_utc).all(), "", "timing")
    c.add("kickoff_estimated_games", "INFO", True, f"{int(dg.kickoff_estimated.sum())} games use a default kick time (seasons: {sorted(dg[dg.kickoff_estimated].season.unique().tolist())})", "timing")
    for snap in ("final", "early"):
        gaps = pg.prior_result_gaps(snap)
        n = len(played) * 2
        if snap == "final":
            c.add("prior_results_available_before_final_cutoff", "ERROR", gaps.empty,
                  f"{len(gaps)} of {n} team-games have a previous game whose result is not available at the final cutoff", "timing")
        else:
            by_wd = gaps.merge(dg[["game_id", "kickoff_utc"]], on="game_id")
            c.add("prior_results_not_yet_available_at_early_cutoff", "INFO", True,
                  f"{len(gaps)} of {n} team-games ({len(gaps) / n:.1%}) cannot use their previous game's result at the early (Tuesday 09:00 ET) "
                  "cutoff: the cost of the conservative availability rule (mostly Sunday/Monday-night games)", "timing")
    gaps_f = pg.prior_result_gaps("final")
    if len(gaps_f):
        gaps_f.to_csv(c.out / "timing_violations_final_cutoff.csv", index=False)

    inj = c.tables["injury_report"].merge(dg[["game_id", "kickoff_utc", "cutoff_final_utc"]], on="game_id", how="left")
    rows = []
    for season, g in inj.groupby("season"):
        t = g[g.known_at.notna()]
        lead = (t.kickoff_utc - t.known_at).dt.total_seconds() / 3600
        rows.append({"season": season, "rows": len(g), "rows_timed": len(t), "share_timed": len(t) / len(g),
                     "basis": ",".join(sorted(g.known_at_basis.unique())), "after_kickoff": int((lead < 0).sum()),
                     "after_final_cutoff": int((t.known_at >= t.cutoff_final_utc).sum()), "median_lead_hours": lead.median() if len(lead) else np.nan,
                     "unmatched_to_game": int(g.game_id.isna().sum())})
    tim = pd.DataFrame(rows)
    tim.to_csv(c.out / "injury_timing.csv", index=False)
    lo, hi = c.dcfg.injury_verified_seasons
    ver = tim[(tim.season >= lo) & (tim.season <= hi)]
    share_after = ver.after_kickoff.sum() / max(1, ver.rows_timed.sum())
    c.add("injury_timestamps_after_kickoff_in_verified_seasons", "WARN", share_after < 0.001,
          f"{int(ver.after_kickoff.sum())} of {int(ver.rows_timed.sum())} timed rows ({share_after:.4%}) are stamped after kickoff; they are excluded by the cutoff rule", "timing")
    c.add("injury_seasons_without_trusted_timestamps", "INFO", True,
          f"seasons with no trusted timestamps (retained, excluded from strict point-in-time): "
          f"{tim[tim.share_timed == 0].season.tolist()}; partially timed: {tim[(tim.share_timed > 0) & (tim.share_timed < 1)].season.tolist()}", "timing")
    c.add("injury_known_at_only_from_source_or_ledger", "ERROR",
          set(c.tables['injury_report'].known_at_basis.unique()) <= {"source_timestamp", "first_seen_live", "none"}, "no inferred timestamps exist", "timing")
    stray = c.tables["injury_report"]
    outside = stray[(stray.known_at_basis == "source_timestamp") & ((stray.season < lo) | (stray.season > hi))]
    c.add("source_timestamps_only_in_verified_seasons", "ERROR", outside.empty, f"{len(outside)} rows", "timing")
    dc = c.tables["depth_chart"]
    ts = dc[dc.regime == "timestamped_2025plus"]
    c.add("depth_timestamped_rows_have_known_at", "ERROR", ts.known_at.notna().all(), f"{len(ts):,} rows", "timing")


# ============================================================ reconciliations
def _reference_team_stats(dcfg: DataCfg) -> pd.DataFrame:
    frames = []
    for season, p in raw_files(dcfg, "stats_team", STATS_TEAM_PATTERN).items():
        d = pd.read_csv(p)
        frames.append(d)
    ref = pd.concat(frames, ignore_index=True)
    ref["team_canonical"] = map_teams(ref["team"].astype("string"), ref["season"], what="stats_team.team")
    return ref


def recon_scores(c: Ctx) -> pd.DataFrame:
    dg = c.tables["dim_game"]
    pg = pd.concat([read_table(p, pbp.PBP_GAME_SCHEMA) for p in sorted((c.dcfg.parts_dir / "pbp_game").glob("*.csv.gz"))])
    j = dg[dg.is_played & dg.has_pbp].merge(pg[["game_id", "home_score_pbp", "away_score_pbp"]], on="game_id")
    rows = []
    for side in ("home", "away"):
        a, b = j[f"{side}_score"], j[f"{side}_score_pbp"]
        bad = (a != b) | (a.isna() != b.isna())
        for _, r in j[bad].iterrows():
            rows.append({"game_id": r.game_id, "season": r.season, "side": side, "schedule_file": r[f"{side}_score"], "play_by_play": r[f"{side}_score_pbp"],
                         "classification": "unexplained", "rule": ""})
    out = pd.DataFrame(rows, columns=["game_id", "season", "side", "schedule_file", "play_by_play", "classification", "rule"])
    out.to_csv(c.out / "recon_scores.csv", index=False)
    c.add("recon_scores_schedule_vs_pbp", "ERROR", out.empty, f"{len(out)} score mismatches over {len(j) * 2} comparisons (listed in recon_scores.csv)", "reconciliation")
    return out


def _alt_stats(dcfg: DataCfg, season: int, pairs: set) -> pd.DataFrame:
    """Recompute the compared statistics over ALL play-by-play rows (any play_type) for the given team-games.
    This is the explicit alternative definition used only to explain a mismatch, never to build a table."""
    cols = ["game_id", "play_type", "posteam", "pass_attempt", "complete_pass", "sack", "two_point_attempt", "rush_attempt", "passing_yards",
            "yards_gained", "interception", "pass_touchdown", "rush_touchdown", "desc", "penalty", "penalty_team", "penalty_yards",
            "lateral_rushing_yards"]
    bad = [x for x in cols if MARKET_PATTERN.search(x)]
    assert not bad, bad
    path = dcfg.raw_dir / "pbp" / f"play_by_play_{season}.csv.gz"
    p = pd.read_csv(path, usecols=cols, low_memory=False)
    p = p[p.game_id.isin({g for g, _ in pairs})].copy()
    p["posteam"] = map_teams(p.posteam.astype("string"), pd.Series(season, index=p.index))
    desc = p["desc"].astype("string")
    q = p[p.posteam.notna() & (p.two_point_attempt != 1)]
    gk = ["game_id", "posteam"]
    alt = pd.DataFrame({
        "attempts": q[(q.pass_attempt == 1) & (q.sack != 1)].groupby(gk).size(), "completions": q[q.complete_pass == 1].groupby(gk).size(),
        "pass_yards": q[q.complete_pass == 1].groupby(gk).passing_yards.sum(), "pass_td": q[q.pass_touchdown == 1].groupby(gk).size(),
        "int": q[q.interception == 1].groupby(gk).size(), "sacks": q[q.sack == 1].groupby(gk).size(),
        "carries": q[q.rush_attempt == 1].groupby(gk).size(), "rush_yards": q[q.rush_attempt == 1].groupby(gk).yards_gained.sum(),
        "rush_td": q[q.rush_touchdown == 1].groupby(gk).size(),
        "lateral_rush_yards": q.groupby(gk).lateral_rushing_yards.sum(min_count=1)}).rename_axis(["game_id", "team"])
    # Penalties named in a play description but not recorded in the structured fields (which hold at most one per play):
    # two counting variants, reported separately because they mean different things.
    pen = {}
    for g, team in pairs:
        codes = {team} | {a for a, (t, *_r) in TEAM_ALIASES.items() if t == team}
        named = "|".join(sorted(codes))
        rows_g = p[p.game_id == g]
        d = rows_g["desc"].astype("string")
        mine = (rows_g["penalty"] == 1) & rows_g["penalty_team"].astype("string").isin(codes)
        recorded_n, recorded_yd = int(mine.sum()), float(rows_g.loc[mine, "penalty_yards"].sum())
        upper_n = int(d.str.count(r"\bPENALTY on (?:%s)\b" % named).sum())
        any_n = int(d.str.count(r"(?i)\bPENALTY on (?:%s)\b" % named).sum())
        # the penalty type is optional in older descriptions ("PENALTY on NO-36-M.Hawthorne, 5 yards, ...")
        yd = d.str.extractall(r"(?i)\bPENALTY on (?:%s)\b[^,]*(?:,[^,]*)?,\s*(\d+) yards?" % named)[0].astype(float).sum()
        pen[(g, team)] = (max(upper_n - recorded_n, 0), max(any_n - recorded_n, 0), max(float(yd) - recorded_yd, 0.0))
    alt["pen_extra_upper"] = pd.Series({k: v[0] for k, v in pen.items()})
    alt["pen_extra_any"] = pd.Series({k: v[1] for k, v in pen.items()})
    alt["pen_extra_yards"] = pd.Series({k: v[2] for k, v in pen.items()})
    return alt


REF_MAP = {"attempts": "attempts", "completions": "completions", "pass_yards": "passing_yards", "pass_td": "passing_tds",
           "int": "passing_interceptions", "sacks": "sacks_suffered", "carries": "carries", "rush_yards": "rushing_yards",
           "rush_td": "rushing_tds", "penalty_count": "penalties", "penalty_yards": "penalty_yards"}


def _our_stats(tg: pd.DataFrame) -> pd.DataFrame:
    """Our table expressed in the reference's conventions: attempts include spikes and carries include kneels."""
    o = pd.DataFrame({"game_id": tg.game_id, "team": tg.team, "opponent": tg.opponent, "season": tg.season})
    o["attempts"] = tg.off_pass_attempts + tg.off_spikes
    o["completions"], o["pass_yards"], o["pass_td"] = tg.off_completions, tg.off_pass_yards, tg.off_pass_td
    o["int"], o["sacks"] = tg.off_interceptions, tg.off_sacks
    o["carries"] = tg.off_rush_attempts + tg.off_kneels
    o["rush_yards"] = tg.off_rush_yards + tg.off_kneel_yards
    o["rush_td"] = tg.off_rush_td
    o["penalty_count"], o["penalty_yards"] = tg.penalties, tg.penalty_yards
    return o


# Differences that no generic rule reproduces. Each was investigated by hand against the raw play-by-play rows; the findings are recorded here
# so the report can show them next to the mismatch. They stay classified "unexplained": a note is evidence, not a rule that was validated.
INVESTIGATED = {
    ("1999_09_PHI_CAR", "CAR", "attempts"): "reference = ours minus the one qb_spike row (pass_attempt=1); every other game agrees with counting spikes as attempts",
    ("1999_09_PHI_CAR", "CAR", "rush_yards"): "reference carries (36) equal ours (34 runs + 2 kneels) but reference yards (113) = 92 on the 34 runs + 21 on two rows with null play_type "
                                              "(rush_attempt=1, 19 and 2 yards) and no kneel yards (-2): the reference's carries and yards use different play sets for this game",
    ("2004_14_NO_DAL", "DAL", "attempts"): "play 4462 is a completed pass followed by a lateral and a second, intercepted forward pass by the lateral recipient; "
                                           "the reference counts both passes (ours 35 + 1 = 36), the play-by-play row carries one pass_attempt",
    ("2014_09_SD_MIA", "MIA", "penalty_yards"): "reference count (3) includes the MIA offensive-holding penalty of play 3040, which the description gives as '0 yards' "
                                                "(post-play penalty, offset by a disqualification); the reference books 10 yards for it, the play-by-play states none",
}


def recon_team_stats(c: Ctx) -> pd.DataFrame:
    ours = _our_stats(c.tables["team_game"])
    ref = _reference_team_stats(c.dcfg)
    keep = ref[["game_id", "team_canonical", "season"] + list(REF_MAP.values())].rename(
        columns={"team_canonical": "team", "season": "ref_season", **{v: f"ref_{k}" for k, v in REF_MAP.items()}})
    j = ours.merge(keep, on=["game_id", "team"], how="outer", indicator=True)
    pbp_games = set(ours.game_id)
    rows = []
    cols = ["game_id", "team", "season", "stat", "ours", "reference", "diff", "classification", "rule"]

    for _, r in j[j._merge == "left_only"].iterrows():
        rows.append(dict(zip(cols, [r.game_id, r.team, r.season, "(whole row)", np.nan, np.nan, np.nan, "explained",
                                    "reference_row_missing: the nflverse team-stats table has no row for this team-game"])))
    for _, r in j[j._merge == "right_only"].iterrows():
        why = pd.isna(r.team) or r.game_id in pbp_games
        rows.append(dict(zip(cols, [r.game_id, r.team, r.ref_season, "(whole row)", np.nan, np.nan, np.nan,
                                    "explained" if why else "unexplained",
                                    "reference_row_unmatched: the reference row carries no valid team code or a team that did not play in the game"
                                    if why else "reference row for a game that is not in our play-by-play"])))
    both = j[j._merge == "both"].reset_index(drop=True)
    n_comp = len(both) * len(REF_MAP)
    opp = ours.set_index(["game_id", "team"])
    pending: dict[int, list] = {}
    for stat in REF_MAP:
        a, b = both[stat].astype(float), both[f"ref_{stat}"].astype(float)
        for i in both.index[(a - b).abs() > 1e-6]:
            pending.setdefault(int(both.at[i, "season"]), []).append((i, stat, float(a[i]), float(b[i])))
    for season, items in sorted(pending.items()):
        pairs = {(both.at[i, "game_id"], t) for i, *_ in items for t in (both.at[i, "team"], both.at[i, "opponent"]) if pd.notna(t)}
        alt = _alt_stats(c.dcfg, season, pairs)
        for i, stat, o, ref_v in items:
            r = both.loc[i]
            key = (r.game_id, r.team)
            cls, rule = "unexplained", ""
            opp_v = opp.loc[(r.game_id, r.opponent)][stat] if (r.game_id, r.opponent) in opp.index else np.nan
            if pd.notna(opp_v) and abs(o + opp_v - ref_v) < 1e-6:
                cls, rule = "explained", ("reference_row_combines_teams: the reference value equals this team plus its opponent "
                                          "(the opponent's own row is absent from the reference table)")
            elif stat in alt.columns and key in alt.index and stat not in ("penalty_count", "penalty_yards") and abs(alt.at[key, stat] - ref_v) < 1e-6:
                cls, rule = "explained", ("alternative_definition: the reference counts every row carrying the pass/rush flag (play_type null, "
                                          "no_play, punt, field_goal, spike), which our scrimmage definition excludes; recomputing over all "
                                          "rows reproduces the reference exactly")
            elif (stat == "rush_yards" and key in alt.index and pd.notna(alt.at[key, "lateral_rush_yards"])
                  and alt.at[key, "lateral_rush_yards"] != 0 and abs(o + alt.at[key, "lateral_rush_yards"] - ref_v) < 1e-6):
                cls, rule = "explained", ("lateral_rushing_yards_included: the reference adds the yards gained by a lateral recipient "
                                          "(play-by-play lateral_rushing_yards), which our team rush yards do not include; ours plus those yards equals the reference exactly")
            elif stat in ("penalty_count", "penalty_yards"):
                okey = (r.game_id, r.opponent)
                if stat == "penalty_count":
                    own = [("penalty_named_only_in_description", alt.at[key, "pen_extra_upper"] if key in alt.index else np.nan,
                            "our count plus the 'PENALTY on <team>' mentions that the structured fields do not record (they hold one penalty per play) equals the reference exactly"),
                           ("declined_penalty_named_in_description", alt.at[key, "pen_extra_any"] if key in alt.index else np.nan,
                            "our count plus mentions written 'Penalty on <team>' (declined or offsetting penalties, unrecorded in the structured fields) equals the reference exactly")]
                    ex_self = alt.at[key, "pen_extra_upper"] if key in alt.index else np.nan
                    ex_opp = alt.at[okey, "pen_extra_upper"] if okey in alt.index else np.nan
                else:
                    own = [("penalty_yards_named_only_in_description", alt.at[key, "pen_extra_yards"] if key in alt.index else np.nan,
                            "our penalty yards plus the yards stated in descriptions for penalties the structured fields do not record equals the reference exactly")]
                    ex_self = alt.at[key, "pen_extra_yards"] if key in alt.index else np.nan
                    ex_opp = alt.at[okey, "pen_extra_yards"] if okey in alt.index else np.nan
                for name, extra, why in own:
                    if pd.notna(extra) and extra > 0 and abs(o + extra - ref_v) < 1e-6:
                        cls, rule = "explained", f"{name}: {why}"
                        break
                else:
                    if pd.notna(opp_v) and pd.notna(ex_self) and pd.notna(ex_opp) and abs(o + opp_v + ex_self + ex_opp - ref_v) < 1e-6:
                        cls, rule = "explained", ("reference_row_combines_teams_with_unrecorded_penalties: the reference row is this team plus its opponent, "
                                                  "each including the penalties that only the play descriptions record; the sum equals the reference exactly")
            rows.append(dict(zip(cols, [r.game_id, r.team, season, stat, o, ref_v, o - ref_v, cls, rule])))
    out = pd.DataFrame(rows, columns=cols)
    out["investigation"] = [INVESTIGATED.get((g, t, st), "") if cl == "unexplained" else "" for g, t, st, cl in zip(out.game_id, out.team, out.stat, out.classification)]
    out = out.sort_values(["classification", "season", "game_id", "team", "stat"]).reset_index(drop=True)
    out.to_csv(c.out / "recon_team_stats.csv", index=False)

    stat_rows = out[out.stat != "(whole row)"]
    un = out[out.classification == "unexplained"]
    ex = out[out.classification == "explained"]
    c.add("recon_team_stats_comparisons", "INFO", True,
          f"{n_comp:,} team-game statistics compared ({len(both):,} team-games x {len(REF_MAP)} stats); {n_comp - len(stat_rows):,} identical, "
          f"{len(stat_rows):,} differ", "reconciliation")
    c.add("recon_team_stats_explained", "INFO", True,
          f"{len(ex)} differences explained by a reproducible rule: {ex.rule.str.split(':').str[0].value_counts().to_dict()}", "reconciliation")
    share = len(un) / max(1, n_comp)
    limit = float(c.dcfg.section("validation")["max_unexplained_team_stat_share"])
    c.add("recon_team_stats_unexplained", "WARN", un.empty,
          f"{len(un)} unexplained of {n_comp:,} comparisons ({share:.4%}), {int((un.investigation != '').sum())} of them with a documented hand investigation; "
          f"each is listed in recon_team_stats.csv", "reconciliation")
    c.add("recon_team_stats_unexplained_share_within_limit", "ERROR", share <= limit, f"{share:.5%} vs limit {limit:.5%}", "reconciliation")
    return out


def recon_qb_vs_team(c: Ctx) -> pd.DataFrame:
    tg, qb = c.tables["team_game"], c.tables["qb_game"]
    s = qb.groupby(["game_id", "team"]).agg(attempts=("attempts", "sum"), completions=("completions", "sum"), pass_yards=("pass_yards", "sum"),
                                              pass_td=("pass_td", "sum"), interceptions=("interceptions", "sum"), sacks=("sacks", "sum"),
                                              epa_n=("epa_n", "sum"), epa_sum=("epa_sum", "sum")).reset_index()
    j = tg.merge(s, on=["game_id", "team"], how="left", suffixes=("", "_qb"))
    pairs = {"attempts": "off_pass_attempts", "completions": "off_completions", "pass_yards": "off_pass_yards", "pass_td": "off_pass_td",
             "interceptions": "off_interceptions", "sacks": "off_sacks", "epa_n": "off_dropback_n", "epa_sum": "off_dropback_epa_sum"}
    rows = []
    for stat, tcol in pairs.items():
        qcol = stat if stat in s.columns and stat + "_qb" not in j.columns else stat + "_qb"
        qv = j[qcol] if qcol in j.columns else j[stat]
        bad = (j[tcol].astype(float) - qv.astype(float)).abs() > 1e-6
        for _, r in j[bad].iterrows():
            un = int(r.off_dropbacks_unattributed)
            rows.append({"game_id": r.game_id, "team": r.team, "season": r.season, "stat": stat, "team_game": r[tcol], "qb_rows_sum": qv[r.name],
                         "unattributed_dropbacks": un, "classification": "explained" if un > 0 else "unexplained",
                         "rule": "dropbacks_without_qb_id: the team row includes dropbacks the source attributes to no QB" if un > 0 else ""})
    out = pd.DataFrame(rows, columns=["game_id", "team", "season", "stat", "team_game", "qb_rows_sum", "unattributed_dropbacks", "classification", "rule"])
    out.to_csv(c.out / "recon_qb_vs_team.csv", index=False)
    un = out[out.classification == "unexplained"]
    c.add("recon_qb_rows_sum_to_team", "ERROR", un.empty,
          f"{len(un)} unexplained and {len(out) - len(un)} explained mismatches over {len(j) * len(pairs):,} comparisons (recon_qb_vs_team.csv)", "reconciliation")
    return out


def recon_starters(c: Ctx) -> pd.DataFrame:
    dg, qb = c.tables["dim_game"], c.tables["qb_game"]
    st = qb[qb.started][["game_id", "team", "qb_id"]]
    rows = []
    for side in ("home", "away"):
        g = dg[dg.is_played & dg.has_pbp][["game_id", "season", f"{side}_team", f"{side}_qb_id"]].rename(columns={f"{side}_team": "team", f"{side}_qb_id": "listed_qb"})
        j = g.merge(st, on=["game_id", "team"], how="left")
        in_game = qb.set_index(["game_id", "team", "qb_id"]).index
        db = qb.set_index(["game_id", "team", "qb_id"])["dropbacks"]
        for _, r in j.iterrows():
            if pd.isna(r.listed_qb) or pd.isna(r.qb_id) or r.listed_qb == r.qb_id:
                if pd.isna(r.listed_qb) and pd.notna(r.qb_id):
                    rows.append({"game_id": r.game_id, "season": r.season, "team": r.team, "schedule_file_qb": r.listed_qb, "first_dropback_qb": r.qb_id,
                                 "classification": "explained", "rule": "schedule_file_has_no_starter: the schedule file lists no starter for this game"})
                continue
            played = (r.game_id, r.team, r.listed_qb) in in_game
            base = {"game_id": r.game_id, "season": r.season, "team": r.team, "schedule_file_qb": r.listed_qb, "first_dropback_qb": r.qb_id}
            if not played:
                rows.append({**base, "classification": "explained",
                             "rule": "listed_starter_took_no_dropback: the listed starter never dropped back (benched, injured, or only handed off), so the first dropback belongs to a different QB"})
                continue
            n_listed, n_first = int(db.at[(r.game_id, r.team, r.listed_qb)]), int(db.at[(r.game_id, r.team, r.qb_id)])
            rows.append({**base, "classification": "explained" if n_listed > n_first else "unexplained",
                         "rule": (f"first_dropback_was_a_shorter_appearance: the listed starter took {n_listed} dropbacks, the QB with the first dropback {n_first} "
                                  "(starter rested or hurt after a series, or a brief package) - the first-dropback definition of qb_game.started differs from the schedule file's")
                                 if n_listed > n_first else f"listed starter took {n_listed} dropbacks, the first-dropback QB {n_first}: no rule reproduces the difference"})
    out = pd.DataFrame(rows, columns=["game_id", "season", "team", "schedule_file_qb", "first_dropback_qb", "classification", "rule"])
    out.to_csv(c.out / "recon_starters.csv", index=False)
    n = len(dg[dg.is_played & dg.has_pbp]) * 2
    un = out[out.classification == "unexplained"]
    c.add("recon_starters", "WARN", len(un) / max(1, n) < 0.01,
          f"{len(out)} differences over {n} team-games: {len(out) - len(un)} explained, {len(un)} unexplained (recon_starters.csv)", "reconciliation")
    return out


# ============================================================ market audit
def check_market_audit(c: Ctx) -> None:
    mk = c.tables["market_game_lines"][["game_id", "spread_line"]].dropna()
    rows = []
    for season, p in raw_files(c.dcfg, "pbp", PBP_PATTERN).items():
        d = pd.read_csv(p, usecols=["game_id", "play_id", "home_wp"], low_memory=False).dropna(subset=["home_wp"])
        first = d.sort_values(["game_id", "play_id"]).drop_duplicates("game_id")
        rows.append(first[["game_id", "home_wp"]])
    kick = pd.concat(rows).merge(mk, on="game_id")
    r = float(np.corrcoef(kick.home_wp, kick.spread_line)[0, 1])
    lim = float(c.dcfg.section("validation")["max_wp_spread_correlation"])
    c.add("kickoff_win_probability_vs_spread_correlation", "ERROR", abs(r) < lim,
          f"corr(kickoff home_wp, spread_line) = {r:+.3f} over {len(kick)} games (limit {lim}); the vegas_* columns, which correlate ~0.99, are never read", "market")


# ============================================================ coverage matrix
def coverage_matrix(c: Ctx) -> pd.DataFrame:
    T = c.tables
    dg = T["dim_game"]
    base = dg.groupby("season").agg(games=("game_id", "size"), played=("is_played", "sum"), with_pbp=("has_pbp", "sum"), with_snaps=("has_snaps", "sum"),
                                    kickoff_estimated=("kickoff_estimated", "sum"))
    base["team_game_rows"] = T["team_game"].groupby("season").size()
    base["qb_game_rows"] = T["qb_game"].groupby("season").size()
    base["snap_rows"] = T["player_game_snaps"].groupby("season").size()
    inj = T["injury_report"]
    base["injury_rows"] = inj.groupby("season").size()
    base["injury_rows_timed"] = inj[inj.known_at.notna()].groupby("season").size()
    cov = T["injury_coverage"].groupby(["season", "status"]).size().unstack(fill_value=0)
    for s in ("timed", "untimed", "no_report_rows"):
        base[f"injury_tg_{s}"] = cov[s] if s in cov else np.nan
    d = T["depth_chart"]
    base["depth_rows_weekly"] = d[d.regime == "weekly_2001_2024"].groupby("season").size()
    base["depth_rows_timestamped"] = d[d.regime == "timestamped_2025plus"].groupby("season").size()
    base["qb_games_with_cpoe"] = T["qb_game"][T["qb_game"].cpoe_n.notna()].groupby("season").size()
    out = base.reset_index()
    out.to_csv(c.out / "coverage_matrix.csv", index=False)
    return out


# ============================================================ depth charts (2025+) validation
def validate_depth_2025(c: Ctx) -> dict:
    dg, dc = c.tables["dim_game"], c.tables["depth_chart"]
    ts = dc[dc.regime == "timestamped_2025plus"]
    first = c.dcfg.depth_timestamped_from
    result = {"passed": False}
    if ts.empty:
        c.add("depth_2025plus_validation", "WARN", False, "no timestamped depth charts present", "depth")
        return result
    # (a) timestamps must not be in the future relative to when we fetched the file
    fetched = []
    from . import download
    for season in sorted(ts.season.unique()):
        meta = download.read_sidecar(c.dcfg.raw_dir / "depth_charts" / f"depth_charts_{season}.csv") or {}
        fetched.append(pd.to_datetime(meta.get("fetched_at"), utc=True))
    ok_time = bool(ts.known_at.max() <= max(f for f in fetched if pd.notna(f)))
    # (b) coverage: a snapshot within 14 days before the final cutoff, for every played game and team
    games_ = dg[dg.is_played & (dg.season >= first)]
    long = pd.concat([games_[["game_id", "season", "home_team", "cutoff_final_utc"]].rename(columns={"home_team": "team"}),
                      games_[["game_id", "season", "away_team", "cutoff_final_utc"]].rename(columns={"away_team": "team"})]).reset_index(drop=True)
    snaps_ = ts[["team", "known_at"]].drop_duplicates().sort_values("known_at")
    from .asof import asof_join
    m = asof_join(long, snaps_.rename(columns={"known_at": "snap"}), by="team", left_time="cutoff_final_utc", right_time="snap")
    age = (m["cutoff_final_utc"] - m["asof_snap"]).dt.total_seconds() / 86400
    cover = float((age <= 14).mean()) if len(m) else 0.0
    # (c) agreement of the latest pre-cutoff depth-chart QB1 with the QB who actually started
    qb1 = ts[(ts.slot == "QB") & (ts.depth_rank == 1)][["team", "known_at", "gsis_id"]].dropna()
    m2 = m.merge(qb1, left_on=["team", "asof_snap"], right_on=["team", "known_at"], how="left")
    start = pd.concat([games_[["game_id", "home_team", "home_qb_id"]].rename(columns={"home_team": "team", "home_qb_id": "starter"}),
                       games_[["game_id", "away_team", "away_qb_id"]].rename(columns={"away_team": "team", "away_qb_id": "starter"})])
    m2 = m2.merge(start, on=["game_id", "team"]).dropna(subset=["starter"])
    agree = float((m2.gsis_id == m2.starter).mean()) if len(m2) else 0.0
    lim = float(c.dcfg.section("depth_charts")["min_qb1_agreement"])
    result = {"passed": bool(ok_time and cover >= 0.99 and agree >= lim), "timestamps_not_after_fetch": ok_time, "snapshot_within_14d_share": round(cover, 4),
              "qb1_agreement": round(agree, 4), "qb1_threshold": lim, "games_checked": int(len(m2)), "checked_at": utc_now_iso()}
    c.add("depth_2025plus_validation", "INFO", True, f"{result}", "depth")
    c.add("depth_2025plus_usable_for_pregame", "INFO", result["passed"],
          "timestamped depth charts " + ("PASSED validation and may be used by pregame accessors" if result["passed"] else "did NOT pass validation: pregame accessors return nothing"), "depth")
    return result


# ============================================================ driver
def run(cfg: Config, dcfg: DataCfg, log=print) -> int:
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = dcfg.reports_dir / stamp
    out.mkdir(parents=True, exist_ok=True)
    tables = _load(dcfg)
    c = Ctx(cfg, dcfg, tables)
    c.out = out
    log("validating ...")
    check_structure(c)
    check_missing_vs_zero(c)
    check_timing(c)
    recon_scores(c)
    recon_team_stats(c)
    recon_qb_vs_team(c)
    recon_starters(c)
    check_market_audit(c)
    cov = coverage_matrix(c)
    depth_res = validate_depth_2025(c)

    df = pd.DataFrame([vars(x) for x in c.checks])
    df.to_csv(out / "checks.csv", index=False)
    errors = df[(df.level == "ERROR") & ~df.ok]
    warns = df[(df.level == "WARN") & ~df.ok]
    state = load_state(dcfg)
    summary = {"validated_at": utc_now_iso(), "report_dir": str(out), "errors": errors.name.tolist(), "warnings": warns.name.tolist(),
               "n_checks": int(len(df)), "table_sha256": {n: t["sha256"] for n, t in sorted(state["tables"].items())},
               "depth_charts_2025plus": depth_res, "data_config_hash": dcfg.hash()}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    status = {"validated_at": summary["validated_at"], "ok": not len(errors), "table_sha256": summary["table_sha256"], "report": stamp,
              "depth_charts_2025plus": depth_res}
    dcfg.validation_status.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n")
    (out / "report.md").write_text(_markdown(df, cov, summary, out))
    for _, r in df[df.level != "INFO"].iterrows():
        log(f"  [{'ok  ' if r.ok else r.level:5s}] {r['name']}: {r.detail}")
    log(f"\n{len(errors)} ERROR, {len(warns)} WARN, report: {out}")
    return 1 if len(errors) else 0


def _markdown(df: pd.DataFrame, cov: pd.DataFrame, summary: dict, out: Path) -> str:
    lines = [f"# Data validation report ({summary['validated_at']})", "",
             f"**Errors:** {len(summary['errors'])}  **Warnings:** {len(summary['warnings'])}  **Checks:** {summary['n_checks']}", ""]
    for lvl in ("ERROR", "WARN", "INFO"):
        sub = df[df.level == lvl]
        lines += [f"## {lvl} checks", "", "| check | result | detail |", "|---|---|---|"]
        for _, r in sub.iterrows():
            lines.append(f"| {r['name']} | {'pass' if r.ok else '**FAIL**'} | {str(r.detail).replace('|', '/')} |")
        lines.append("")
    lines += ["## Reconciliation files (every individual mismatch)", ""]
    for f in sorted(out.glob("recon_*.csv")):
        n = max(0, sum(1 for _ in open(f)) - 1)
        lines.append(f"- `{f.name}`: {n} rows")
    head = "| " + " | ".join(cov.columns) + " |"
    lines += ["", "## Coverage by season", "", head, "|" + "---|" * len(cov.columns)]
    lines += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |" for row in cov.itertuples(index=False)]
    return "\n".join(lines) + "\n"


# ============================================================ snapshot
def snapshot(cfg: Config, dcfg: DataCfg, note: str = "", log=print) -> int:
    if not dcfg.validation_status.exists():
        log("no validation on record; run: python -m nflpred data validate")
        return 2
    status = json.loads(dcfg.validation_status.read_text())
    state = load_state(dcfg)
    current = {n: t["sha256"] for n, t in state["tables"].items()}
    if status.get("table_sha256") != current:
        log("tables changed since the last validation; run: python -m nflpred data validate")
        return 2
    if not status.get("ok"):
        log("the last validation has ERRORs; snapshot refused")
        return 1
    files = {}
    for s in registry.ALL_SCHEMAS:
        files[f"{s.group}/{s.name}.csv.gz"] = table_path(dcfg.market_dir if s.group == "market" else dcfg.core_dir, s)
    store = SnapshotStore(cfg.paths.store, cfg.paths.manifests)
    snap = store.create(files, note=note or "Phase 1 processed tables",
                        source={"kind": "phase1_processed", "validation_report": status["report"], "validated_at": status["validated_at"],
                                "depth_charts_2025plus": status["depth_charts_2025plus"], "data_config_hash": dcfg.hash(),
                                "raw_sha256": {k: v for k, v in sorted(_raw_manifest(dcfg).items())}})
    log(f"{snap.id}  ({len(snap.files)} files)")
    return 0


def _raw_manifest(dcfg: DataCfg) -> dict:
    out = {}
    for sidecar in sorted(dcfg.raw_dir.rglob("*.meta.json")):
        if "_superseded" in sidecar.parts:
            continue
        meta = json.loads(sidecar.read_text())
        out[str(sidecar.relative_to(dcfg.raw_dir)).removesuffix(".meta.json")] = meta["sha256"]
    return out
