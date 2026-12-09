"""Play-by-play -> per-game aggregates (sufficient statistics only).

Everything here is a count or a sum, never a rate. A rate hides its denominator; a sum with its count does not.
Every column of these tables describes what happened *in that game*, so all are `post_game`: usable as history for
a later game only once that game's `result_available_at` (dim_game) has passed.

Missing vs zero vs unavailable
  * a count of 0 is an observed zero: the game has play-by-play and the team ran none of those plays;
  * a column the source does not provide in an era (air yards, CPOE before 2006) is null in that era, with its count
    column null too, and is declared `available_from_season`;
  * nothing is filled: sums skip null values, and the paired `_n` counts only rows that contributed.

Play definitions (documented here because ratings in Phase 2 depend on them):
  scrimmage play   play_type in {pass, run}, a known offense, not a two-point attempt; kneels, spikes, no_play excluded
  dropback         qb_dropback == 1 (pass attempts, sacks and scrambles)
  rush             rush == 1 and not a dropback (designed runs)
  early down       down in {1, 2}
  competitive      0.05 <= wp <= 0.95 (win probability of the offense; model-based, not market-based)
"""
from __future__ import annotations

import pandas as pd

from ..ids import map_teams
from ..schema import Col, TableSchema, observed_zero
from ..settings import DataCfg

TRANSFORM_VERSION = "pbp-2"
GATE_SEASON = 2006  # air_yards / cpoe exist from here (see docs/DATA_SOURCES.md)

# Columns read from play-by-play. Deliberately explicit: nothing market-derived (spread_line, total_line, vegas_*)
# is ever read, so it cannot reach a core table.
PBP_COLUMNS = [
    "game_id", "play_id", "season", "week", "season_type", "home_team", "away_team", "posteam", "defteam",
    "play_type", "epa", "success", "wp", "qb_dropback", "qb_scramble", "pass", "rush", "sack", "complete_pass",
    "interception", "fumble_lost", "yards_gained", "air_yards", "cpoe", "down", "passing_yards", "rushing_yards",
    "pass_touchdown", "rush_touchdown", "pass_attempt", "rush_attempt", "penalty", "penalty_yards", "penalty_team",
    "passer_player_id", "rusher_player_id", "home_score", "away_score", "time_of_day", "two_point_attempt",
]
STR_COLS = ["game_id", "season_type", "home_team", "away_team", "posteam", "defteam", "play_type", "penalty_team",
            "passer_player_id", "rusher_player_id", "time_of_day"]

STEMS = ("dropback", "dropback_early", "dropback_comp", "rush", "rush_early", "rush_comp")


def _off_cols() -> list[Col]:
    cols: list[Col] = []
    for s in STEMS:
        cols += [Col(f"{s}_n", "Int64", f"plays: {s.replace('_', ' ')} with a known EPA", "post_game", False),
                 Col(f"{s}_epa_sum", "Float64", f"sum of EPA over those plays", "post_game", False),
                 Col(f"{s}_success_sum", "Float64", f"sum of nflfastR `success` over those plays", "post_game", False)]
    spec = [
        ("pass_attempts", "pass attempts (excludes sacks and spikes)"), ("completions", "completed passes"),
        ("pass_yards", "passing yards on attempts (excludes sack yards)"), ("pass_td", "passing touchdowns"),
        ("interceptions", "interceptions thrown"), ("sacks", "times sacked"), ("sack_yards_lost", "yards lost to sacks (positive)"),
        ("scrambles", "QB scrambles (counted as dropbacks and as rush attempts)"),
        ("rush_attempts", "rush attempts incl. scrambles, excl. kneels"), ("rush_yards", "rushing yards incl. scrambles"),
        ("rush_td", "rushing touchdowns"), ("kneels", "QB kneel-downs (not rush attempts)"), ("spikes", "QB spikes (not pass attempts)"),
        ("two_point_pass", "two-point conversion passes (outside the scrimmage definition)"),
        ("two_point_rush", "two-point conversion runs (outside the scrimmage definition)"), ("fumbles_lost", "fumbles lost on scrimmage plays"),
        ("explosive_pass", "completions of 20+ yards"), ("explosive_rush", "rush attempts of 10+ yards"),
        ("dropbacks_unattributed", "dropbacks with no QB id in the source"),
        ("n_epa_missing", "scrimmage plays whose EPA is null in the source (excluded from the EPA counts)"),
        ("n_unclassified", "scrimmage plays with a known EPA that are neither a dropback nor a designed rush"),
    ]
    for n, d in spec:
        cols.append(Col(n, "Int64", d, "post_game", False))
    cols += [
        Col("air_yards_sum", "Float64", "sum of air yards over attempts with a known value", "post_game",
            null_semantics="unavailable_era", available_from_season=GATE_SEASON),
        Col("air_yards_n", "Int64", "attempts with a known air-yards value", "post_game",
            null_semantics="unavailable_era", available_from_season=GATE_SEASON),
        Col("cpoe_sum", "Float64", "sum of CPOE over attempts with a known value", "post_game",
            null_semantics="unavailable_era", available_from_season=GATE_SEASON),
        Col("cpoe_n", "Int64", "attempts with a known CPOE value", "post_game",
            null_semantics="unavailable_era", available_from_season=GATE_SEASON),
    ]
    return cols


OFF_NAMES = [c.name for c in _off_cols()]


def _prefixed(prefix: str, doc: str) -> list[Col]:
    return [Col(f"{prefix}_{c.name}", c.dtype, f"{doc}: {c.doc}", c.timing, c.nullable, c.null_semantics,
                c.available_from_season) for c in _off_cols()]


# Part schemas (per-season cache) use the *offense* view only; the final team_game adds the mirrored def_ view.
TEAM_GAME_PART = TableSchema("team_game_part", tuple([
    Col("game_id", "string", nullable=False, timing="meta"), Col("team", "string", nullable=False, timing="meta"),
    Col("penalties", "Int64", "penalties committed by the team (accepted or not, all plays)", "post_game", False),
    Col("penalty_yards", "Float64", "yards of those penalties", "post_game", False),
] + _prefixed("off", "offense") + [
    Col("off_kneel_yards", "Float64", "yards on QB kneel-downs (negative)", "post_game", False)]), key=("game_id", "team"),
    description="per-season offense aggregates; internal cache")

QB_GAME_PART = TableSchema("qb_game_part", (
    Col("game_id", "string", nullable=False, timing="meta"),
    Col("team", "string", nullable=False, timing="meta"),
    Col("qb_id", "string", "GSIS id of the passer (scramblers: the rusher)", "meta", False),
    Col("first_play_id", "Int64", "play_id of this QB's first dropback in the game", "post_game", False),
    Col("started", "boolean", "took the team's first dropback of the game (known only after kickoff)", "post_game", False),
    Col("is_primary", "boolean", "most dropbacks for the team in the game", "post_game", False),
    Col("dropbacks", "Int64", "dropbacks incl. sacks and scrambles (known-EPA plays and others)", "post_game", False),
    Col("attempts", "Int64", "pass attempts", "post_game", False),
    Col("completions", "Int64", "completions", "post_game", False),
    Col("pass_yards", "Float64", "passing yards", "post_game", False),
    Col("pass_td", "Int64", "passing touchdowns", "post_game", False),
    Col("interceptions", "Int64", "interceptions thrown", "post_game", False),
    Col("sacks", "Int64", "times sacked", "post_game", False),
    Col("sack_yards_lost", "Float64", "yards lost to sacks (positive)", "post_game", False),
    Col("scrambles", "Int64", "scrambles", "post_game", False),
    Col("scramble_yards", "Float64", "yards on scrambles", "post_game", False),
    Col("epa_n", "Int64", "dropbacks with a known EPA", "post_game", False),
    Col("epa_sum", "Float64", "sum of dropback EPA", "post_game", False),
    Col("success_sum", "Float64", "sum of dropback success", "post_game", False),
    Col("air_yards_sum", "Float64", "sum of air yards", "post_game", null_semantics="unavailable_era", available_from_season=GATE_SEASON),
    Col("air_yards_n", "Int64", "attempts with air yards", "post_game", null_semantics="unavailable_era", available_from_season=GATE_SEASON),
    Col("cpoe_sum", "Float64", "sum of CPOE", "post_game", null_semantics="unavailable_era", available_from_season=GATE_SEASON),
    Col("cpoe_n", "Int64", "attempts with CPOE", "post_game", null_semantics="unavailable_era", available_from_season=GATE_SEASON),
), key=("game_id", "team", "qb_id"),
    description="per quarterback per game; every column describes that game (post_game)")

PBP_GAME_SCHEMA = TableSchema("pbp_game", (
    Col("game_id", "string", nullable=False, timing="meta"),
    Col("season", "Int64", nullable=False, timing="meta"),
    Col("n_plays", "Int64", "rows in the play-by-play file for the game", "post_game", False),
    Col("first_time_utc", "datetime", "earliest play timestamp", "post_game"),
    Col("last_time_utc", "datetime", "latest play timestamp (basis for game_end_utc)", "post_game"),
    Col("n_time_null", "Int64", "plays without a usable timestamp (missing, not ISO/UTC, or an outlier)", "post_game", False),
    Col("home_score_pbp", "Int64", "final home score as carried by play-by-play", "post_game"),
    Col("away_score_pbp", "Int64", "final away score as carried by play-by-play", "post_game"),
    Col("n_scrimmage", "Int64", "pass/run plays with a known offense", "post_game", False),
    Col("n_null_posteam_scrimmage", "Int64", "pass/run plays with no offense team", "post_game", False),
    Col("n_null_pass_yards", "Int64", "completions with null passing_yards (incompletions and interceptions are null by design)", "post_game", False),
    Col("n_null_rush_yards", "Int64", "rush attempts with null rushing_yards", "post_game", False),
    Col("n_null_wp", "Int64", "scrimmage plays with null wp", "post_game", False),
    Col("n_null_penalty_team", "Int64", "penalty plays with no penalty team", "post_game", False),
    Col("n_time_outlier", "Int64", "plays whose timestamp is >4h from the game's median and was ignored", "post_game", False),
), key=("game_id",), description="per game facts derived from play-by-play; internal cache")


def read_pbp(path, cfg: DataCfg | None = None) -> pd.DataFrame:
    """Read the needed columns of one season file. A missing expected column fails loudly."""
    header = pd.read_csv(path, nrows=0).columns
    missing = [c for c in PBP_COLUMNS if c not in header]
    if missing:
        raise ValueError(f"{path}: play-by-play file lacks expected columns {missing}")
    return pd.read_csv(path, usecols=PBP_COLUMNS, dtype={c: "string" for c in STR_COLS}, low_memory=False)


def _canon(df: pd.DataFrame, col: str) -> pd.Series:
    return map_teams(df[col], df["season"], what=f"pbp.{col}")


def aggregate_season(df: pd.DataFrame, dcfg: DataCfg) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """One season's play-by-play -> (team_game_part, qb_game, pbp_game), raw frames (schema applied by the caller)."""
    d = dcfg.section("play_definitions")
    comp_lo, comp_hi = d["competitive_wp"]
    early = list(d["early_downs"])
    exp_pass, exp_rush = d["explosive_pass_yards"], d["explosive_rush_yards"]

    df = df.copy()
    df["posteam"] = _canon(df, "posteam")
    df["defteam"] = _canon(df, "defteam")
    df["penalty_team"] = _canon(df, "penalty_team")
    season_of = df.groupby("game_id")["season"].first()

    # ------------------------------------------------------------------ per game facts
    # Only absolute ISO timestamps are usable. 1999-2000 have none and 2001-2002 carry a bare clock time ("13:17:35")
    # with no date or time zone: those are treated as missing, never guessed into an absolute time.
    iso = df["time_of_day"].str.match(r"^\d{4}-\d{2}-\d{2}T", na=False)
    t = pd.to_datetime(df["time_of_day"].where(iso), utc=True, format="ISO8601")
    # Robust window: a few plays carry a timestamp from the next day. Plays more than half the maximum plausible game
    # length (default 4h) from the game's median timestamp are ignored for first/last time and counted as outliers.
    med = t.groupby(df["game_id"]).transform("median")
    in_window = (t - med).abs() <= pd.Timedelta(hours=dcfg.max_game_hours / 2)
    outlier = t.notna() & ~in_window
    df["_t"] = t.where(in_window)
    two_pt = df["two_point_attempt"] == 1
    scrim_any = df["play_type"].isin(["pass", "run"]) & df["posteam"].notna() & ~two_pt
    game = df.groupby("game_id").agg(season=("season", "first"), n_plays=("play_id", "size"),
                                     first_time_utc=("_t", "min"), last_time_utc=("_t", "max"),
                                     n_time_null=("_t", lambda s: int(s.isna().sum())),
                                     home_score_pbp=("home_score", "max"), away_score_pbp=("away_score", "max"))
    is_pass_att = df["pass_attempt"] == 1
    is_rush_att = df["rush_attempt"] == 1
    scrim_games = df["game_id"][scrim_any].value_counts()
    seen_g = game.index.isin(scrim_games.index)
    game["n_scrimmage"] = observed_zero(scrim_games.reindex(game.index), seen_g, 0)
    nulls = {
        "n_null_posteam_scrimmage": df["play_type"].isin(["pass", "run"]) & df["posteam"].isna() & ~two_pt,
        "n_null_pass_yards": (df["complete_pass"] == 1) & df["passing_yards"].isna(),
        "n_null_rush_yards": is_rush_att & df["rushing_yards"].isna(),
        "n_null_wp": scrim_any & df["wp"].isna(),
        "n_null_penalty_team": (df["penalty"] == 1) & df["penalty_team"].isna(),
    }
    nulls["n_time_outlier"] = outlier
    for name, m in nulls.items():
        game[name] = m.groupby(df["game_id"]).sum()
    game = game.reset_index()

    # ------------------------------------------------------------------ scrimmage plays
    s = df[scrim_any].copy()
    # A scramble is a dropback. Early seasons flag scrambles with qb_dropback == 0 (pass == 1), so both flags count.
    dropback = (s["qb_dropback"] == 1) | (s["qb_scramble"] == 1)
    rush = (s["rush"] == 1) & ~dropback
    has_epa = s["epa"].notna()
    down = s["down"]
    comp = s["wp"].between(comp_lo, comp_hi)
    masks = {
        "dropback": dropback & has_epa, "dropback_early": dropback & has_epa & down.isin(early),
        "dropback_comp": dropback & has_epa & comp,
        "rush": rush & has_epa, "rush_early": rush & has_epa & down.isin(early), "rush_comp": rush & has_epa & comp,
    }
    cols: dict[str, pd.Series] = {}
    for stem, m in masks.items():
        cols[f"{stem}_n"] = m.astype("int64")
        cols[f"{stem}_epa_sum"] = s["epa"].where(m)
        cols[f"{stem}_success_sum"] = s["success"].where(m)
    sack = s["sack"] == 1
    att = (s["pass_attempt"] == 1) & ~sack  # nflfastR sets pass_attempt = 1 on sacks; a sack is not an attempt
    cmp_ = s["complete_pass"] == 1
    scr = (s["qb_scramble"] == 1) & dropback
    carry = s["rush_attempt"] == 1
    cols.update({
        "pass_attempts": att.astype("int64"), "completions": cmp_.astype("int64"),
        "pass_yards": s["passing_yards"].where(att), "pass_td": (s["pass_touchdown"] == 1).astype("int64"),
        "interceptions": (s["interception"] == 1).astype("int64"), "sacks": sack.astype("int64"),
        "sack_yards_lost": (-s["yards_gained"]).where(sack), "scrambles": scr.astype("int64"),
        "rush_attempts": carry.astype("int64"), "rush_yards": s["rushing_yards"].where(carry),
        "rush_td": (s["rush_touchdown"] == 1).astype("int64"), "fumbles_lost": (s["fumble_lost"] == 1).astype("int64"),
        "explosive_pass": (cmp_ & (s["passing_yards"] >= exp_pass)).astype("int64"),
        "explosive_rush": (carry & (s["rushing_yards"] >= exp_rush)).astype("int64"),
        "dropbacks_unattributed": (dropback & s["passer_player_id"].isna() & s["rusher_player_id"].isna()).astype("int64"),
        "n_epa_missing": (~has_epa).astype("int64"),
        "n_unclassified": (has_epa & ~dropback & ~rush).astype("int64"),
    })
    gated = s["season"] >= GATE_SEASON
    ay = s["air_yards"].where(att & gated)
    cp = s["cpoe"].where(att & gated)
    cols.update({"air_yards_sum": ay, "air_yards_n": ay.notna().astype("int64"),
                 "cpoe_sum": cp, "cpoe_n": cp.notna().astype("int64")})
    frame = pd.DataFrame(cols, index=s.index)
    keys = [s["game_id"], s["posteam"].rename("team")]
    count_cols = [c for c in frame.columns if c.endswith("_n") or c in (
        "pass_attempts", "completions", "pass_td", "interceptions", "sacks", "scrambles", "rush_attempts", "rush_td",
        "fumbles_lost", "explosive_pass", "explosive_rush", "dropbacks_unattributed", "n_epa_missing", "n_unclassified")]
    sum_cols = [c for c in frame.columns if c not in count_cols]
    off = pd.concat([frame[count_cols].groupby(keys).sum(), frame[sum_cols].groupby(keys).sum()], axis=1)
    # Era gate: before GATE_SEASON these columns do not exist in the source; null (unavailable), not zero.
    gate_cols = ["air_yards_sum", "air_yards_n", "cpoe_sum", "cpoe_n"]
    off_season = off.index.get_level_values("game_id").map(season_of)
    off[gate_cols] = off[gate_cols].astype("Float64").mask(pd.Series(off_season < GATE_SEASON, index=off.index), pd.NA)
    off = off.reset_index()

    # Penalties are attributed to the team that committed them, on any play type.
    pen = df[(df["penalty"] == 1) & df["penalty_team"].notna()]
    pen_g = pen.groupby(["game_id", "penalty_team"]).agg(penalties=("penalty", "size"), penalty_yards=("penalty_yards", "sum"))
    pen_g.index.names = ["game_id", "team"]
    off = off.merge(pen_g.reset_index(), on=["game_id", "team"], how="left")
    # A team in a game that has play-by-play with no penalty rows committed no penalties (an observed zero;
    # penalty rows with no team are counted in pbp_game.n_null_penalty_team so that gap stays visible).
    seen = off["penalties"].notna()
    off["penalties"] = observed_zero(off["penalties"].astype("Int64"), seen, 0)
    off["penalty_yards"] = observed_zero(off["penalty_yards"].astype("Float64"), seen, 0.0)
    off = off.rename(columns={c: f"off_{c}" for c in OFF_NAMES})
    # kneels and spikes sit outside the scrimmage definition; counted per offense, observed zero when absent.
    ks = df[df["play_type"].isin(["qb_kneel", "qb_spike"]) & df["posteam"].notna()]
    kn = ks[ks["play_type"] == "qb_kneel"].groupby(["game_id", "posteam"]).agg(
        off_kneels=("play_id", "size"), off_kneel_yards=("yards_gained", "sum"))
    sp = ks[ks["play_type"] == "qb_spike"].groupby(["game_id", "posteam"]).agg(off_spikes=("play_id", "size"))
    tp = df[two_pt & df["play_type"].isin(["pass", "run"]) & df["posteam"].notna()]
    tp_pass = tp[tp["play_type"] == "pass"].groupby(["game_id", "posteam"]).agg(off_two_point_pass=("play_id", "size"))
    tp_rush = tp[tp["play_type"] == "run"].groupby(["game_id", "posteam"]).agg(off_two_point_rush=("play_id", "size"))
    for extra in (kn, sp, tp_pass, tp_rush):
        extra.index.names = ["game_id", "team"]
        off = off.merge(extra.reset_index(), on=["game_id", "team"], how="left")
    for col, zero, dtype in (("off_kneels", 0, "Int64"), ("off_spikes", 0, "Int64"), ("off_kneel_yards", 0.0, "Float64"),
                             ("off_two_point_pass", 0, "Int64"), ("off_two_point_rush", 0, "Int64")):
        off[col] = observed_zero(off[col].astype(dtype), off[col].notna(), zero)

    # ------------------------------------------------------------------ QB table
    q = s[dropback].copy()
    q["qb_id"] = q["passer_player_id"].where(~(q["qb_scramble"] == 1), q["rusher_player_id"])
    q["qb_id"] = q["qb_id"].fillna(q["passer_player_id"]).fillna(q["rusher_player_id"])
    q = q[q["qb_id"].notna()]
    qa = (q["pass_attempt"] == 1) & (q["sack"] != 1)
    qs = (q["qb_scramble"] == 1)
    qe = q["epa"].notna()
    qgate = q["season"] >= GATE_SEASON
    qq = pd.DataFrame({
        "game_id": q["game_id"], "team": q["posteam"], "qb_id": q["qb_id"], "play_id": q["play_id"],
        "dropbacks": 1, "attempts": qa.astype("int64"), "completions": (q["complete_pass"] == 1).astype("int64"),
        "pass_yards": q["passing_yards"].where(qa), "pass_td": (q["pass_touchdown"] == 1).astype("int64"),
        "interceptions": (q["interception"] == 1).astype("int64"), "sacks": (q["sack"] == 1).astype("int64"),
        "sack_yards_lost": (-q["yards_gained"]).where(q["sack"] == 1), "scrambles": qs.astype("int64"),
        "scramble_yards": q["rushing_yards"].where(qs), "epa_n": qe.astype("int64"), "epa_sum": q["epa"],
        "success_sum": q["success"].where(qe),
        "air_yards_sum": q["air_yards"].where(qa & qgate), "cpoe_sum": q["cpoe"].where(qa & qgate),
    })
    qq["air_yards_n"] = qq["air_yards_sum"].notna().astype("int64")
    qq["cpoe_n"] = qq["cpoe_sum"].notna().astype("int64")
    g = qq.groupby(["game_id", "team", "qb_id"])
    qb = g.agg(first_play_id=("play_id", "min"), dropbacks=("dropbacks", "sum"), attempts=("attempts", "sum"),
               completions=("completions", "sum"), pass_yards=("pass_yards", "sum"), pass_td=("pass_td", "sum"),
               interceptions=("interceptions", "sum"), sacks=("sacks", "sum"), sack_yards_lost=("sack_yards_lost", "sum"),
               scrambles=("scrambles", "sum"), scramble_yards=("scramble_yards", "sum"), epa_n=("epa_n", "sum"),
               epa_sum=("epa_sum", "sum"), success_sum=("success_sum", "sum"), air_yards_sum=("air_yards_sum", "sum"),
               air_yards_n=("air_yards_n", "sum"), cpoe_sum=("cpoe_sum", "sum"), cpoe_n=("cpoe_n", "sum")).reset_index()
    first = qb.groupby(["game_id", "team"])["first_play_id"].transform("min")
    qb["started"] = qb["first_play_id"] == first
    most = qb.sort_values(["game_id", "team", "dropbacks", "first_play_id"], ascending=[True, True, False, True])
    primary = most.drop_duplicates(["game_id", "team"])[["game_id", "team", "qb_id"]].assign(is_primary=True)
    qb = qb.merge(primary, on=["game_id", "team", "qb_id"], how="left")
    qb["is_primary"] = qb["is_primary"].notna()
    qb_season = qb["game_id"].map(season_of)
    for c in gate_cols:
        qb[c] = qb[c].astype("Float64").mask(qb_season < GATE_SEASON, pd.NA)
    return off, qb, game
