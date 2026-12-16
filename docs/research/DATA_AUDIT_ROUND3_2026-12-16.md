<!-- Agent A3 (round 3) data audit, integrated by the lead after reading it. Read-only on real data; no outcome metric was computed (agreement figures compare one data field with another). Script references (q*.py) are the agent's scratch scripts, not kept in the repository. -->

# Agent 3: data audit of the existing tables (read-only, no outcome metrics)

Repo 475aa34, data as refreshed 2026-12-10 (horizon `2026-12-10T18:13:51Z`). Scripts and raw outputs: this folder (`qN_*.py` with matching `.out`; `load.py` is the shared loader; per-season coverage is in `coverage_by_season.csv`). Run from the repo root with `PYTHONPATH=.`. Nothing was written under the repo, no network, no ledger, no authoriser. The only "agreement" numbers below compare data fields with other data fields (depth-chart QB vs the QB who took the first dropback); no prediction is scored against a result.

## 1. Findings, ranked by impact

### F1. Injury timing for 2025-2026 is lost for good, and the live capture has run twice (HIGH for 2027 evaluation and for any injury-aware challenger)
Script `q1_injuries.py` (`q1_injuries.out`), `q7_live2026.py`.
- `known_at_basis`: 2009 4,821 rows `none`; 2010 62 `none`, 4,429 timed; 2011-2024 all `source_timestamp`; **2025: 6,068 rows, all `none`**; **2026: 4,189 `none`, only 214 `first_seen_live`**.
- All 214 live rows are week 14, all stamped `2026-12-10T15:20:22Z` (one instant). The ingest log has exactly two refreshes (Dec 10 15:20 and 18:12 UTC) after the Dec 9 initial load. 2026 weeks 1-13 (all 386 played team-games, `injury_coverage.status = untimed`) can never be timed.
- Played team-games by injury status: 2009 533 untimed; 2010 20 untimed; 2011-2024 timed except 27 `no_report_rows`; 2025 570/570 untimed; 2026 386/386 untimed.
- Consequence: the strict pregame view has zero usable injury rows for 2025 and 2026 played games. The first season that can have timed injuries again is 2027, and only if refreshes happen (see section 3).

### F2. Staleness and what is missing today (2026-12-16) (HIGH for the live path)
`q7_live2026.py`, horizon snapshots.
- Latest horizon `2026-12-10T18:13:51Z`, 5.5 days old. Played: weeks 1-13 (193 games, last kickoff 2026-12-08 01:15 UTC). **All 15 week-14 games (Dec 11-15) are not in the tables**; week-14 injury reports (Wed Dec 9 / Thu Dec 10 versions only) and depth snapshots after Dec 10 07:01 UTC are missing.
- Week 15 TNF kicks 2026-12-18 01:15 UTC; its early cutoff (Tue Dec 15 14:00 UTC) has passed; its final cutoff is Dec 17 about 23:45 UTC. Week-14 results are not in the tables yet; once a refresh sees them their availability is `max(first_seen_at, game_end)` (F8), not the 36 h rule. A refresh is needed before any week-15 issuance; there is no scheduler.
- Market columns in `games.csv` move between refreshes (23 away-moneyline, 4 spread, 3 total changes in one day). They are refresh-time quotes, not closes; each refresh is preserved in `_superseded/games/` (3 files so far), which is the only history of line movement.
- `games.csv` kickoff and `gameday` unchanged across the three saved versions; no schedule-change history exists for earlier seasons (final-state only).

### F3. The 2025+ timestamped QB depth chart is the strongest unused QB information, with only 956 games of history (HIGH value, thin sample)
`q3_depth.py`, `q4_qb_depth.py` (`q4_qb_depth_rows.csv`), `q5_weekly_depth.py`.
- Depth rank-1 QB at the last snapshot before the final cutoff equals the QB who took the first dropback: 91.8% (2025, n=570), 93.3% (2026, n=386). Previous-game starter carry-forward: 86.5% and 86.8%. At the early cutoff: 89.8% and 90.9%.
- Where the depth chart and the previous starter name different QBs (117 of 956 team-games, in 2025 (the Phase 0 lockbox season) and 2026): the chart names the actual first-dropback QB in 70.9%, carry-forward in 23.9%. This is a descriptive data-field comparison on lockbox-adjacent seasons; it is not used to choose anything, and the plain agreement rates above are the ones to quote.
- The 91.8-93.3% level (not about 99%) is itself evidence that snapshots are genuinely pre-game.
- Snapshot cadence: daily in-season (2025 mean gap 1.01 days, one missing calendar date 2025-12-13; 2026 mean 0.58 days). Every played 2025-26 team-game has a snapshot before both cutoffs; age of the latest snapshot at the final cutoff: median 11.2 h (2025, max 38.7 h), 5.3 h (2026, max 16.8 h).
- Weekly untimed 2001-2024 charts (descriptive field comparison across all historical seasons, not used for selection): QB1 equals the actual starter 86-95% over 2009-2024, which is about the same as previous-starter carry-forward (85-92%). They show no sign of post-game construction, and no more than persistence. 2004 is anomalous (63% agreement, 187 differences from carry-forward); 2001 has 31 teams; 2005 has 17 weeks.
- Diff of the raw 2026 depth-chart file, Dec 9 vs Dec 10 (`q16_superseded_diff.py`): all 884,186 rows with snapshot time up to Dec 9 07:01Z are identical in both files (0 added, removed or edited), so no backfill over that one interval; longer horizons are untested.
- No model reads the depth chart (`depth_asof` is used only by `evaluation/qb_study.py`). It can be judged only on 2025-26 (retrospective, lockbox-adjacent) and prospectively from 2027.

### F4. `games.csv` listed starters degrade sharply in 2024; `qb_game.started` also has defects (MEDIUM; matters for validation and any starter-based label)
`q2_games.py`, `q2b_starters.py`, `q14_started.py`.
- `home/away_qb_id` differs from the first-dropback QB: 0-8 per season through 2023 (0 in 2023), then **37 of 570 in 2024 (6.5%)**, 8 in 2025, 13 of 386 in 2026 (2022: 7). In 2024, 33 of the 37 list a QB with no dropbacks in the game (stale or backup listings: WAS lists Mariota in 5 games Daniels played; IND lists Flacco while Richardson played).
- Implication: the depth-chart validation (QB1 agreement 91.6%, threshold 0.75) compares against this noisy column, so it understates the chart. Any oracle or "actual starter" label built from `games.csv` for 2024+ is wrong about 6%; use `qb_game.started`.
- `qb_game.started` (= first dropback) is not always the true starter: `started` differs from `is_primary` in 1.8-6.2% of team-games per season (mostly legitimate early injuries: 120 starter rows have at most 5 dropbacks), and about 20 of the 120 starters with at most 5 dropbacks are non-QBs (RB/WR/P trick plays, e.g. `2026_09_JAX_BAL` Derrick Henry, `2004_07_SEA_ARI` Larry Fitzgerald, `2014_16_IND_DAL` Patrick McAfee); 11 starter rows have zero attempts. These can become the carry-forward "c1" in `features/qb.py` for the next game (about 0.1-0.2% of team-games).

### F5. The injury table holds one row version per player-week in every season, and `known_at` is the last-modified time of the surviving row (MEDIUM; interpretation risk)
`q1_injuries.py`, `q1b_injury_timing.py`.
- Mean versions per (season, week, team, player) = 1.00 for 2009-2026 (maximum 1 in every season except two team-players in 2024 week 15). The Wed/Thu/Fri trajectory (e.g. DNP then Limited) does not exist in any historical year.
- The same loss is happening live: between the Dec 9 and Dec 10 raw 2026 files, 13 of the 20 week-14 player-rows already present changed status (`q16_superseded_diff.py`). Those 13 Dec-9 versions are in `_superseded/injuries/` only and are absent from `injury_report` (the initial load is never ledgered; the table keeps the Dec-10 version, stamped `first_seen_live`). From the first refresh onward the ledger (`ledger.py`, `tables/injuries.py:111-127`) does keep every later version as its own row.
- Modal `known_at` moves between regimes: 2010-2020 Friday 05:00-09:00 ET (94% of rows in hours 5-9 for 2010-15), 2021-2024 Friday 13:00-16:00 ET (89% in hours 13-16). Hours before kickoff for the latest row per team-game: median 54.9 h (2010-20) vs 46.7 h (2021-24). The older stamps precede the usual Friday-afternoon official release by about 8 h, so they are probably not publication times (cannot be verified here). It is harmless at the final cutoff (5th percentile of the latest row is 31-40 h before kickoff pre-2021 and 22-26 h from 2021; the cutoff is 1.5 h before), but `known_at` must not be used at hour resolution or for the early cutoff.
- Share of timed rows known before the early cutoff (Tue 09:00 ET): 0.0-1.3% by season. The early-cutoff injury view is empty by construction, not by data loss.
- Consistency checks pass: players designated OUT played (offense or defense snaps > 0) in 0.0-0.2% of cases in 2013-2026; QUESTIONABLE players played 50-68%; actual starting QB designated OUT/DOUBTFUL: 2 of about 1,600 starter-games that appear on the report (2009_12 DET, 2010_15 MIN). So final-version statuses are not post-game contaminated.
- The 26 timed rows stamped after kickoff (as in the docs) are 13 in 2020, 5 in 2019, 3 in 2021 and 5 elsewhere; excluded by rule.

### F6. Upstream source gaps in the 2026 schedule file (MEDIUM for any use of surface/weather/referee; B0 unaffected)
`q7_live2026.py`.
- Played 2026 weeks 5-13: `surface`, `referee`, `temp`, `wind` are null in all but one game (128 of 129 played games in weeks 5-13), while weeks 1-4 and the unplayed weeks 14-18 have surface populated. `roof` is intact for all 193 played games, so `indoor_prior` is unaffected.
- `surface` is classed `pre_game` but is 23% null in 2025-26 as a group. Do not use per-game surface; if ever wanted, use a static stadium table. A climatology built from observed weather loses 2026.
- 2025: 1 surface null; 2022: 6; 2023: 35. `temp` null share of played games: about 25-30% before 2020 (domes), then 33-62% in 2022-25 and 77% in 2026.

### F7. Smaller consistency findings (LOW)
`q2_games.py`, `q8_schedule.py`, `q12_fk.py`, `q13_endtimes.py`.
- **Clean:** canonical teams in every table; no duplicate keys; every `game_id` in `dim_game`; `team_game` scores equal `dim_game` scores for 14,932/14,932; `is_home`, `neutral_site`, `game_type` consistent; every played 2013+ game has snaps and equals the `has_snaps` flag; injury `gsis_id` all exist in `dim_player`; depth: 89 rows (0.004%) have an id not in `dim_player`, 0.6% of rows have no id; no dup matchups. Three played games lack play-by-play (1999-2000).
- `no_report_rows` for played team-games (27 in 2009-2024): 14 in the 2023 postseason (the 2023 file stops after week 19: 4 DIV, 2 CON and 1 SB games), 3 other postseason (2013 SB x2, 2018 CON x1) and 10 regular-season. Tune window 2009-2015: 5 team-games.
- `home_rest/away_rest` reflect the original schedule, not flexes or the absent cancelled 2022 CIN-BUF game: 34 team-game rows disagree with the calendar gap (2019: 12, 2021: 20, 2022: 2); none in 2009-2015 beyond the documented season-opener default of 7.
- Game end times: 1,600 games 1999-2004 use a constant (kickoff +6 h; 1999 +14 h). 24 games from 2005 on use the fallback. Three 2003-04 games pass the plausibility gate with 7.2-7.5 h "durations" (local time labelled UTC). Durations from play-by-play have median 3.1 h; 17 of 5,869 are below 2.3 h or above 4.8 h. All errors are on the conservative side, and `result_available_at = game_end + 36 h` for every row, so no point-in-time risk was found.
- Kickoff times: no 1999 values (all 259 estimated); all other seasons have real times; `gameday` equals the ET date of `kickoff_utc` for all 7,548 games (no DST artefacts).
- Neutral sites: 2026 has 9 international neutral games (Melbourne, Rio, London x3, Paris, Madrid, Munich, Mexico City); `neutral_site` is a pre-game flag, so B0 sees them. 16 home teams show 2-3 distinct stadium ids over 2023-26 (neutral-site games count under the designated home team and some venues are new), so `indoor_prior` history by stadium is thin for those (NaN by design).

### F8. `observed_ingest` has never run on real data, and it stamps availability from the first sight of ANY play-by-play for the game (MEDIUM for live provenance; small for B0)
`q2_games.py` (basis counts), `nflpred/data/tables/games.py:119-128`, `nflpred/data/ledger.py:86-98`, `q16_superseded_diff.py`.
- `result_available_basis` has zero `observed_ingest` rows in any season; `_first_seen/` holds only `injury_rows.jsonl` (no `pbp_games.jsonl`). Week 14 will be the first use.
- The rule is `result_available_at = max(first_seen_at, game_end)`: the 36 h buffer is NOT added on top. A late refresh therefore makes a result available later than the 36 h rule (a Wednesday first sight of a Sunday game gives Wednesday); an early refresh makes it available earlier than 36 h.
- `first_seen_at` is the first refresh at which the game id appears in play-by-play. The ledger records `n_plays_at_first_seen` and `last_play_time_at_first_seen`, but nothing reads them. A refresh during a game stamps that time; availability then becomes `game_end` although the final plays and score were fetched only at a later refresh. The effect is hours and cannot reach B0's next final cutoff (shortest turnaround about 3 days), but it contradicts the "we really had the data" claim and matters for early-cutoff or hour-level use. Possible fix: require the first-seen play count and last play time to indicate a finished game, or stamp with the first refresh at which the score is present.
- B0's freshness depends on one refresh between each game's end and the teams' next final cutoff. With the shortest turnarounds (Mon night to Thu night about 3 days) a Wed-Sun daily cadence suffices for the final cutoff; a Monday or Tuesday refresh matters only for the early cutoff (Tue 09:00 ET).

## 2. Coverage table (played games; full per-season file: `coverage_by_season.csv`)

| table | seasons | rows | timestamp status | notes |
|---|---|---|---|---|
| dim_game | 1999-2026 | 7,548 (7,469 played) | kickoff final-state; 1999 kickoffs estimated; end time pbp-based from 2005 (24 fallbacks) | 2026: 193 played, weeks 14-18 open; surface/ref/temp null wk 5-13 |
| team_game / qb_game | 1999-2026 | 14,932 / 18,509 | result_available = end + 36 h (rule) | 3 games no pbp; air yards/CPOE null before 2006 |
| player_game_snaps | 2013-2026 | 342,630 | post-game | 100% of played games; 2012 empty at source; 0 unmatched ids except 1 |
| injury_report | 2009-2026 | 95,155 | 2009 none; 2010 20 team-games none; 2010-24 source_timestamp; 2025 none (6,068); 2026 none (4,189) + 214 first_seen_live | one version per player-week everywhere |
| injury_coverage (played team-games) | 2009-2026 | 9,646 | timed 8,110; untimed 1,509 (2009: 533, 2010: 20, 2025: 570, 2026: 386); no_report_rows 27 | see F1 |
| depth_chart | weekly 2001-2024; timestamped 2025-26 | 2.31 M | weekly untimed (research only); 2025 554,215 rows / 221 snapshots; 2026 886,593 rows / 337 snapshots | validation passed 2026-12-10 (956 games) |
| market_game_lines | 1999-2026 | 7,548 | capture time unknown, mutated at each refresh | spread null only for 48 future 2026 games |

Per-season highlights: timed share of injury rows 98.6% in 2010, 100% in 2011-2024, 0% in 2009 and 2025, 4.9% in 2026 (all week 14). Exact per-season counts are in the csv.

## 3. The live 2026 path, 2027 prospective evaluation, and what C3 would add

What the 2027 evaluation (`EVALUATION_65_DESIGN.md` 2.9) needs from the data side, and today's state:
1. Scores and play-by-play for each 2027 game. Once a game is first seen in a refresh, availability is `max(first_seen_at, game_end)` (the 36 h buffer no longer applies; F8), so B0's inputs are only as fresh as the refresh cadence: each game needs one refresh between its end and the next final cutoff of both teams (shortest gap about 3 days, so daily Wed-Sun is enough). No scheduler exists (C3(c) means a human refreshes ad hoc). The `observed_ingest` path has never run on real data.
2. A 2027 schedule in `games.csv` (published about May 2027) and 2027 files for pbp, injuries, depth charts, snaps. `sources.py` enumerates seasons through `current_season()`, so the files are requested automatically; behaviour on a not-yet-published 2027 file (HTTP 404) was not tested here (no network).
3. Depth-chart validation must be re-run for 2027 (`depth_asof` requires `passed`); the current pass covers 2025-26 only.
4. Timed injury rows exist only from first-seen stamps (the 2025+ source has no `date_modified`). First-seen time is an upper bound, so features are never leaky but can be late. Under daily Wed-Sun refreshes the error is at most about 1 day, far inside the final cutoff; under no cadence the Friday final report may be first seen after kickoff and the game is treated as `unavailable`.
5. Market lines: refresh-time quotes only. A context benchmark that is meant to be closing needs a refresh just before kickoff and retention of every superseded `games.csv` (already automatic).

What C3(a) (manual daily Wed-Sun plus a pre-kickoff refresh) adds that no historical year has:
- Timed injury rows for 2027 (the only way to repair F1). Versions: from the first refresh onward each new row version is a separate ledger row (`tables/injuries.py:111-127`), so Wed/Thu/Fri changes become separate rows only if a refresh happens between them; a version that appears and is replaced between two refreshes is lost, and anything in the initial load is never ledgered (13 of 20 week-14 Wed rows already lost this way, F5). Row versions per player-week would rise above 1.0; the size cannot be measured from existing data.
- A real first-seen record of depth-chart snapshots is NOT needed: the source already timestamps them daily. Depth charts are therefore the cheap QB signal; injury capture matters mainly for non-QB availability and for QB status between depth-chart snapshots. The R2 result (non-QB injuries add little historically) lowers the value of C3 for accuracy; its main value is the QB path and the option to judge injury-aware challengers prospectively.

## 4. Unused information already in the repository (point-in-time, leakage, coverage, prior)

Priors are expectations, not measurements; none was evaluated against outcomes. Every item below sits next to a failed screening record (F1-F10, K=10 and sample 1,866 tune games), so expected effects are small relative to detectability.

| candidate | source columns | available pre-game? | coverage | leakage risk | prior value |
|---|---|---|---|---|---|
| QB depth-chart QB1 at cutoff (2025+) | `depth_chart` slot QB rank 1, snapshot known_at | yes, timestamped, validated | 2025-26: 956 of 956 played team-games; 0 before 2025 | low (per-snapshot timestamps; 91.8-93.3% QB1 agreement is below ex-post levels) | highest of this list as a replacement for carry-forward c1 in `features/qb.py` (F9), but F9 itself did not pass on tune; only judgeable prospectively (2027+). Sample: about 285 games a season |
| Snap-weighted injury burden | `injury_report` x `player_game_snaps` (previous 4 games' max(off, def) share, results available before the cutoff) | yes: injury rows already timed 2010-24, snaps lag by the 36 h rule | 97% of designated rows (OUT, DOUBTFUL, QUESTIONABLE, 2013+) have a prior snap record; 99.8% of injury ids exist in snaps ever | low (same gating as R2) | modest in principle: R2 weights positions equally within group, but 12% of OUT rows are players with under 10% snap share, 55% above 50% (OL: 5.7% under 10%, 74% above 60%). Only 2013-2015 overlap tune, 2016+ is confirm: untestable cleanly now |
| Lineup continuity (share of OL/DL/QB snaps held by last game's top-N snappers still not designated OUT) | snaps + injuries | yes | 2013+ | low | low-moderate; collinear with the burden above |
| QB draft pick/round, birth date (youth prior for QBs with under 200 career dropbacks) | `dim_player` draft_year/round/pick, birth_date | yes, static (draft is public; file is current-state but these fields do not change) | 9% of starts are novice QBs; 83% of novices have a draft pick, 17% undrafted or null; birth date null 0% in novices | none | low: touches 5-13% of team-games and replaces one constant (`mu_novice`); F9/F10 failed on tune |
| Head-coach tenure / new coach | `dim_game` home_coach, away_coach (derive from prior games; week-1 coach is offseason knowledge) | week 1 yes; in-season changes have no announcement time (use after the first game) | 224 first games under a new coach 1999-2026 (43 in-season; about 8-9 per season); coach names never null | low if lagged | low; sample too small to detect (previous assessment agrees) |
| Surface / stadium | `surface`, `stadium_id` | static per stadium | 2026 weeks 5-13 null per game | none with a stadium table | about 0 for winner |
| Practice-participation trend | needs captured versions | only from 2027 | 0 historical | low | unknown; the only truly new information class, available only through C3 |
| Pace/plays per game, penalty, success-rate columns | `team_game` | yes | full | low | already screened (F2-F7), no new information |

Not recommended: weather columns, referee, actual starters (at-kickoff), market columns (isolated).

## 5. Recommended data improvements (effort)

1. Refresh now (`data update`), then daily Wed-Sun plus pre-kickoff through the season (C3(a)); until a runner exists, set a human schedule. Effort: minutes per run; zero code. Highest value for the 2027 sample (F1, F6).
2. Keep the `_superseded/injuries/` copies (they already hold the only record of pre-refresh versions) and make the build read them, so versions seen only in superseded files appear in `injury_report` (stamped with the file's fetch time). Effort: small code change in `tables/injuries.py`, to be done in a new registered version.
2b. Fix `observed_ingest` stamping (F8): require a finished game at first sight. Effort: small; touches the data layer, so route via the owner.
3. Build the 2025-27 QB labels from `qb_game.started`/`is_primary`, not `games.csv` starters; add a validation line that reports `games.csv` vs first-dropback disagreement by season (F4). Effort: under an hour.
4. Handle trick-play and early-exit starters in the carry-forward starter (e.g. require at least one attempt or a QB position) before any F9 re-run (F4). Effort: small, but changes frozen code; do it only in a new registered version.
5. Add a static stadium table (surface, roof type, coordinates, altitude, time zone) to remove the dependence on per-game nfldata fields that go null (F6); needed by the earlier assessment's derived-feature group anyway. Effort: half a day; about 70 stadium ids.
6. Run the depth-chart validation again after the first 2027 week and on each season rollover; add an in-season weekly QB1-agreement tracker against `qb_game.started` (not `games.csv`). Effort: small.
7. Log known source gaps (2023 postseason injuries, 2026 surface/referee/weather nulls, 2004 weekly depth chart) in `DATA_SOURCES.md` known defects. Effort: minutes.
8. Optional, only if the owner wants an injury-aware challenger: pre-register the snap-weighted burden (2013+ snaps) and judge prospectively; do not test on tune (2013-15 overlap is 3 seasons).

## 6. What was not checked
- Whether nflverse pre-2021 `date_modified` is publication time (no source of truth here).
- Behaviour of the downloader when a 2027 file does not exist yet (no network use allowed).
- The ledger, window files and anything in `experiments/ledger` were not read.
- pbp raw files were re-read only for the final-score check (`q17_pbp_scores.py`: max `home_score`/`away_score` and `total_*_score` per game vs the schedule, 7,466 played games with pbp, 0 mismatches; `team_game.points_for` is copied from `dim_game`, so the earlier team_game vs dim_game comparison alone is circular). Play-level statistics were not re-derived; end times and kickoffs are read from `dim_game`.
- Read-only hygiene: `git status --porcelain` is empty (any `__pycache__` is ignored); later runs used `PYTHONDONTWRITEBYTECODE=1`.
