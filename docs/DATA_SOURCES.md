# Phase 1 data sources: coverage, limits and timing

Companion to `docs/PHASE1_PLAN.md` (the approved design) and `docs/DATA_DICTIONARY.md` (every column, generated).
This file records what each source actually contains, what it cannot tell us, and how each limitation is handled.
Numbers below were measured on the data downloaded on 2026-12-09 and checked by `python -m nflpred data validate`;
rerun it for current figures (`data/v1/reports/<UTC>/`).

All sources are free nflverse files. Raw files are stored unmodified under `data/v1/raw/<source>/` with a
`.meta.json` sidecar (URL, SHA-256, size, ETag, `last_modified`, fetch time, fetch kind). Nothing is ever edited in place.

## Sources

| source | files | seasons | raw size | used for | update behaviour |
|---|---|---|---|---|---|
| `games` (nfldata `games.csv`) | 1 | 1999–2026 | 2.2 MB | schedule, scores, kickoff date/time, roof/surface/weather, listed starters; market columns (isolated) | edited in place; scores appear after games |
| `pbp` (nflverse play-by-play) | 28 | 1999–2026 | 468 MB | `team_game`, `qb_game`, game end times | current season changes through the week; whole files are re-published after nflverse model refreshes |
| `injuries` | 18 | 2009–2026 | 12 MB | `injury_report`, `injury_coverage` | current season updated through the week |
| `depth_charts` | 26 | 2001–2026 | 208 MB | `depth_chart` (research and 2025+ validated use) | 2025+ gains daily snapshots |
| `snap_counts` | 14 | 2013–2026 | 30 MB | `player_game_snaps` | appended weekly |
| `players` | 1 | all | 7.4 MB | `dim_player`, PFR→GSIS crosswalk | edited in place |
| `stats_team` | 28 | 1999–2026 | 2.1 MB | validation only: reconciling our own aggregates | appended weekly |

Processed tables: 53 MB of CSV.gz under `data/v1/processed/core/` (the depth chart alone is 39 MB) plus the isolated market table.
Everything under `data/v1/` is git-ignored; reproducibility comes from the snapshot manifests (`nflpred data snapshot`), which
record the SHA-256 of every raw file and every table.

**Deferred (approved decision 4):** participation, weekly rosters, officials, contracts. Nothing in Phase 1 reads them.

## Coverage (played games)

| table | coverage |
|---|---|
| `dim_game` | 7,548 games 1999–2026; 7,469 played (2026 is in progress: 193 of 272 games played) |
| `team_game`, `qb_game` | 7,466 played games with play-by-play (14,932 team-games, 18,509 QB-games). Three played games have no play-by-play: `1999_01_BAL_STL`, `2000_03_SD_KC`, `2000_06_BUF_MIA` (WARN, listed by the validator) |
| `player_game_snaps` | 2013–2026, every played game; 342,630 rows. The 2012 source file exists but is empty; 2010–2011 do not exist |
| `injury_report` | 2009–2026, 94,954 rows; 79,801 rows carry a verified timestamp |
| `injury_coverage` | one row per team-game (9,804): 8,110 `timed`, 1,511 `untimed`, 183 `no_report_rows` (missing, not healthy). The 183 are 27 played team-games in 2009–2024 (15 of them in 2023) and 156 team-games of 2026 games not yet played |
| `depth_chart` | weekly 2001–2024 (research only), timestamped 2025–2026 |
| `market_game_lines` | 7,548 games (isolated) |

## Timing semantics

### Cutoffs
`early` = Tuesday 09:00 America/New_York of game week; `final` = kickoff − 90 minutes (configured in `config/default.toml`, unchanged
from Phase 0). A value is usable for a prediction only when its `known_at` (or a prior game's `result_available_at`) is strictly
before the cutoff.

### When a result becomes known (approved revision of the kickoff + 4h assumption)
`result_available_at = game_end + 36 hours`, deliberately conservative: scores are public at the final whistle, but play-level
statistics, EPA and corrections are not reliably final until the next play-by-play refresh.

- `game_end`: the last plausible play timestamp (`time_of_day`), where plausible means within 1.5–8 hours of kickoff and inside a
  median ±4 h window of the game's other plays; otherwise `kickoff + 6 h`, or `kickoff + 14 h` when the kickoff itself is estimated
  (1999 has no kick times). `result_available_basis` records which rule applied.
- Games first observed in a refresh of the live data use `observed_ingest = max(first_seen_at, game_end)`: the real ingestion time.
  Initial loads are never ledgered, because their download time says nothing about when the data first existed.
- Games not yet played have no result availability.

Consequence, measured: at the **final** cutoff 0 of 14,938 team-games have a previous game whose result is unavailable (the check is an
ERROR). At the **early** (Tuesday 09:00) cutoff, 18.5% of team-games have a prior result that is not yet available, mostly Monday-night
games; this is reported as INFO because it is the intended behaviour of a conservative rule.

### Play-by-play timestamps
`time_of_day` has four eras: null (1999–2000), a bare clock without a date (2001–2002), local times labelled as UTC (2003–2004,
e.g. `2003-09-07T13:06:08Z` for a 1 pm ET kickoff) and correct UTC ISO timestamps from 2005 (93–97% of plays have one; the rest are null).
Only ISO strings are parsed; the mislabeled ones fail the duration plausibility check against the scheduled kickoff and fall back
to the kickoff-based rule. Kickoff times themselves come from `games.csv`, which has none for 1999 (those kickoffs are flagged estimated).

### Injuries
`date_modified` exists in the source for 2009–2024 only. Approved decision 3 sets the policy:

| season(s) | `known_at` | `known_at_basis` | in strict pregame views |
|---|---|---|---|
| 2009 | none (not inferred) | `none` | no |
| 2010–2024 | source `date_modified` | `source_timestamp` | yes, when `known_at` < cutoff |
| 2025–2026 | none until our own refreshes observe a row version | `first_seen_live` once observed, else `none` | only first-seen rows |

26 timed rows (0.033%) in the verified seasons are stamped after kickoff; they are excluded by the cutoff rule, not repaired.
Consequence for evaluation: the 2025 season, the Phase 0 lockbox, has **no** strictly verified injury data.

### Depth charts
Two regimes. `weekly_2001_2024` has no timestamp: the file does not say when a snapshot was taken, so approved decision 2 keeps the
rows for research but no pregame accessor returns them, including a one-week-lagged version. `timestamped_2025plus` carries a
timestamp per snapshot and is usable only while `_validation_status.json` records `depth_charts_2025plus.passed`. The last
validation: 956 games checked, QB1 agreement with the games file 91.6% (threshold 75%), 100% of snapshots within 14 days of the
game, no timestamp after the file's fetch time: passed.

### Team identity
Canonical code = the franchise's current code (`LV`, `LAC`, `LA`). Historical aliases (`OAK` ≤ 2019, `SD` ≤ 2016, `STL` ≤ 2015)
are accepted only inside their era; an unknown code stops the build. `game_id` embeds the historical code (`2019_01_DEN_OAK`)
while play-by-play team columns use the modern one.

## What "missing", "zero" and "unavailable" mean here
A null is never zero. Era-gated columns (air yards, CPOE before 2006) are null before the source records them. The only zero-fill in the
pipeline is `schema.observed_zero`, applied to counts of events the pipeline can see did not happen (penalties, kneels, spikes,
two-point attempts, scrimmage plays, injury rows per team-game). A team-game with no injury-report rows is `no_report_rows`: missing,
not healthy. A test scans the source for any other `fillna(0)`.

## Market isolation
Market columns exist only in `market_game_lines`. The independent tables contain no column matching `MARKET_PATTERN`; the
play-by-play reader names its 40 columns explicitly and never reads `vegas_*`, `spread_line` or `total_line`; the pregame accessor
refuses market tables. The validator audits it: correlation between the kickoff win probability in play-by-play and the spread is
+0.003 (limit 0.30), whereas the `vegas_*` columns, which are never read, correlate about 0.99.

## Reconciliation against nflverse's own team statistics (validation only)

164,076 team-game statistics were compared with `stats_team` (14,932 team-games × 11 statistics) and 14,932 scores with the
schedule file.

- **Scores:** 0 mismatches.
- **QB rows vs team totals:** 0 unexplained of 119,456 comparisons (8 explained).
- **Team statistics:** 1,949 statistic-level differences: 1,945 reproduced exactly by a stated rule, **4 unexplained** (0.0024% of
  comparisons, limit 0.05%), plus 17 whole-row cases (16 team-games absent from the reference, 1 reference row with no valid team).
  Rules: the reference counts every row that carries a pass/rush flag including `no_play`, punts and null play types (1,535);
  a reference row that is the sum of the two teams (188, plus 2 that also include unrecorded penalties); penalties named only in
  play descriptions because the structured fields hold one penalty per play (110 counts, 108 yard totals, each re-derived from the
  description text); 2 lateral-yardage cases. A rule is accepted only when it reproduces the reference value exactly.
- **The 4 unexplained**, investigated by hand against the raw plays and listed in `recon_team_stats.csv`:
  `1999_09_PHI_CAR` CAR attempts (reference omits the spike) and rush yards (the reference's carries and yards use different play
  sets); `2004_14_NO_DAL` DAL attempts (reference counts a second, intercepted pass thrown by a lateral recipient);
  `2014_09_SD_MIA` MIA penalty yards (reference books 10 yards for a penalty the description gives as 0 yards).
- **Listed starters:** the schedule file's starter differs from the first-dropback QB in 131 of 14,932 team-games; 127 are explained
  (the listed starter never dropped back, the schedule lists none, or he took more dropbacks than the QB with the first dropback);
  4 are not (`2024_18_HOU_TEN`, `2022_18_TB_ATL`, `2024_07_MIA_IND`, `2025_14_WAS_MIN`).

## Known source defects and open items

- 3 played games without play-by-play (above); they have a `dim_game` row and score, but no team or QB rows.
- 9 scrimmage plays have a null EPA in the source; they are excluded from the EPA sums, counted in `n_epa_missing`, and still counted as plays.
- 17 injury rows (0.018%) have no game that week (bye or week mismatch); retained, not joined.
- `players.csv` carries current-state columns; they are never joined to history.
- The 4 unexplained reconciliation items and 4 unexplained starters above.
- No verifiable injury timestamps for 2009 and 2025–2026, as above.
- Result-availability rule is a documented assumption, not an observed fact, for every game that was not first seen in a live refresh.
- `team_game.rush_yards` excludes the yards a lateral recipient gains (two games differ from the reference by that amount).
