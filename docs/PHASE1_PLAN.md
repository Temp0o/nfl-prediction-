# Phase 1 plan: data layer (approved with changes)

Status: **approved**. This document is the contract for Phase 1. Where it says "must", a test or a validation check
enforces it. Phase 2 (opponent-adjusted ratings) is explicitly **out of scope**.

## 0. Approved decisions (from the plan review)

| # | Decision | Consequence in this plan |
|---|---|---|
| 1 | Storage is **CSV.gz** with explicit schemas and nullable types | Every table has a declared schema (`nflpred/data/schema.py`); pandas nullable dtypes (`Int64`, `Float64`, `string`, `boolean`); writes are deterministic (sorted rows, fixed gzip mtime) so rebuilds are byte-identical. No Parquet, no new dependency. |
| 2 | Weekly depth charts 2001-2024 are **research only**: excluded from **all** pregame features, including a lagged W-1 view | No accessor returns them for prediction. We cannot establish that those snapshots existed before the prediction cutoff. The 2025+ timestamped source becomes usable only after it passes validation. |
| 3 | **No inferred injury timestamps** (no "kickoff - 24h"). Verified source timestamps 2010-2024; our own first-seen timestamps for future collection | 2009 and 2025-2026 injury rows are retained but have `known_at = null` and are excluded from strict point-in-time views until a first-seen timestamp exists. |
| 4 | Participation, weekly rosters, officials, contracts are **deferred** | Not downloaded in Phase 1. They are listed in `docs/DATA_SOURCES.md` as deferred. |
| 5 | Superseded raw files are **retained**; pruned only by an explicit command | `data/v1/raw/_superseded/` keeps every replaced version. `nflpred data prune-superseded` is a dry run unless `--yes` is given. |

Additional requirements, all binding:

* **Result availability is conservative and honest.** Not "kickoff + 4h". See section 5.
* **Validation reports each reconciliation mismatch individually**, not just aggregate percentages. Every unexplained
  discrepancy is investigated and either fixed or documented with its cause. See section 9.
* **No artificial historical availability timestamps**, ever, to make a dataset usable.
* **Missing, zero and unavailable are three different things** at every layer. See section 6.
* **Phase 0 is preserved**: all 79 tests, the frozen `src/` scripts (hash-guarded), and the 28/28 bit-for-bit
  reproduction of the original model.
* **Market information is isolated** from the independent pipeline. See section 7.

## 1. Scope

In scope: acquire and retain raw nflverse data (play-by-play 1999+, injuries, depth charts, snap counts, players,
games/schedule); build reliable team-game and QB-game tables of *sufficient statistics*; map team and player IDs
consistently; make timing explicit per column; incremental, reproducible, refreshable builds; measurable validation.

Out of scope (belongs to later phases): opponent adjustment arithmetic, ratings, QB value, injury impact weights,
any model feature, any prediction. `data/v1/features/` is created empty and stays unused.

## 2. Layout (everything under git-ignored `data/`)

```
data/v1/raw/<source>/<file>             raw bytes exactly as downloaded
data/v1/raw/<source>/<file>.meta.json   url, sha256, bytes, etag, last_modified, fetched_at, fetch_kind, previous_sha256
data/v1/raw/_superseded/                every replaced version (kept until `prune-superseded --yes`)
data/v1/raw/_ingest_log.jsonl           append-only record of every fetch decision
data/v1/raw/_first_seen/                first-seen ledgers (pbp games, injury row versions)
data/v1/processed/core/<table>.csv.gz   the independent pipeline's tables
data/v1/processed/market/               market_game_lines.csv.gz (isolated, see section 7)
data/v1/processed/_parts/<table>/<season>.csv.gz   per-season build cache
data/v1/processed/_build_state.json     input hashes + transform versions
data/v1/features/                       reserved for Phase 2+, empty in Phase 1
data/v1/reports/<UTC>/                  validation reports
```

Legacy `data/raw`, `data/processed` and Phase 0 `data/store` are untouched. Frozen snapshots of processed tables reuse
the Phase 0 `SnapshotStore` (content-addressed, manifest in git).

## 3. Sources (all free, no keys)

| Source | URL pattern | Seasons | Notes |
|---|---|---|---|
| games / schedule | nfldata `games.csv` | 1999+ | scores, kickoff date/time, stadium, roof, coaches, QBs, market columns (isolated) |
| play-by-play | nflverse-data `pbp/play_by_play_<s>.csv.gz` | 1999+ | 372 columns; ~13-22 MB per season; re-published after model refreshes |
| injuries | `injuries/injuries_<s>.csv` | 2009+ | `date_modified` only for 2009-2024 |
| depth charts | `depth_charts/depth_charts_<s>.csv` | 2001+ | two source regimes (weekly 2001-2024, timestamped 2025+) |
| snap counts | `snap_counts/snap_counts_<s>.csv` | 2013+ | 2012 file exists but is empty |
| players | `players/players.csv` | all | static attributes whitelisted; current-state columns never joined to history |
| team stats (validation only) | `stats_team/stats_team_week_<s>.csv.gz` | 1999+ | used only to reconcile our own aggregates; not an input to any table |

Deferred (decision 4): participation, weekly rosters, officials, contracts.
Core download is about 770 MB raw; processed output is roughly 100 MB (to be measured and reported).
Each source's coverage, limits, update frequency and timing semantics are documented in `docs/DATA_SOURCES.md`.

## 4. Tables

Core tables (independent pipeline):

* `dim_team`, `dim_team_alias`: canonical franchise code; aliases valid only in their seasons (OAK to 2019, SD to 2016,
  STL to 2015).
* `dim_position`: maps both depth-chart vocabularies to standard groups; an unmapped value fails the build.
* `dim_game`: one row per game. Scores, schedule facts, kickoff UTC, the two cutoffs, `game_end_utc`,
  `result_available_at` and its basis, flags `has_pbp` / `has_snaps`. Every column carries a timing class
  (`static`, `pre_game`, `at_kickoff`, `post_game`). **No market columns.**
* `dim_player`: whitelisted static attributes only (ids, name, birth date, draft year/round/pick, rookie season, college).
* `team_game`: per team per game, offense and defense **sufficient statistics** (counts and sums, never ratios) for
  dropback and rush plays, split all / early-down / competitive (0.05 <= wp <= 0.95); plus attempts, completions,
  yards, sacks, TDs, INTs, fumbles lost, turnovers, explosive plays, penalties, air-yards and CPOE sums with counts
  (null before 2006), points for/against, rest, home/neutral. All `post_game`.
* `qb_game`: per QB per game (started flag, primary flag, dropbacks, attempts, completions, yards, TD, INT, sacks,
  scrambles, EPA and success sums; era-gated columns null where the source does not provide them).
* `player_game_snaps` (2013+): offense/defense/special-teams snaps and percentages with `id_match_method`.
* `injury_report`: normalized statuses, `known_at`, `known_at_basis`. `injury_coverage`: per team-game row counts and
  the latest `known_at`.
* `depth_chart`: both regimes, `regime`, `known_at` (2025+ only), `timing_quality`.

Isolated: `market/market_game_lines` (spread, total, moneylines, odds). Never read by core code.

Exact columns, dtypes, nullability and timing class are declared in code and rendered into
`docs/DATA_DICTIONARY.md`; a test fails if the document drifts from the schema.

## 5. Point in time and result availability

Cutoffs come from Phase 0 (`snapshot_cutoff`): **early** = Tuesday 09:00 America/New_York of the game week,
**final** = kickoff minus 90 minutes.

Every column is classified `static`, `pre_game`, `at_kickoff` (e.g. the actual starting QB, observed temperature and
wind: known only around kickoff) or `post_game`. Pregame accessors refuse `at_kickoff` and `post_game` columns for the
target game.

**Result availability (revised; replaces "kickoff + 4h").**

```
game_end_utc        = time_of_day of the last play (UTC) when the implied duration is plausible (1.5h-8h)
                      else kickoff + 6h              (basis recorded)
result_available_at = game_end_utc + 36h             (basis: rule_game_end_plus_buffer | rule_kickoff_plus_fallback)
live data           = first-seen ingestion timestamp (basis: observed_ingest)
```

* The 36-hour buffer reflects that play-by-play-derived statistics are published by a nightly refresh and the league
  corrects statistics after the weekend; it is a **conservative bound, not an observation**, and is a config value
  (`config/data.toml`). It is never presented as an observed timestamp.
* Live data uses real ingestion: a game that first appears in a *refresh* of a play-by-play file (not the initial
  load) gets `result_available_at = max(first_seen_at, game_end_utc)`.
* Invariant enforced by validation (ERROR): for every team, the prior game's result is available before the
  next game's **final** cutoff. Validation also reports how many prior results are *not* yet available at the
  **early** cutoff (expected: Sunday-night and Monday-night games). That is the price of being conservative.

**Injuries (decision 3).** `known_at` is the source `date_modified` for seasons 2010-2024 only
(`known_at_basis = source_timestamp`). 2009 (0.4% populated) and 2025-2026 (column absent) keep their rows with
`known_at` null (`basis = none`). Rows first seen in a live refresh get `known_at = first_seen_at`
(`basis = first_seen_live`); rows loaded in an initial load get none. A team-game is injury-eligible for a cutoff only
if **all** its rows have `known_at` before the cutoff. A team-game with no report rows is *missing*, not zero.

**Depth charts (decision 2).** 2001-2024 weekly charts have no timestamp. They are stored for research with
`known_at` null and are never returned by any pregame accessor, including a W-1 lag. 2025+ rows use the source
snapshot `dt` and are accessible only if `_validation_status.json` records the depth-chart validation as passed.

**Never fabricated.** No code path writes a `known_at` that was not either observed in the source or recorded by our
own ingestion.

## 6. Missing vs zero vs unavailable

| State | Meaning | Representation |
|---|---|---|
| zero | observed, and the value is 0 | `0` |
| missing | the source should have it but does not | null plus a flag/coverage row |
| unavailable | not known at the cutoff, or not collected in that era | excluded by pregame accessors; era-gated columns have `available_from_season` |

Rules: no `fillna(0)` in table builders (a source-scan test enforces it); tables store sums and counts, not ratios
(a zero denominator cannot masquerade as a rate); games without play-by-play get no `team_game` rows (`has_pbp`
flag); pregame accessors return an `availability` column in {available, missing, unavailable}; unknown categorical
values (team codes, positions, statuses) fail the build with `UnmappedValueError` rather than passing through.

## 7. Market isolation

* Market columns from `games.csv` go only to `processed/market/`. `dim_game` carries none.
* `vegas_wp`, `vegas_home_wp`, `vegas_wpa` (r = 0.994 with the spread) and PBP `spread_line` / `total_line` are dropped
  at read time. Plain `wp` / `home_wp` do not track the spread (kickoff range 0.45-0.57) and are used, but the
  validation market audit re-checks that correlation every run.
* `MARKET_PATTERN` from Phase 0 is applied to every core table's column names; a test fails on any match.
* Core modules must not import or read the market table; a test scans their source.

## 8. IDs

Canonical team = current franchise code. Canonical game = nflverse `game_id` (identical across games, PBP and snaps).
Injuries and depth charts join through (season, week, team) to `dim_game`. Canonical player = GSIS id. Snap counts use
PFR ids mapped through `players.csv`; unmatched rows are kept with a null id and `id_match_method = 'unmatched'`.
No fuzzy name matching.

## 9. Validation (`nflpred data validate`)

Writes `data/v1/reports/<UTC>/` with `summary.json`, `checks.csv`, `coverage_matrix.csv`, `report.md` and one file
per reconciliation listing **every individual mismatch** with both values:

* `recon_scores.csv`: games.csv scores vs scores implied by play-by-play, per game.
* `recon_team_stats.csv`: our team-game aggregates vs the nflverse team-stats table, per team-game-stat.
* `recon_qb_vs_team.csv`: QB-level totals vs team totals, per team-game.

Each mismatch is classified `explained` (with the cause) or `unexplained`. Unexplained mismatches are investigated
before sign-off; the final report lists what remains. ERROR checks block snapshot creation; WARN checks are reported.
Other checks: schema and key uniqueness, ID coverage, era-gated nulls, market audit, timing invariants, coverage per
season, injury and depth-chart timing validation, determinism.

## 10. Build, download and refresh

* Download: `urllib` only. Conditional refresh by ETag / Last-Modified / length via HEAD; atomic download to a temp
  file; integrity check (gzip/CSV header); replaced versions move to `_superseded/`; sidecar and ingest log written.
  A 404 for a current or future season is logged as absent, not an error.
* Build: per-season play-by-play parts keyed by input sha256 and transform version; non-PBP tables rebuilt wholesale
  with an input-hash skip. Incremental output must equal a full rebuild byte-for-byte (tested).
* First-seen ledgers are appended at download time by diffing a new raw version against the previous one.

## 11. Integration with Phase 0

Preserved unchanged: `src/*` (hash-guarded), `config/default.toml` (so Phase 0 config hashes do not move), all Phase 0
modules, golden files and tests. New: `config/data.toml`, `nflpred/data/*` modules, a `data` subcommand registered in
`nflpred/cli.py`. Reused: `SnapshotStore`, `kickoff_utc`, `snapshot_cutoff`, `asof_join`, `assert_known_by`,
`MARKET_PATTERN`.

## 12. Build order

1. Foundations: sources registry, downloader, ledgers, schema/IO, IDs, local HTTP fixture tests.
2. Raw acquisition (full download).
3. Dimensions: teams, positions, `dim_game`, market lines, `dim_player`.
4. Play-by-play tables: `team_game`, `qb_game`, game end times.
5. Snap counts, injuries (+coverage), depth charts.
6. Pregame accessors and timing invariants.
7. Validation, reports, generated docs, snapshot command.

## 13. Completion criteria

* `nflpred data update` then `nflpred data build` then `nflpred data validate` run end to end on the real data.
* No validation ERROR; every WARN and every unexplained mismatch is either resolved or documented.
* Reported: actual coverage per source and season, validation results, unresolved issues.
* All 79 Phase 0 tests pass; `python -m nflpred baseline verify` reports 28/28; the legacy `src/` hash guard passes.
* New tests cover download behavior, schemas, IDs, aggregation correctness on hand-built fixtures, pregame
  boundaries, determinism and incremental-equals-full, market separation, zero-fill source scan, docs in sync.

## 14. As built: differences from the plan above

Recorded at completion so the plan and the code do not silently diverge.

* **Reconciliation classes.** A mismatch against nflverse's team statistics is `explained` only when a stated rule reproduces the
  reference value exactly (alternative play definition, a reference row that is the sum of two teams, penalties named only in play
  descriptions with their yards re-derived from the text, lateral yardage). Everything else stays `unexplained`. Differences that
  were investigated by hand but have no generic rule keep that label and carry the findings in an `investigation` column
  (`validate.INVESTIGATED`): a note is evidence, not a validated rule. The ERROR limit is 0.05% of comparisons
  (`max_unexplained_team_stat_share`); the first implementation measured 0.10% and the limit was not loosened to pass: the rules
  were refined until 4 of 164,076 comparisons remained (0.0024%).
* **Starters.** `qb_game.started` means "took the first dropback". The schedule file's listed starter differs in 131 team-games;
  127 are explained by dropback counts or absence, 4 are not.
* **Pregame access.** `PregameData.table()` refuses market tables and also the time-sensitive tables (`injury_report`,
  `injury_coverage`, `depth_chart`), which are reachable only through `injuries_asof` / `depth_asof`. `research_table()` reads any
  core table for research and validation and still refuses market tables.
* **Hardening found while writing tests.** `dim_game.overtime` is null for unplayed games even if the source carries a value; the
  ledger `known_at` keeps its UTC dtype. Neither changed a byte of the built tables (a full rebuild reproduces them exactly).
* **Pytest markers.** `data` (needs the locally built data) and `slow`; `pytest -m "not data"` runs everything that needs no download.
* **First validated snapshot:** `snap-55b02cb76ac5a6f5` (12 tables; embeds the validation summary and the SHA-256 of every raw file).
