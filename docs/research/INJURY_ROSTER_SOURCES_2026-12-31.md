# Player, injury and roster sources (research, 2026-12-31)

All checks were run on 2026-12-31 UTC. Week 17 starts Thursday 12-31 (BAL at CIN, 20:15 ET). No 2016-2023 result or accuracy was read.

## Findings that should change what we build (ranked)

1. **We are fetching too rarely.** `injuries_2026.csv` was downloaded here on 12-09, 12-10 and 12-23 only (`_ingest_log.jsonl`), while upstream was updated 12-30. The first-seen ledger has two observation times for 838 rows. A scheduled fetch is the biggest and cheapest gain. Our fetch time is then a valid "known by" time.
2. **Time-stamped injury history exists for this season.** [sportsdataverse-data](https://github.com/sportsdataverse/sportsdataverse-data) publishes daily ESPN injury and depth-chart snapshots from 2026-09-08. The [earlier assessment](DATA_SOURCES_ASSESSMENT_2026-12-15.md) ("nothing free and bulk adds to nflverse injuries") missed this.
3. **nflverse keeps weekly dated copies** in [nflverse-data-archives](https://github.com/nflverse/nflverse-data-archives): `archive-YYYY-MM-DD/injuries_2026.rds`, Thursdays.
4. **2025 injury times cannot be rebuilt from nflverse.** The 2025 file was not there during the 2025 season: none of the 22 dated archives from 2025-09-04 to 2026-01-29 has it. The maintainer announced it on [2026-12-22](https://github.com/nflverse/nflreadpy/issues/17). Per-row times will not return ([issue 100, closed "not planned"](https://github.com/nflverse/nflverse-rosters/issues/100)).
5. **A blank `report_status` has two meanings.** Before the final report it is "not decided". After it, the player is cleared. The code must use time to tell them apart.
6. **Roster `status` is usable if we snapshot it.** Week-17 rows exist before the games. This corrects the assessment's "retroactive, cannot be used". Past gameday inactives are recorded from 2002 (`I01` to 2015, `INA` from 2019); in 2026 week 17, `I01` rows are last week's leftovers.
7. **Questionable players play about 65% of the time, Doubtful about 0%** (our snap counts, 2024-2026).

## A. Sources for status, practice and inactives

| source | has | time stamp | updates | terms and access | cost |
|---|---|---|---|---|---|
| nflverse `injuries` | official game status and practice participation; no inactives | none per row; file-level `timestamp.json` | seen 12:01 ET; the daily workflow is started by an external cron | [CC BY 4.0](https://github.com/nflverse/nflverse-data); automated download is the intended use | free |
| nflverse `weekly_rosters` | roster status (reserve, practice squad, past inactives) | file-level only | seen 12:03 ET | as above | free |
| nflverse `depth_charts` | ESPN depth order | `dt` per snapshot | about 02:00 and 12:00 ET | as above | free |
| sportsdataverse `espn_nfl_injuries`, `espn_nfl_depthcharts` | ESPN status; no practice field; depth order | `as_of_date` (date only); injuries have per-item `injury_date`; depth has `espn_timestamp` | one a day, about 01:15 ET | repository says [CC BY 4.0](https://github.com/sportsdataverse/sportsdataverse-data); ESPN's own terms still apply to the content | free |
| ESPN JSON endpoints, direct | status, depth, game inactives (not verified) | item date | live | Disney terms reportedly forbid automated access (second-hand; **not verified**). Undocumented | free |
| [Sleeper API](https://docs.sleeper.com/) | `injury_status`, `practice_participation`, depth order | `news_updated` (field seen in docs search) | live; ask once a day for the player file (second-hand) | keyless and documented; terms on reuse **not found** | free |
| NFL.com injury pages | official report | no per-player time seen (not verified) | live | [terms](https://www.nfl.com/legal/terms/) forbid systematic retrieval to build a database without written consent. **Do not scrape** | free to read |

robots.txt files and team-site terms were **not checked**. A Yahoo snapshot file also exists in sportsdataverse, from 12-16 only.

**ESPN snapshot quality** (file read 12-31):
- 87,202 rows, 32 teams every day.
- Exactly **25 entries per team** in the latest snapshot, so the list looks capped. A player who is not listed is not thereby healthy.
- Missing days: 10-05, 11-23, 11-30, 12-07, 12-09.
- Week 16, Sunday 01:00 ET snapshot (12-27) against nflverse final statuses:

| nflverse | ESPN Out | ESPN IR | Doubtful | Questionable | Active | not listed |
|---|---|---|---|---|---|---|
| Out (90) | 69 | 18 | 0 | 0 | 0 | 3 |
| Doubtful (3) | 1 | 0 | 2 | 0 | 0 | 0 |
| Questionable (60) | 7 | 5 | 0 | 34 | 11 | 3 |

This compares all teams at one moment, including Thursday, Friday and Saturday games already played. Before Friday, ESPN's status is not the official game status (12-24: 46 eventual Outs showed Questionable). Use it as a cross-check and for late news, not as the official designation.

**Recommendation:** primary source is nflverse `injuries`, fetched twice a day. Add the two ESPN snapshot files as a second view. Ask the owner before calling ESPN, Sleeper or NFL.com directly.

**Gap that remains:** game-day inactives. No free file with a clear licence was found that has them before kickoff.

## B. nflverse weekly rosters and the week-17 injury file

| seasons | practice squad (DEV) | how past gameday inactives are recorded |
|---|---|---|
| 2002-2005 | none | abbreviation `I01` (status still ACT), about 7-8 per team-week |
| 2006-2015 | a few (under 300 rows a year) | `I01`, about 7-8 per team-week |
| 2016-2018 | full from 2017 (about 5,000 rows) | **not usable**: `I01` nearly gone (31-185 rows a season) |
| 2019-2026 | full | `status` INA (about 3,000-3,600 rows a year) |

- `I01` rows with a snap that week: 0.000 in 2013, 2014 and 2015 (about 4,250 rows each). Snap data starts in 2013, so 2002-2012 rests on the same row counts.
- So the 2009-2015 tuning window does record who was inactive. There is no time stamp, so it is not a pregame input.
- `status_description_abbr` is complete up to 2015 and from 2021, and patchy 2016-2020.

- [Official dictionary](https://github.com/nflverse/nflreadr/blob/main/data-raw/dictionary_roster_status.csv): ACT active; DEV practice squad; RES reserve list; INA "under contract but not on the active roster, inactive"; CUT; EXE commissioner exempt; RET retired; SUS suspended; PUP physically unable to perform.
- The dictionary does **not** define the abbreviations. From the 2025 cross-tab (inferred): A01 goes with ACT/INA, R01/R04/R48 with RES, P01/P06/P07 with DEV, W03 with CUT.
- INA matches gameday inactive: 0 of 3,611 (2024), 0 of 3,593 (2025) and 0 of 2,798 (2026 weeks 1-15) took a snap.
- **Week 17 rows** (1,689 ACT, 367 RES, 545 DEV, no INA) exist before the games. 185 rows carry `I01`, all ACT; 184 of them were INA in week 16. Do not read `I01` as "inactive this week".
- When INA is written after a game is **not verified**.

`injuries_2026.csv`, week 17 (file of 12-30 12:01 ET): 70 rows for BAL, CIN, KC, JAX, LAC, WAS. Practice status: 24 did not practice, 21 limited, 25 full. **No `report_status` yet.** BAL and CIN designations were due Wednesday 16:00 ET, after this file was built. There is no `date_modified` column. Columns for practice: `practice_status`, `practice_primary_injury`, `practice_secondary_injury`. The file holds one row per player per week, so daily history is overwritten.

## C. Rebuilding "what was known when"

| data | 2025 | 2026 |
|---|---|---|
| Depth charts | **yes**: `dt` snapshots, 221 from 2025-08-03 to 2026-03-14 | yes: `dt`, twice a day |
| Weekly rosters | weekly archive copies (seen 10-02, 12-25, 01-29) | weekly archives (not each date tested) |
| Injuries | **no** (finding 4) | 17 archives from 09-10 to 12-24; daily ESPN from 09-08 |

- Release assets on nflverse-data are replaced in place (`--clobber` in [upload_utils.R](https://github.com/nflverse/nflverse-data/blob/main/R/upload_utils.R)). Old versions exist only in the archives repository.
- The archive is scheduled Thursdays ([workflow](https://github.com/nflverse/nflverse-data/blob/main/.github/workflows/run_archive.yaml)), but some tags are other days (11-28, 12-04, 12-11). Use each asset's `Last-Modified` header as its "known by" time (12-24 injuries file: 20:40 UTC). Releases hold `.rds` files; `pyreadr` reads them.
- No repository with 2025 in-season injury snapshots was found (two web searches; not exhaustive).
- If a 2025 test is needed, the only option is an **assumed** time: final status known at the policy deadline plus a margin. Label it as assumed. It ignores later downgrades.

## D. Announced quarterback starters

- No league rule requiring a team to name its starter was found (web search; rulebook not checked).
- No free structured file of announcements with times was found.
- Best free proxies, in order:
  1. game status of the QB1 (official);
  2. nflverse depth chart `dt` (the project's check: QB1 matched 91.6% over 956 games);
  3. ESPN snapshot and its news comment with `injury_date`;
  4. a hand-entered observation with source link and time, using the existing `starter_report` kind.
- `home_qb_id`/`away_qb_id` in `games.csv` describe who started. Keep them out of pregame inputs.

## E. Mapping to five states

Map onto `INJURY_STATES` in `nflpred/observations/schema.py`. "Final observed" for a team-week means: our fetch of a file built after the team's deadline, with rows for that team and week. Take the first rule that applies.

| # | condition (latest observation before the cutoff) | state | schema value |
|---|---|---|---|
| 1 | official inactive list names the player | confirmed unavailable | OUT |
| 2 | current-week roster RES, PUP, SUS, EXE, RET, CUT | confirmed unavailable | OUT |
| 2b | on the practice squad (DEV) and not elevated | confirmed unavailable, shown as "practice squad" (not an injury) | OUT |
| 3 | `report_status` Out | confirmed unavailable | OUT |
| 4 | `report_status` Doubtful | likely unavailable | DOUBTFUL |
| 5 | `report_status` Questionable | questionable | QUESTIONABLE |
| 6 | final observed, status blank | expected to play | HEALTHY, marked as derived |
| 7 | final observed, on ACT roster, not listed | expected to play | **proposed contract change**, see below |
| 8 | final **not** observed, listed with practice rows | unknown; show "did not practise / limited / full" | UNKNOWN |
| 9 | no team report, stale file, or failed fetch | unknown | UNKNOWN |

- `schema.py` says HEALTHY "must be stated explicitly" and no observation means UNKNOWN. Rule 7 breaks that. Keep such players UNKNOWN in storage and derive an "expected to play" display state, or change the contract on purpose. Rule 6 is a listed row, so it is explicit enough.
- A later ESPN downgrade after the final report should raise a flag, not silently change the official state.
- "Not injury related - resting player" is not an injury signal.
- `Note` and blank or `"\n    "` values are not statuses.
- A game-day elevation can lift rule 2b.
- Never carry last week's state forward, except reserve-list roster status.
- Suggested staleness limit (my estimate): 30 hours in season.
- `forward.py` today shows only listed players and marks `final_status` if any row has a status. Rules 6-9 need the deadline test as well.

**Play rates** (our computation: share of listed players with at least one snap; unmatched ids count as not played):

| status | 2024 | 2025 | 2026 wk 1-15 |
|---|---|---|---|
| Questionable | 65.5% (n=1,513) | 65.2% (n=1,283) | 65.8% (n=1,056) |
| Doubtful | 0.0% (n=194) | 0.0% (n=120) | 1.3% (n=76) |
| Out | 0.1% | 0.0% | 0.0% |
| listed, no status | 94.4% | 93.9% | 94.5% |

- Questionable by last practice (2024-26 pooled): full 72% (n=1,028), limited 66% (n=2,212), did not practise 54% (n=553).
- Questionable **quarterbacks**: 30% (n=105). Do not use the all-player rate for them. This figure may include healthy backups who never get a snap.
- Published, from web-search summaries only (pages not opened): a 2023 [Footballguys](https://www.footballguys.com/article/2023-footballguys-injury-report) study of QB, RB, WR and TE found 71.5% of Questionable played and 95.1% of Doubtful did not.

## F. Refresh schedule (US Eastern)

Deadlines, from the NFL's [2026-27 important dates](https://www.nfl.com/news/2026-27-national-football-league-important-dates) (read through a search summary): practice reports by 16:00 on practice days. Game status by 16:00 on: Friday for Sunday games; Saturday for Monday games; Wednesday for Thursday games; Thursday for Friday and Saturday games; Tuesday for Wednesday games. Later changes must be filed. Inactives come about 90 minutes before kickoff (the project's cutoff; rule text **not verified**).

**When nflverse refreshes.** From the `dt` stamps in `depth_charts_2026.csv`, 11-01 to 12-30 (same daily workflow as injuries): one run at about 02:00-04:00 ET and one at about 12:00-13:00 ET, every day. Extra runs between 08:00 and 11:00 are occasional. So a 16:00 report appears at about **02:00 the next day**. A 17:00 fetch gets nothing new from nflverse.

| fetch (ET) | what becomes visible |
|---|---|
| Daily 05:00 | yesterday's 16:00 reports |
| Daily 14:00 | midday roster and depth changes |
| Tuesday 05:00 | weekend roster moves; early forecast |
| Thursday 05:00 | Wednesday's Thursday-game statuses |
| Friday 05:00 | Friday/Saturday-game statuses |
| Saturday 05:00 | Sunday-game statuses |
| Sunday 05:00 | Monday-game statuses; Saturday downgrades |
| Sunday 11:30, 14:55, 18:50; Monday 18:45 | last check before each window (cutoff is kickoff −90) |

- Every 16:00 status is visible before its game's cutoff, except changes filed late on game day.
- The Sunday ESPN snapshot is about 01:15 ET, so it misses Sunday-morning news.
- Check `timestamp.json` on each fetch and keep the raw file with its time. That creates the 2027 point-in-time record.

## Not verified

- ESPN and Sleeper terms; ESPN endpoint contents.
- Whether the 25-per-team cap comes from ESPN or the snapshot script.
- When `INA` is written.
- The GitHub file list pages for the archive releases returned 403, so assets were tested by download URL.
