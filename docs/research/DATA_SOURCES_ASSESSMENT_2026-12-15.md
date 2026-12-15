<!-- Research workstream F2 (fresh context, 2026-12-15), kept as written below the lead's note.
Lead's note:
- Checked: games.csv already carries temp, wind, roof, referee, home/away coach, stadium_id and the actual starting QBs. The starting QBs are forbidden as pregame inputs, and the weather columns are game-day observations.
- The trade counts, weekly-roster fields and the officials coverage come from the agent's downloads (scratchpad only, nothing ingested) and were not re-checked by the lead.
- Anything marked UNVERIFIED stays unverified.
- Lead's decision: no new source is ingested now.
  - The only candidates testable on 2009-2015 are derived features (travel, time zone, altitude, climatology, coaching change).
  - Their expected gain (about 0.001 log loss) is below what 1,866 games can detect. The smallest effect Phase 2 could even flag individually was about 0.002 (F9).
  - Phase 2's schedule-context group (F8) already failed.
  - Running them would add variants and optimism on a reused window for an answer that is almost certainly "no detectable effect".
  - If the owner wants that answer anyway, it is one pre-registered group, counted in the variants log.
- What is worth doing is prospective capture (design decision 10, extended by section 4B below). -->

# F2: Would additional free public NFL data improve pregame winner/margin prediction?

Verdict up front: little. Almost every candidate is a duplicate of data the project already holds (play-by-play, injuries, snaps, depth charts, schedule fields) or fails the time-stamp test for 2009-2015. The only items that can be tested now are derived from data already in the repository (travel, time zone, altitude and weather climatology, coaching change). I expect each to be worth at most a few hundredths of a log-loss point, and the project's own record (F8 context additions, F1-F10) gives little reason to expect them to pass screening. The one dataset with real new information (participation/formations) starts in 2016, so it cannot be tuned. Sampling: I downloaded small nflverse files into `/tmp/claude-0/s/645351307691/scratchpad/sources/dl/` and read column sets, seasons and counts. I did not read any outcome data beyond 2009-2015.

## 1. Already ingested (from the docs and `data/v1/raw`)

- Raw sources: `games` (nfldata games.csv, 1999-2026), `pbp` (1999-2026), `injuries` (2009-2026; `date_modified` trusted 2010-2024), `depth_charts` (2001-2026; untimed weekly until 2024, timestamped 2025+), `snap_counts` (2013-2026), `players` (static attributes only), `stats_team` (validation only).
- `games.csv` already carries referee, home/away coach, roof, surface, temp, wind, stadium, stadium_id, rest days and listed starters. The dictionary classes referee, coaches, roof, temp and wind as `at_kickoff`, so none is currently a pregame input.
- Explicitly deferred in `nflpred/data/sources.py`: participation, weekly rosters, officials, contracts.
- Failed or unproven feature groups (Phase 2 screening, tune 2009-2015, K=10, none passed): score ridge (F1, -0.0028 ll), expected-starter QB value (F9, -0.0018), EPA ratings (F2), early-down EPA, explosive rates, sack rates, turnover/penalty rates, CPOE/air yards, schedule context additions (bye, short week, primetime), and QB uncertainty. The oracle actual-starter ceiling is only -0.0033 ll. The 65% design doc (section 4) says the bottleneck is the sample. It says R&D should be judged on log loss, that the remaining gap to the market is worth about 1.4 accuracy points, and that the only plausible 1-point gain is timely QB availability, which is a timestamp problem rather than a source problem.

## 2. Summary table

| source | seasons | point-in-time timestamp? | new vs duplicate | leakage risk | expected value | testable now (2009-2015)? |
|---|---|---|---|---|---|---|
| nflverse `player_stats` (weekly) | 1999+ | no (rebuilt from pbp; post-game) | duplicate of pbp/`qb_game` | medium (re-published) | ~0 | technically yes, but no new information |
| nflverse `ngs_*` (Next Gen Stats) | 2016+ | no | partly new (tracking) | medium | low | no (starts 2016) |
| nflverse `pfr_advstats` | 2018+ | no | partly new (pressures, drops) | medium | low | no (starts 2018) |
| ESPN QBR (`espn_data/qbr_week_level`) | 2006+ | no | mostly duplicate of EPA-style QB value | high (ESPN model revised) | ~0 | formally yes, but no time stamp, so not strictly legal |
| nflverse injuries (already ingested) | 2009+ | 2010-2024 yes | already in | known issues | main source of QB availability | already in use |
| nflverse `trades` | 2002-2026 | date only, no time | new (small) | low-medium | very low | partly (date-level, conservative lag) |
| nflverse weekly rosters (`weekly_rosters/roster_weekly_YYYY`) | 2002+ | no | partly duplicate of injuries/depth | high (status looks like retroactive, no snapshot time) | low | no (untimed) |
| nflverse `pbp_participation` | 2016+ (2015 file 404) | no timestamp, but derived from game | new (formations, pressure, coverage) | post-game data | low-moderate for ratings | no (starts 2016) |
| nflverse `ftn_charting` | 2022+ | no | new | CC-BY-SA licence, post-game | low | no |
| nflverse `officials` | 2001+ (1,869 of 1,869 tune games covered) | no (actual crew; assignment time unknown) | new but `referee` already in games.csv | low-medium (substitutions) | ~0 | yes, but not point-in-time |
| Weather forecasts | none free before ~2021 | would be yes | new | low if truly archived | low for winner, higher for totals | no |
| Weather actuals (games.csv) | 1999+, 72.5% non-null in tune | no (observed at kickoff) | already in | high (game-day) | small | already in; only a stadium-climatology version is legal |
| Coaching changes | derivable from games.csv, 1999+ | week-1 coach is offseason knowledge; in-season changes weekly | derived | low (week 1), medium (mid-season) | low | yes, derived |
| Travel distance, time zone, altitude | derivable | yes (static) | derived (needs a hand-built stadium table) | none | low (0.5-1 pt of spread at best) | yes |

## 3. Source notes

**Player statistics (`player_stats`, NGS, PFR advanced, QBR).** `player_stats_player_stats_2012.csv` has 53 columns of per-player weekly totals (passing/rushing/receiving epa, yards, targets). It is an aggregation of the same play-by-play the project already reduces to `team_game` and `qb_game`, and it carries no known-at field. NGS (`ngs_passing.csv.gz` seen: seasons 2016-2026) and PFR advstats (2018-2026: drops, bad throws, pressure, blitz) are tracking/charting products. They start after the tune window, so even a genuinely new signal such as time-to-throw or pressure cannot be tuned. ESPN QBR (`espn_data/qbr_week_level.csv`, 2006-2026, columns qbr_total, pts_added, epa_total) is a QB-level EPA-style number. ESPN revises its model and the file has no timestamp, and it is largely redundant with the failed F2/F9 groups. Licence: nflverse data CC BY 4.0 (from the earlier research note; UNVERIFIED here); upstream NFL/ESPN/PFR terms govern the underlying data. Literature on whether tracking stats predict game outcomes beyond EPA and score ratings is thin; the earlier research note's 2025 tracker (UNVERIFIED) found no gain from richer team stats. Verdict: skip.

**Injuries beyond current reports.** Nothing free and bulk adds to nflverse `injuries`. The official NFL injury report is the origin; there is no bulk historical API (UNVERIFIED terms). The real gap is timing, not coverage: 2009 and 2025-26 are untimed, and 2010-2024 have source `date_modified`. The only way to improve this is prospective capture with our own first-seen ledger, which the project already runs. The actual game-day inactives list (~90 minutes before kickoff) is not allowed to define the starting QB.

**Roster transactions.** `trades.csv` (4,975 rows, 2002-2026): 402 trades in 2009-2015, of which about 1,119 player rows and about 77 QB rows; the rest are pick swaps. Fields are `trade_date` (a date only), gave/received teams and PFR player ids. The date is reliable, public and a hard event. Pregame value would be limited to the handful of QB or elite-player moves per season, and the project's QB model already moves with depth charts and ratings. Signings and releases are not in a free bulk timed file. Weekly rosters (`weekly_rosters/roster_weekly_2012.csv`, 31,431 rows for 2012; status ACT/RES/CUT/TRC/TRD/DEV/RSN) have `week` but no snapshot time; the file appears to reflect retroactively assigned status, so it cannot be treated as known at the cutoff. Contracts (`historical_contracts`) returned 404 at the guessed URL, UNVERIFIED. OverTheCap is blocked by the proxy and has no free bulk licence (UNVERIFIED). Verdict: trades are a tiny, clean feature with expected value about zero; skip for now.

**Participation and snaps.** Snap counts are already ingested (2013+) and already identify who played. nflverse `pbp_participation` (2016+, 20 columns: formation, personnel, defenders in box, pass rushers, pressure, route, man/zone, coverage) is genuinely new information but starts at 2016 and is post-game, so it enters only as team ratings built from prior games. It cannot be tuned in 2009-2015. Roster-level "who is actually in the lineup" is better answered by the existing snap counts. Literature on formation/coverage tendencies predicting results beyond EPA: UNVERIFIED.

**Weather.** `games.csv` already has `temp` and `wind` (non-null for 72.5% of 2009-2015 games; dome games are null) and `roof`. These are observed at kickoff, so they are game-day actuals and correctly excluded from pregame use. The legal alternatives are (a) a stadium and month climatology computed from prior games' observed weather (testable now, derived), or (b) a true archived forecast. The only free archive I could identify is Open-Meteo's historical forecast API, reportedly available from 2021 only (secondary listing; UNVERIFIED), and its host is blocked from this container. NOAA and archived NWS forecasts at the right granularity are not available. So (b) cannot be tested on 2009-2015 and could only be captured prospectively from 2027. Effect size: wind of about 20 mph or more reduces QB production (a data-science analysis found via search; the weather-versus-margin evidence I found is thin), and published weather work I could see only by title (Borghesi, weather biases in totals and home-weather-advantage markets) points to totals and to home teams used to the climate. Winner/margin gain is likely very small. Prospective forecast capture would matter mostly if the project later models totals.

**Coaching changes.** Derived from `home_coach`/`away_coach`, which are in `games.csv` but classed `at_kickoff`. In regular seasons 2009-2015 there are 51 first-games-under-a-new-coach team-games (39 in week 1, 12 in season). A week-1 coach is known in the offseason, so "new head coach this season" is legal; in-season changes (interim coaches) are usually announced days earlier, but there is no timestamp, so only a lagged version (change visible after the first game) is strictly safe. Coordinator changes are not in any free nflverse file. Expected value is low: 51 events is far too few to detect an effect, and the research literature on coaching-change effects is UNVERIFIED. Could serve as an uncertainty or regression-to-mean flag, never as a standalone feature.

**Officials.** `officials.csv` covers 2001-2026 (all 1,869 tune games), with position, name and id. The referee name is already in `games.csv`. Assignments are announced during the week, but the file records the crew that actually worked, with no announcement time, so historical use would be retroactive. Referee effects on home advantage or penalties are small and unstable (UNVERIFIED evidence). Skip.

**Travel, time zone, altitude (derived).** The stadium id is in `games.csv`; a static table of coordinates, time zone and elevation for roughly 40 venues is hand-built, needs no new dependency and carries no timing issue. 538 used a travel-distance home field in place of a flat one (about 25 Elo points for a bye); ESPN FPI quotes about 0.5 points for extreme travel (both from the earlier research note). A 2012 study of 1981-2004 data found time-zone crossings raise the home team's win probability for eastward-travelling visitors, increasing with distance, while a 2015-2025 study controlling for FPI found limited, statistically insignificant travel effects (search summaries; not read in full). F8 already tested bye and short week and failed screening. This is the only cheap candidate worth one pre-declared test, with the expectation that it fails like F8.

## 4. Ranked recommendation

**A. Worth one pre-registered test on 2009-2015 now (all derived, no new downloads required beyond a static stadium table):**
1. Travel distance, time-zone difference and kickoff-local-time effects, plus altitude flag (Denver), as a single small group with strong shrinkage. Expected gain at most about 0.001 log loss; plausible to fail screening.
2. Stadium and month climatology (mean prior temp and wind at the venue, dome indicator) as a point-in-time replacement for observed weather; mainly useful for margin and totals, and expected near zero for winner.
3. Optional: "new head coach this season" flag. Report only if sample size permits; with 39 week-1 events, treat as exploratory and do not include it in the family unless the K correction is paid.
Each added group raises the screening family K; adding more than one or two erodes power for the groups that matter.

**B. Capture prospectively from 2027, judged only after registration:**
- Archived weather forecasts issued before the cutoff (and the forecast issue time), if a free archive is reachable; only useful with timestamps from our own first-seen ledger.
- Our own first-seen ledgers for trades, weekly roster status, official crew assignments (announcement time), and participation/NGS/PFR data (these data only exist from 2016-2018, so they can be judged only from 2027).
- The existing injury and depth-chart capture is already the highest-value item and should stay the priority.

**C. Skip:**
- `player_stats` (duplicate of pbp), QBR (revised, untimed, duplicate of QB value), weekly rosters (untimed, retroactive status), officials (no assignment time, tiny effect), contracts (no free verified source), FTN charting (starts 2022, CC-BY-SA, post-game), Pro Football Reference scraping (terms, blocked), OverTheCap (blocked, UNVERIFIED terms).

**Honest conclusion:** the evidence says the remaining gap to the market is worth about +1.4 accuracy points and most of it is QB and injury knowledge that arrives late and that no free source dates better than what the project already has. Additional public data sources will not close it. Resources are better spent on prospective timestamp capture and on the registered 2027 evaluation.

## 5. What I could not verify

Licence details beyond the nflverse README quoted in the earlier research note; the Open-Meteo historical-forecast start year (2021 per a secondary listing); effect sizes for officials, coaching changes and weather on margin; contracts and espn_data file names other than `qbr_week_level.csv`; whether the roster file's weekly status is snapshotted or retroactive (no timestamp is present either way). Hosts blocked from this container: Open-Meteo, PFR, OverTheCap, NOAA, ESPN.
