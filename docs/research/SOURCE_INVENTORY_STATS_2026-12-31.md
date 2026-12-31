# Statistics sources: inventory and verdicts (2026-12-31)

Companion to `COVERAGE_2026-12-31.md`, which has the per-season counts. No results analysis was done.

**How sure the claims are.** File facts come from downloads and commands run on 2026-12-31. GitHub and PyPI pages were opened. Other web sites could **not** be opened from this session (sports-reference.com, nfl.com, disneytermsofuse.com and teamrankings.com failed to resolve; no further hosts were tried). Statements marked **(excerpt)** come from web-search summaries of a page that was not opened. Check them before relying on them. Allowing those hosts in the network settings would let someone read the terms properly.

## Findings that should change what we build

1. **Do not add a new paid or scraped source now.** nflverse already carries what we need cheaply. NFL, ESPN, PFR and PFF either restrict automated use or have no public API (details below).
2. **No late-starting source can be validated as a model input.** A source starting 2016 or later has zero overlap with the 2009-2015 tune window. 2016-2023 is protected and 2024-2025 is contaminated. `PHASE2_PLAN.md` section 8 says about 1,800 games resolve only about 0.006 log loss. At 285 games a season that is about six new seasons (my estimate).
3. **Some ideas are already half built and never tested.** `nflpred/features/ratings.py` has recipes for pass and rush **success rate** and for EPA in **competitive situations** (win probability 0.05-0.95). `team_game` also holds early-down success sums. A search of `nflpred`, `config`, `docs` and `experiments` found no feature group that uses them.
4. **Charted pressure was not what we tested.** Round 4 "pressure" was sacks plus QB hits. `qb_hit` is effectively empty in 2003 (1 row) and filled by 2006. Charted pressure starts 2016 (participation: `was_pressure` on 38-39% of rows in 2016-2018) or 2018 (PFR).
5. **Participation data changed provider in 2023**, and is released only after the postseason. Do not splice 2016-2022 with 2023+, and do not plan on it live.
6. **We cannot reconstruct what any upstream source said in the past.** Files are replaced under the same name. Our first-seen ledger and `_superseded/` folder are the only history. Keep capturing.

## Sources

| source | quality and coverage | updates | access, cost, limits | licence and automated use | time stamps / past snapshots | verdict |
|---|---|---|---|---|---|---|
| **nflverse-data** | Best free option. Play-by-play 1999+; other sets start later (see coverage) | pbp nightly; rosters, depth, injuries daily; NGS nightly; PFR and FTN several times a day ([schedule](https://raw.githubusercontent.com/nflverse/nflreadr/main/vignettes/articles/nflverse_data_schedule.Rmd)) | GitHub release files, free, no key. A rate limit for asset downloads was not verified | "Broadly" CC-BY 4.0; FTN data CC-BY-SA 4.0 ([nflreadpy README](https://github.com/nflverse/nflreadpy)). Built for automated download. This does not by itself clear the upstream owners' terms | Upload time only; overwritten. No snapshots | **Use** (in use) |
| **nflfastR** | R package that builds the play-by-play and its EP, WP and CP models; 1999+ | with nflverse | free; we use its output files | code MIT ([repo](https://github.com/nflverse/nflfastR)) | models are retrofitted to old seasons (`docs/EPA_MEASUREMENT.md`) | **Use output** |
| **nflreadr / nflreadpy** | R loader and Python port; same data | n/a | free. nflreadpy 0.2.1, Python 3.10+, needs polars ([PyPI](https://pypi.org/project/nflreadpy/)). Its README says it was mostly written by Claude, "use at your own risk" | MIT | adds nothing on snapshots | **Skip**: direct downloads with hashes are better for us |
| **NFL official stats (NFL.com)** | Origin of box scores and injury reports | live | no public API found (excerpt) | terms [page](https://www.nfl.com/legal/terms/) not reachable; automated-use clause **not verified** | not verified | **Do not scrape** until terms are read |
| **ESPN** (QBR, win rates) | QBR 2006+ via nflverse. Pass and run block win rates are web articles only | weekly | no documented public API (not verified) | Disney terms cover ESPN; they mention AI and machine-learning use; the exact restriction is not verified (excerpt, [terms](https://disneytermsofuse.com/english/)). Exact bot wording not verified | none | **Skip.** QBR duplicates QB EPA |
| **Pro Football Reference** | Good box scores, advanced stats 2018+ | several times a day in season | no API; paid licensing for commercial use | Says not to build tools from scraped data or train generative AI on it without permission ([data use](https://www.sports-reference.com/data_use.html), excerpt). Old policy blocked over 20 requests a minute ([bot page](https://www.sports-reference.com/bot-traffic.html), excerpt; current number not verified) | none | **Never scrape.** Use only what nflverse republishes, and note the upstream terms |
| **TeamRankings** | Team stats and ratings; history depth not verified | daily (not verified) | no public API (excerpt, third-party claim) | terms not found. **Not verified** | not verified | **Skip.** Derivable from our data |
| **NFL Next Gen Stats** | Tracking-based player summaries 2016+; qualifying players only | nightly via nflverse | free via nflverse | NFL data; terms not verified | none | **Capture going forward** |
| **Sports Info Solutions** | Charting; partner to teams; coverage years not verified | not verified | commercial; price not found | not verified | not verified | **Skip** |
| **FTN** | Charting 2022+; participation 2023+ | charted within 48 hours ([source](https://raw.githubusercontent.com/nflverse/nflreadr/main/R/load_ftn_charting.R)) | free subset via nflverse; paid API from FTN, price not found (excerpt) | CC-BY-SA 4.0, credit "FTN Data via nflverse". Participation up to 2022 is also CC-BY-SA, credited to "NFL NextGenStats via nflverse" ([source](https://raw.githubusercontent.com/nflverse/nflreadr/main/R/load_participation.R)) | a `date_pulled` column, but the 2022 file shows 2026-12-17, so it is not the first-seen time | **Capture only**; mind share-alike if republished |
| **PFF** | Grades, pressure, line win data | weekly | paid | Personal, non-commercial; bans scrapers and data mining ([terms](https://pff.com/terms), excerpt) | not verified | **Skip** |
| **Kaggle** | Mostly rehosts (scores and lines, e.g. "spreadspoke"); Big Data Bowl tracking samples | irregular | free with account | per dataset; licences not verified | upload time only | **Skip** |
| **Hugging Face** | A Hub search for "nfl" returned mostly odds files and recent player-stat uploads, several gated | irregular | free or gated | not checked per dataset | upload time only | **Skip** |

## What is published about stability and prediction

"Stable" means a statistic repeats. "Predictive" means it forecasts later results. They are different claims. I found **no rigorous out-of-sample study** of most of these. All rows are blog or vendor work, read as excerpts.

| statistic | published claim | first season | buildable from our data? | already tried here |
|---|---|---|---|---|
| Early-down success | Sharp's own "Positive%", team rank one year to the next: r² 0.14, against 0.10 for third down; third down nevertheless had more impact on winning ([Sharp](https://www.sharpfootballanalysis.com/analysis/how-crucial-is-success-on-third-down)) | 1999 | yes | F3 tested early-down **EPA** only (not demonstrated). Early-down success: **no experiment found** |
| Success rate vs EPA | rushing: 0.39 vs 0.30 year to year, 2002-2013 ([Football Perspective](https://footballperspective.com/rushing-epa-and-yards-per-carry)). This is rushing only | 1999 | yes | success-rate rating recipes exist, **no experiment found** |
| Passing EPA vs success rate (**predictive**) | one analysis: passing EPA predicts later results better than success rate; r about 0.42 with future point differential at six games (search excerpt; source page not identified) | 1999 | yes | F2 pass EPA: not demonstrated |
| Explosive plays vs EPA | 0.39 vs 0.43 ([PFF](https://pff.com/news/nfl-explosive-plays-and-re-thinking-offensive-success)) | 1999 | yes | F4: not demonstrated |
| Offence vs defence efficiency | offence is more predictive ([nfelo](https://nfeloapp.com/nfl-power-ratings/nfl-epa-tiers), no figure) | 1999 | yes | ratings are split by side; unequal weights not tested as such (not verified) |
| Turnover luck, down-weighting | recovered fumbles down-weighted; vendor says it beats point differential ([nfelo WEPA](https://www.nfeloapp.com/analysis/weighted-EPA-methodology-and-performance/)) | 1999 | yes | turnover rates (F6) and `luck_margin`: not adopted |
| Penalties | stability and predictive power studied ([Open Source Football](https://opensourcefootball.com/posts/2021-01-21-exploring-stability-and-predictive-power-of-penalties-in-the-nfl/)); no figure read | 1999 | yes | F6 |
| Pressure rate vs sack rate | players: 0.72 vs 0.51 year to year ([PFF](https://pff.com/news/nfl-true-pass-rushing-snaps-importance-player-evaluation)). Within season: 0.43 vs 0.09 ([ESPN](https://africa.espn.com/nfl/insider/story/_/id/27530115/busting-biggest-nfl-myths-2019-stop-looking-only-sack-totals)) | 2016/2018 charted; proxy about 2006 | proxy only | F5 sack rate; Round 4 sack-or-hit: neither adopted |
| Line win rates | defined as holding or beating a block within 2.5 s ([ESPN](https://global.espn.com/nfl/story/_/id/24892208/creating-better-nfl-pass-blocking-pass-rushing-stats-analytics-explainer-faq-how-work)). **No team-level stability figure found** | 2017 (excerpt) | **no** | no |
| Time to throw, route; man/zone and coverage | no result study found | 2016; man/zone and coverage 2018 (empty in 2016-2017) | no (needs participation or NGS) | no |
| CPOE | used by many models | 2006 | yes | F7: not demonstrated |
| Third/fourth down, red zone, special teams | no stability figure found | 1999 | yes | Round 4: not adopted |

**Bottom line:** the best published support I found is for passing efficiency (EPA) as a predictor, and for pressure or win rates being more repeatable than sacks for players. None of it is a rigorous out-of-sample test. The passing-EPA claim also argues against expecting much from success-rate ratings.

### Buildable now but not found in any experiment

| idea | inputs on disk | note |
|---|---|---|
| success-rate ratings | `team_game` success sums, 1999+ | cheapest |
| early-down success ratings | `*_early_success_sum`, 1999+ | cheap |
| competitive-situation EPA ratings | `off_*_comp_*`, `def_*_comp_*` | depends on the model-based win probability |
| pass rate over expected | pbp `xpass`, `pass_oe` (filled on run/pass plays in 2003, 2006, 2009, 2015, 2026 samples for `xpass`) | a tendency, not a quality measure |
| series success, starting field position, no-huddle pace | pbp `series_success`, `drive_start_yard_line`, `no_huddle` | filled in the same samples |
| offensive-line continuity | snap counts 2013+ | only three tune seasons; too few |

All would be new variants on a window already used 160 times (`RESULTS_ROUND4_5`). The stopping rule there says the search on 2009-2015 is over. So treat these as **candidates to register for prospective judging**, not as things to try now. Expected gain is small (my judgement, from the F1-F10 and Round 4 nulls).

## Sources that start too late

| source | starts | games on disk or upstream, to 2025 | why it cannot be validated now |
|---|---|---|---|
| NGS, participation | 2016 | ten seasons | no tune overlap; 2016-2023 protected. Participation is also post-season only from 2023 |
| PFR advanced | 2018 | eight seasons | same |
| FTN charting | 2022 | four seasons | same; share-alike licence |
| Timestamped depth charts | 2025 | two seasons | 2025 contaminated; 2026 informational only |
| QBR (2006), weekly rosters (2002), officials (2001) | early enough | near full in 2009-2015 (QBR 518-534 of 534 team-games; officials 94 of 259 games in 2001) | **not late**, but untimed, so not point-in-time safe |

## New, wrong or missing in the earlier assessment (2026-12-15)

- **New:** contracts exist. The file is `contracts/historical_contracts.csv.gz` (the earlier guess returned 404). It is keyed by signing year, comes from OverTheCap, and has no snapshot time.
- **New:** NGS, PFR and QBR have upstream files through week 16 of 2026; `stats_player` and weekly rosters too.
- **New:** `pbp_participation` has 2016-2025 files and none for 2026. From 2023 its columns and fill rates differ (`was_pressure` is non-null on 38% of rows in 2022 and 100% in 2025, possibly because non-dropbacks are now filled; a definition change is not verified).
- **Updated:** PFR advanced stats are available weekly by season (`advstats_week_<type>_<season>.csv`), 2018-2026.
- **Still holds:** none of these sources closes the known gap, which is timely quarterback and injury news.

## Not verified

Terms of use for NFL.com, ESPN/Disney, PFR, TeamRankings, PFF (all excerpt only or not found); prices for SIS, FTN, PFF; GitHub download limits; licences of individual Kaggle and Hugging Face datasets; every published correlation above (pages not opened).
