> **Agent output, 2026-12-30.** Written by a Sonnet research agent for the lead; lightly trusted: items marked [web:...] or [S] rest on search summaries, not on opened pages. The lead's use of it is in RESULTS_ROUND4_5_2026-12-30.md.

# R4: competing models and data sources (2026-12-30)

Tags: [F] page fetched this round (GitHub only; a small model extracted the text, so not a full read) · [S] search summary/snippet only · [N] earlier notes (docs/research).
No source was read in full. All seven non-GitHub hosts tried failed DNS (nfeloapp.com, thepredictiontracker.com, arxiv.org, myweb.ecu.edu, fivethirtyeight.com, open-meteo.com, brendanwhit.github.io). No per-game archive was opened, nothing was computed on 2016-2025.
Accuracy figures from different season ranges are NOT comparable. "Mkt" = market favourite on the same games. "Ind" = who measured it.

## 0. Read first
- No source found shows a market-free, expected-starter model beating the closing line on winners. Nothing here justifies expecting a detectable gain over B0.
- Status: docs/research/PREREG_ROUND4_2026-12-30.md (in the working tree) says the owner's 2026-12-30 mission reopens 2009-2015 only and registers 30 variants (form windows, travel, coaching, Kalman, clean-margin, boosting, forests, ensembles, training windows). I did not read any round-4 result.
- Two corrections to the earlier notes: (a) NOAA NDFD forecast archive appears to reach back to 2004 (data note said NOAA not available); (b) nfelo's site figure now appears as 66.83%, not 66.60% [S].

## 1. Model comparison
| Model | Strength / recency / QB-injury / HFA / combine | Market input? | QB: actual or expected | Accuracy (measured by) | Validation | Source |
|---|---|---|---|---|---|---|
| nfelo | 538-style Elo + EPA/grade blend; preseason priors use win totals; | YES (regresses to line; win totals) [N] | not established | 66.83% since 2009, +0.03 pts vs close (self) [S]; was 66.60%, -0.16 [N]. 2024 "most accurate" on PredictionTracker claim [N] | own backtest; constants fit on the same history [N] | https://www.nfeloapp.com/games/nfl-model-performance/ |
| nfeloqb | QB VALUE (538's metric), career-average reversion, draft-based starts | none mentioned | not stated | none published | none shown | https://github.com/greerreNFL/nfeloqb [F] |
| 538 Elo | Elo K=20, HFA=65, 1/3 reversion (now verified in code; stats memo had K and reversion UNVERIFIED), multiplier ln(pd+1)*2.2/(d*0.001+2.2) | no (public code) | n/a (team Elo) | no SU % found | — | https://raw.githubusercontent.com/fivethirtyeight/nfl-elo-game/master/forecast.py [F] |
| 538 QB-Elo | Elo + rolling QB rating; playoff Elo diff x1.2 | not found | expected/announced, unverified | Brier 0.219 vs old 0.224, 2019 regular season; playoffs 0.272 vs 0.261 (self) | one season | https://fivethirtyeight.com/features/how-our-new-nfl-model-did-this-season [S]; .../who-are-the-favorites-in-the-2019-nfl-season [S] |
| ESPN FPI | EPA-based efficiency, rest, QB; 20,000 season sims (stated on the college page) | preseason priors, not verified | QB considered | debut season 63% SU, "comparable" to line (ESPN, self) [N]; no multi-season SU found | — | https://www.espn.com/college-football/fpi/_/season/2025 [S]; https://www.espn.com/blog/statsinfo/post/_/id/123048/a-guide-to-nfl-fpi [S] |
| FPI vs 538 (Robbins, academic) | independent comparison | — | — | QB-Elo "as well or better than betting odds" in first two years; no figures retrieved | unknown | https://myweb.ecu.edu/robbinst/PDFs/Betting%20on%20FPI%20-%20DSI.pdf [S] |
| TeamRankings | results, locations, opponent strength; preseason prior; no injury adjustment | not stated | none | no SU figure found | — | https://www.teamrankings.com/nfl/rankings/ [S] |
| SportsLine | 10,000 simulations per game; inputs undisclosed | unknown | unknown | only advertised top-pick streaks (not SU accuracy) | none | https://www.cbssports.com/nfl/news/2024-week-10-nfl-score-predictions-game-picks-odds-model-gives-out-exact-scores-from-10000-simulations [S] |
| Massey | least squares on score, venue, date; margin used; stated aim is rating past results | no | none | no SU figure | — | https://www.masseyratings.com/theory/ls.htm [S] |
| Sagarin | caps margin (general description); recency unknown | unknown | unknown | not found | — | https://en.wikipedia.com/wiki/Power_ranking [S] |
| PredictionTracker board | scoreboard of many systems | mixed | mixed | 2026 to 11-10: updated line 0.68657 SU, "computer adjusted line" 0.67910 (independent) | prospective | https://www.thepredictiontracker.com/nflresults.php [S] |
| Glickman & Stern 1998 | state space, AR(1) team strength, MCMC, 1988-93 | no | none | beat line on last 110 games of 1993 (authors); no SU % | tiny holdout | https://data.zhenzhi.com/details/1/910771823 [S] |
| Boulier & Stekler 2003 | NYT power scores, 1994-2000, 1212 obs | no | none | power scores 61% vs market 66%, no better than always-home (GWU review) | out-of-sample style | https://econpapers.repec.org/RePEc:eee:intfor:v:19:y:2003:i:2:p:257-270 [S]; https://www2.gwu.edu/~forcpgm/2007-001.pdf or .../Sports_paper_GW1.pdf [S] |
| Song, Boulier & Stekler 2007 | 31-32 statistical systems, 70 experts, 2000-01, 496 games | mixed | — | systems 62%, experts 62% (as quoted in reviews; which page not identified); market higher, % not retrieved | prospective forecasts, best independent evidence here | https://www.sciencedirect.com/science/article/abs/pii/S0169207007000672 [S]; https://core.ac.uk/download/pdf/7067267.pdf [S] |
| Lopez, Matthews & Baumer 2018 | Bayesian state space fitted to market odds, luck vs skill | YES by design | — | not an accuracy paper; no figures retrieved | — | https://arxiv.org/abs/1701.05976v3 [S] |
| Beal et al. 2020 | 9 classifiers, 42 features/team, 2015-19, 1280 games | unknown | unknown | best 67.53% (naive Bayes), worst 44.64% | split not retrieved: treat as unaudited, best-of-9 | https://eprints.soton.ac.uk/446078/ [S] |
| kshreyan/nfl-predict | logistic, walk-forward, 2010-2025 REG, n=4,162 | no (market is benchmark) | ACTUAL starter from schedule file (README calls it pregame; not legal here) | 64.7% vs Mkt 66.55% (self, leakage tests) | walk-forward | https://github.com/kshreyan/nfl-predict [F] |
| NickHall006 | logistic/RF/GB on EPA, QB EPA, turnovers, Elo, rest; 2018-2025, n=2,173 | no (benchmark) | "starter", actual vs expected not stated | LR 65.0, RF 63.8, GB 64.5, ensemble 64.4, Elo 63.5 vs close 66.3 (self) | walk-forward by season | https://github.com/NickHall006/NFL-Win-Predictor [F] |
| zacharyivezi08 | logistic: Elo, QB EPA, EPA, injuries; test 2022-25, n=1,136 | no in model (blend variant yes) | not stated | 64.3% (log loss 0.622) vs Vegas 67.6% (0.607) (self) | 3-way time split, test used once (claimed); travel and weather rejected on validation | https://github.com/zacharyivezi08/nfl-game-predictor [F] |
| shaanpatel Kalman | margin state space | no | actual starter (look-ahead) | log loss 0.6279 vs close 0.6092, 2012-25 [N] | frozen | https://github.com/shaanpatel-data/nfl-pricing-engine [N] |
| iggysiegel G-S+QB | Bayesian state space | QB input may be | actual starter | gap ~0.013 log loss, crude [N] | retroactive | https://github.com/iggysiegel/NFL [N] |
| Student repos | LR/RF/XGB | varies | varies | GarnetFisherman 63.4% avg 2022-25; LalitYemireddy20 RF 64.7% 2024-25; arinb44 0.647 2019-25 | walk-forward/time split (claimed, code not audited) | https://github.com/GarnetFisherman/nfl-game-prediction · https://github.com/LalitYemireddy20/nfl-game-predictor · https://github.com/arinb44/NFLGamePredictorModel [S] |

Leak and 70%+ check (READMEs only, code not audited):
- No full-sample 70%+ winner claim found among the repos opened or surfaced.
- 70%+ by confidence filter: zacharyivezi08 reports 79.1% on 555 picks ">75% sure" (with negative return) https://github.com/zacharyivezi08/nfl-game-predictor [F]. A subset figure, not model accuracy.
- Actual starter used: kshreyan [F], shaanpatel and iggysiegel [N]. Closing spread as input: senaitpirani https://github.com/senaitpirani/nfl-game-prediction [F].
- Admitted defects: Llou77's own audit lists dead or constant features and 34 features missing for upcoming games https://github.com/Llou77/NFL [F]; brad-hof says tuning is not nested, "slightly optimistic" (57.2%, 2015-25) https://github.com/brad-hof/nfl-game-predictor [F].
- Unaudited: Beal 67.53% (best of 9 classifiers, validation unknown). divinedavis/nfl-win-predictor returned 404.

## 2. Evidence on part B
| Question | Evidence and size | Verdict |
|---|---|---|
| Boosting/forest vs logistic | Walk-forward 2018-25 (n=2,173): LR 65.0, GB 64.5, RF 63.8 (NickHall006) [F]. 2022-23: LR 61.3, RF 60.5 (Rafaan-Hyder, https://github.com/Rafaan-Hyder/NFL-Predictor) [F]. 2023-24 with spread: LR 61.2, RF 62.5, XGB 58.7 (senaitpirani) [F]. Unattributed summaries: XGB 66.3 vs LR 63.6; LR 68.4 vs RF 62.5; a 64.7 tie [S]. Project's legacy hgb lost to LR in 11 of 14 configurations [N]. | Mixed, small single splits, no consistent advantage for trees. Keep LR. No peer-reviewed walk-forward NFL comparison found. |
| Last 3/5/8/10 games vs season decay | No out-of-sample window or half-life study found. A self-published analysis says point margin needs 7.2 games to reach 0.5 reliability https://nflanalytic.com/explainer-nfl-predictive-analytics.html [S]. Project's own grid tried half-lives 180/365/730 d; winners sat on grid edges, differently by target (rating_tuning.md). | Open in the literature. Very short windows look unpromising. |
| Bye | Lopez & Bliss 2024: bye +2.2 pts/game before 2011, +0.3 since (96.6% probability it declined); mini-bye not significant https://www.frontiersin.org/journals/behavioral-economics/articles/10.3389/frbhe.2024.1479832/full [S]; a summary gave mini-bye +0.48, exact source not identified (Lopez & Bliss or a secondary page) [S]. | Near zero after 2011. Consistent with F8 failing. |
| Short week | No separate estimate found. | Unverified. |
| Travel / time zone | Night games >=8pm ET, West vs East, 1970-2011: West covers 66%, +5.26 pts vs spread; no day-game effect. One research group; n quoted as 106 in one summary. https://aasm.org/nfl-teams-on-west-coast-may-have-circadian-edge-in-night-games/ · https://pmc.ncbi.nlm.nih.gov/articles/PMC3825451 [S]. 2015-25 FPI-controlled work: not significant [N]. | Only a narrow night-game interaction has any support; rare event, post-selection risk. |
| Home-field decline | Benz, Bliss & Lopez: 2.27 pts (2006), 2.01 (2014), trend about -0.032 pts/yr, best model 1.73 https://arxiv.org/pdf/2401.16392 [S]. 538 used 65 Elo [F]; project uses 55. | Real but slow: ~0.2 pts over 2009-15 (my arithmetic from the trend). Matters for 2027 level, not for tune-window gains. |
| Opponent-adjusted EPA vs points | After 8 games, rest-of-season r: point margin .461, net EPA .447, W-L .419, 2002-25, 767 team-seasons (not opponent-adjusted) [S, nflanalytic URL above]. nfelo: turnover-discounted, WP-weighted EPA raised EPA's predictive power 14% and beat point differential (vendor) https://www.nfeloapp.com/analysis/weighted-epa-methodology-and-performance [S]. | Raw EPA is not better than points. A luck-weighted EPA might be; unproven independently. |
| Starting-QB absence | Opinion (oddsmakers): average starter 4.09 pts over backup, top 7.23 https://ca.sports.yahoo.com/news/oddsmakers-rank-every-nfl-starting-qbs-by-point-spread-value-josh-allen-is-clear-no-1-130725555.html [S]. Measured: monograph ~4 pts Pro Bowl QB, ~1 pt others https://nowpublishers.com/article/DownloadSummary/MIC-072 [S, authorship/method unseen]; Kalman repo coefficient 2.26 pts [N]. | Roughly 1-4 pts, depends on the quarterback. F9 oracle ceiling -0.0033 ll [N]; memo rates pregame QB availability the only channel that can matter [N]. |
| Turnover regression | Year-to-year r of turnover margin reported ≈0.11 and ≈0.13; a regression on data since 1990 discounts point differential by 2.4 pts per unit of per-game turnover margin. Source for each among: https://thepowerrank.com/2018/08/14/how-to-make-accurate-football-predictions-with-linear-regression/ , https://sportsanalytics.studentorg.berkeley.edu/articles/nfl-predict-turnover-luck.html and other pages in one search; NOT identified (a follow-up search failed) [S]. | Strong regression, directionally solid; constants not verified. |
| Ensembles of ratings | College only: 5-system metamodel from 29 systems, 2016-24, 5,925 games, competitive with lines, no best-single comparison https://journals.sagepub.com/doi/ref/10.1177/22150218251365223 [S]. NFL 2000-01: higher consensus, higher winner accuracy https://ideas.repec.org/p/gwc/wpaper/2008-006.html [S]. | Plausible variance reduction, no NFL size. Project's R1 logit blend already tried one form. |

## 3. Data sources not in the data note, or correcting it
| Source | Contents / first season | Speed, cost, form | Terms | Pregame timestamp? | Value |
|---|---|---|---|---|---|
| NOAA NDFD archive (NCEI) | NWS gridded forecasts; 2004-06+ listed. Pre-2008-10-06 via AIRS, one day per request | free-access claim not confirmed; GRIB2 files; portals partly down (migration) | US government data; not checked | YES by construction (issue time) | totals mainly; winner ~0. https://www.ncei.noaa.gov/products/weather-climate-models/national-digital-forecast-database [S] |
| Open-Meteo forecast archives | start dates conflict: 2016 vs ~2021; previous-runs 2024+ | free API | not checked | yes (previous-runs) | not usable 2009-15. https://open-meteo.com/en/features [S] |
| Princeton DSS odds database | NFL 2009-2023, open and close: moneyline, spread, total | access probably institutional; cost unknown | unknown | open/close labels, no times | benchmark only. https://dss.princeton.edu/catalog/resource6741 [S] |
| Sports Insights historical odds | NFL from 2003, open and close | download; price unknown | unknown | open/close only | benchmark only. https://www.sportsinsights.com/blog/historical-betting-database/ [S] |
| nflverse injuries 2025+ | breakage issue #287; 2025+ warning discussed 2026-02; "fixed" per contributor 2026-08-31 (nflverse-rosters#96) | free files | nflverse [N] | check date_modified on 2025-26 before relying | important for 2027 capture. https://github.com/nflverse/nflreadr/issues/287 [F] |
| ESPN pass rush/block win rates | from NGS tracking; launched 2018, 2017 values published; correlation with wins 0.37 PBWR / 0.12 PRWR (2016-18) | web pages, no bulk file found | ESPN terms, not checked | no | none for 2009-15. https://www.espn.com/nfl/story/_/id/26888038/pass-blocking-matters-more-pass-rushing-prove-it [S] |
| spatto12/NFLCoaches | HEAD coaches only, 1966-2023, CSV | free, static | no licence stated; PFR-derived | no | adds little to games.csv. https://github.com/spatto12/NFLCoaches [F] |
| Coordinators | PFR team-season pages; mid-season changes inconsistent; no free bulk file found (one vendor's starts 2022) | web | PFR restricts scraping [N] | no | low. https://www.leaguestation.com/analytics/coordinator-fingerprint [S] |
NGS, FTN, PFR advanced, QBR, historical injuries: the data note stands; nothing new found.

## 4. Ideas not in STATS_MEMO, QB+ draft or PREREG_ROUND4. All gains are my estimates unless marked.
Detection floor: the memo gives minimum detectable effects of 0.0017-0.0052 log loss on confirm (K=1), depending on how far a challenger moves; ~0.002 is the small-mover case. Its pre-screen: compute the outcome-free disagreement sigma first; about 0.08-0.12 is needed [N].
Already covered, not repeated: QB availability and HFA drift (QB+); rating uncertainty, backup-QB cleaning, recent form, travel/body clock, coaching, ensembles, boosting, training windows (round 4 and/or memo); climatology (data note). The memo's priors for several are very low (uncertainty ceiling ~0.0001).
Not found in any of those:
1. Luck-discounted result as the rating input. Points-only version: margin adjusted by about 2.4 pts per turnover of margin, no EPA-instrument lookahead, nothing tuned; feeds F1 or Elo. Caveats: a season-level coefficient applied per game is my extrapolation; its "since 1990" sample probably overlaps 2009-15; source unidentified. Differs from F6 (turnover rates as features). Gain 0-0.002; data 1999+, yes. Run the sigma pre-screen first.
2. WP-weighted / recovery-luck-weighted EPA rating (nfelo WEPA idea; differs from F2/F3 raw EPA). Weights must come from outside; nfelo's were fitted on overlapping years. Gain 0-0.002; data yes; EPA lookahead tag applies.
3. Post-2011-CBA bye as a prior-fixed ~0 coefficient and a Thursday split (round 4 does not list either). Gain ~0, only guards rest_diff. Data yes.
4. West-vs-East NIGHT-game interaction (round 4's travel group lists early body clock, not this). Gain far below floor (few games). Data yes.
5. Archived NDFD forecasts for wind. Winner gain ~0; only if totals become a goal. 2009-15 listed, completeness unverified; high effort.
6. Opening line as a second benchmark (closer to an early-week cutoff). No model gain. Princeton DSS 2009-15 if access exists. Never an input.
Recommendation: do not add to round 4 after its registration. Idea 1 is the best candidate for a later or 2027 pre-registration, only if it passes the sigma pre-screen.

## 5. Not verified
- Every [S] figure (summaries, not pages). nfelo 66.83% table period and n; its homepage 56.6/54.8 figures (apparently against the spread, my inference).
- Any multi-season SU % for 538, FPI, TeamRankings, SportsLine, Massey, Sagarin, nflpickwatch (nothing retrieved from nflpickwatch), or Kaggle projects (none opened).
- A 2009-2015 PredictionTracker multi-system table: not retrieved; it would be the single most useful same-period comparison. Needs thepredictiontracker.com allow-listed.
- Song et al. market %; Robbins results; Beal validation design; Lopez/Matthews/Baumer HFA findings; short-week effect size.
- NDFD 2009-2015 cost and completeness; Princeton access terms; whether Elo constants were grid-tuned beyond the README note cited in the stats memo ("defaults kept").
- Hosts to allow for a follow-up: nfeloapp.com, thepredictiontracker.com, arxiv.org, myweb.ecu.edu, fivethirtyeight.com, open-meteo.com, ncei.noaa.gov.
