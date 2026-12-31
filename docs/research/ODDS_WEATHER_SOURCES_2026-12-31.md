# Betting-market and weather sources (2026-12-31)

Scope: what is new, wrong or missing compared with the data-sources assessment (12-15) and competitors note (12-30). All commands and pages were run or read on 2026-12-31. Nothing related lines or weather to results. Tags: **[M]** measured here · **[F]** page or file opened · **[S]** search summary only · **[I]** my inference.

## 0. Findings that should change the build

1. **The git history of `nflverse/nfldata` is a free, time-stamped line archive.** `data/games.csv` has 57,407 commits, about every 10 minutes when something changes. Usable from about October 2020. Track B can have lines "as of Tuesday 09:00" and "as of kickoff minus 90 minutes". [M]
2. **Final values for 2020 and early 2021 are not safely pre-kickoff.** Lines, including spreads, changed up to about an hour or more after kickoff. These may be in-play prices [I]. Track B must take the last commit before its cutoff, never the file's final value, and the market benchmark for those weeks must be rebuilt the same way. No maintainer text found says "closing" or names a bookmaker. [M]
3. **The series changes character.** Two-way moneyline margin: about 1.7% (2006-08), 2.4-2.9% (2009-22), 4.3% (2023 on, from week 1). Totals are always half-points from week 18 of 2024. Probably a change of bookmaker or feed [I]. Do not treat it as one homogeneous series.
4. **A real archive of past weather forecasts exists and is reachable:** NOAA HRRR on Google Cloud, from 2014-07-30. A pre-kickoff run exists for every 2016-2025 outdoor or open-roof game but 7. This corrects the 12-15 note ("cannot be tested"). It serves the final cutoff only, not Tuesday. [M]
5. **Fix the de-vig rule now: proportional** (what `market.py` does), for continuity. Non-NFL studies lean to Shin or power; no NFL comparison was found. Shin equals additive for two outcomes. [S, M]
6. **Do not expect the statistical model to improve on the closing line.** Self-published walk-forward blends gain about 0.000 log loss. No peer-reviewed NFL gain was found. [F, S]
7. **`captured_at_utc` in the market benchmark files is the script's run time, not the line's time.** Three 12-30 files carry values from the 13:05 upstream commit, stamped up to 42 minutes later, after upstream had changed. Record the source fetch time and commit. [M]
8. **Do not automate ESPN.** Disney's terms prohibit automated extraction. [S]

## A. The nflverse market columns

**Maintainer wording** (all I found):
- [DATASETS.md](https://github.com/nflverse/nfldata/blob/master/DATASETS.md) [F]: `spread_line`: "The spread line for the game. A positive number means the home team was favored by that many points, a negative number means the away team was favored by that many points." `total_line`: "The total line for the game." No moneyline or odds columns are described there.
- [nflreadr dictionary](https://raw.githubusercontent.com/nflverse/nflreadr/main/data-raw/dictionary_schedules.csv) [F]: moneyline: "Odds for home team to win the game." `home_spread_odds`: "Odds for home team to cover the spread."
- Neither states bookmaker, opening/closing, or update rule. The claim "closing lines as nflverse records them" comes from a third-party [mirror](https://github.com/datasets/nfl-games) [F], not from the maintainers.
- No maintainer comment on source seen (issue comment threads were not readable by API).

**Coverage by season** [M] (games with a value, of all games)

| Season | spread_line, total_line | moneylines and spread odds | over/under odds |
|---|---|---|---|
| 1999-2005 | all | 0 | 0 |
| 2006 / 2007 | all | 220 / 266 of 267 | 217 / 266 |
| 2008 / 2009 | all | 194 / 253 of 267 | same |
| 2010-2025 | all | all (2017: one missing) | all (2017: one missing) |
| 2026 | 256 of 272 (week 18 not listed yet) | same | same |

**Revisions** [M]
- Four local copies (12-09 to 12-23): no market value changed for any game already played; up to 63 unplayed games changed between copies.
- Git history, sampled weeks: lines were listed 9 days before the first game (one exception each in 2020 and 2021 wk10); the median game had 27-123 market changes before kickoff (wk10 of 2020-2024 and 2026, 2025 wk10, 2026 wk16); the median last change was 5 minutes to 23 hours before kickoff.
- Final value against the last commit before kickoff (spread, moneylines, total):

| Weeks sampled | Games that differ | Largest spread change | Latest change after kickoff |
|---|---|---|---|
| 2020 wk 6, 10, 14, 17 | 59 of 60 | 1.5 points | about 1.1 h |
| 2021 wk 1, 3, 6 | 38 of 46 | 0.5 | 0.4-1.75 h |
| 2021 wk 8, 10, 15 | 3 of 45 | 0 | seconds |
| 2022, 2023, 2025, 2026 wk10 | 5 of 56 | 0.5 (one game) | seconds |

- 2020 week 1 is unusable (changes up to 15 hours after kickoff). Before October 2020 updates were manual or sparse. Other weeks were not checked; 2021 wk 7 is the unsampled boundary.
- Cadence, all games from 2020-10: the gap from cutoff to the previous commit has a median of 0.1-0.9 h at both cutoffs; the worst is 28 h (kickoff minus 90 minutes) and 19 h (Tuesday). A commit means something in the file changed, not that each line was fresh.
- Old values can be wrong: [issue #34](https://github.com/nflverse/nfldata/issues/34) reports three flipped spread signs in 2021-2023 [F]; no maintainer reply visible.

**How to rebuild** (tested):
```
git clone --filter=blob:none --no-checkout https://github.com/nflverse/nfldata.git
git log --format='%H %ct' -- data/games.csv      # pick last commit <= cutoff
git show <sha>:data/games.csv
```
The clone is 22 MB; blobs download on demand. Fetch them in batches. Commit time is when nfldata recorded the value, not when a book posted it.

Also in that repo [M]:
- `data/closing_lines.csv`: 2006-2018 moneyline, spread and total, added 2019-11, no bookmaker or time. It contains an `outcome` column: do not load it. [Issue #53](https://github.com/nflverse/nfldata/issues/53) says it fills the 135 missing 2006-09 moneylines but its prices often differ from `games.csv` [F].
- Also `initial_lines.csv` (2021, one book) and `sc_lines.csv` (contest spreads 2013-2020).

## B. Odds sources

| Source | Open / close / times | Seasons | Cost, limits | Automated access | Republish in public repo |
|---|---|---|---|---|---|
| nfldata git history | 10-minute snapshots | 2020-10 on (see finding 2) | free | yes (git) | No licence file in nfldata [M]. [nflverse-data](https://github.com/nflverse/nflverse-data/blob/main/LICENSE.md) is CC BY 4.0 [F]; bookmaker rights are unstated |
| nfldata `games.csv`, `closing_lines.csv` | one value | 1999/2006 on | free | yes | as above |
| [The Odds API](https://the-odds-api.com/historical-odds-data/) | current free; history paid | mid-2020 on | free 500 credits/month; paid from $30; historical call 10 credits per region per market [S] | yes, with key | Terms bar redistributing as a data product [S]; publishing derived probabilities: not verified |
| ESPN core `/odds` endpoints | current, some movement | not verified | free, undocumented [S] | [terms prohibit](https://disneytermsofuse.com/english/) [S] | no |
| [minmaxxxer on Hugging Face](https://huggingface.co/datasets/minmaxxxer/nfl-odds-2026) | open and close, no times | 2025 and 2026 free; 2009+ paid | free weekly file | yes | Tagged CC BY 4.0, but "compiled from publicly available" data; rights doubtful [F, I] |
| [oliviersportsdata](https://huggingface.co/datasets/oliviersportsdata/NFL-Opening-Closing-Odds-US-Books-Pinnacle) | open and close **with times** | 2018-2026 | paid; 26-game sample | not for full set | no (licence says so) [F] |
| [aussportsbetting](https://www.aussportsbetting.com/data/historical-nfl-results-and-odds-data/) | open and close, no times [S] | 2006 on | free download | manual | no: personal use [S] |
| Kaggle spreadspoke; SportsBookReview | closing spread/total; open/close | 1979 on | free | manual | licence or terms not verified: assume no |

No free, clearly licensed source of opening **and** closing prices for 1999-2026 was found. For live use: nfldata (free, already used) as the base; The Odds API free tier if a named-book, own-timestamp snapshot is wanted (two or three calls a week fit easily [I]).

## C. Turning prices into probabilities

Let `a`, `b` be the implied probabilities, `-ml/(-ml+100)` or `100/(ml+100)`, and `S = a+b`.

| Method | Home probability | Example -300/+250 [M] |
|---|---|---|
| Proportional | `a/S` | 0.724 |
| Additive (= Shin for two outcomes; checked numerically [M]) | `a-(S-1)/2` | 0.732 |
| Power | `a^k` with `a^k+b^k=1` | 0.736 |
| Spread probit | `Φ(spread/σ)` | 7 points, σ=13.86: 0.693 |

- Štrumbelj 2014 found Shin better than proportional; Clarke, Kovalchik and Ingram 2017 favour power. Neither paper was opened; neither result is NFL-specific as far as I could tell. [S]
- σ: Stern 1991, 13.86 (American Statistician; quoted via search, original not opened); later quoted values about 13.5 ([arXiv 2212.08116](https://arxiv.org/abs/2212.08116)). [S]
- Favourite-longshot bias: mixed evidence, including a *reverse* bias on NFL prediction-market contracts [S]. Not established enough to correct for.

**Pre-register:** proportional de-vig of the moneylines. Where a moneyline is missing, `Φ(spread/13.86)`, ties ignored. Power as one declared sensitivity check, never a selection. The reason is continuity with `market.py`, not evidence that proportional is best: the two studies above lean the other way. The newer 4.3% margin makes the choice matter more.

## D. Does model plus closing line beat the line?

| Evidence | Result |
|---|---|
| [Boulier and Stekler 2003](https://econpapers.repec.org/RePEc:eee:intfor:v:19:y:2003:i:2:p:257-270), 1994-2000 | market best, ahead of power-score probits [S] |
| Boulier, Stekler and Amundson 2006, *Applied Economics* | power rankings and stadium features add no meaningful gain to the line (known to me only through a student paper) [S] |
| [kshreyan](https://github.com/kshreyan/nfl-predict), walk-forward [F] | line: log loss 0.6094, Brier 0.2110, accuracy 66.55%; model+line blend: 0.6093, 0.2109, 66.48% |
| [zacharyivezi08](https://github.com/zacharyivezi08/nfl-game-predictor), test 2022-25, n=1,136 [F] | line 67.6%, blend 67.7%, same log loss (0.607); blend weights the line about 8 times the model |
| [trashdino0](https://github.com/trashdino0/nfl-score-model) [F] | hybrid 70.4% vs line 68.9% winners, a two-game difference (McNemar p about 0.5) |

No peer-reviewed study was found that fits blend weights beforehand and reports a log-loss or Brier gain over a de-vigged NFL closing line. The repo figures are unaudited. Effect size to plan for: **about 0.000 to 0.0001 log loss** [I]. An early-cutoff (Tuesday) line is a softer comparator; I found no published size for that.

## E. Weather

### Forecast sources

| Source | Past forecasts from | Lead / cutoffs | Terms, limits | Verdict |
|---|---|---|---|---|
| NOAA HRRR, `gs://high-resolution-rapid-refresh` | 2014-07-30 [M] | 18 h (2016), 36 h (2019), 48 h (2021 on) [M]; final cutoff only | US government data (licence page not opened) | **use for backtest** |
| NOAA GFS, `gs://global-forecast-system` | listing starts 2021 [M] | 16 days | same | Tuesday cutoff, 2021 on |
| NOAA NBM (Google Cloud, 2021-02 on [M]); NDFD (NCEI, 2004 on [S]) | - | - | - | later, or not checked |
| [IEM MOS archive](https://mesonet.agron.iastate.edu/mos/) (station forecasts) | GFS MOS 2003-12; a second page says 2000-06 [S] | several days; covers Tuesday | free; terms not verified | best candidate for Tuesday 2016-2020; **not reachable from the shell (not an allowed host)** |
| [Open-Meteo](https://open-meteo.com/en/docs/historical-forecast-api) Historical Forecast | about 2021 | stitches first hours of successive runs, so **not** a pre-cutoff forecast [S] | free non-commercial, 10,000 calls/day, CC BY 4.0 [S] | do not backtest on it |
| Open-Meteo Previous Runs / Single Runs | GFS 2021-03 / most models 2026-04 [S] | 1-7 days | same | too late for 2016-2020 |
| api.weather.gov | none (live only) | about 7 days, US only | public data; needs a User-Agent; limits unpublished [S] | live source (User-Agent: generic name) |

**HRRR recipe (tested for existence only):** run = `floor(kickoff_utc - 4h)`, file `hrrr.YYYYMMDD/conus/hrrr.tHHz.wrfsfcfLL.grib2`; use the `.idx` file to byte-range `UGRD/VGRD:10 m`, `GUST`, `TMP:2 m`, `APCP`. 2,745 of 2,761 games in 2016-2025 returned HTTP 200. Outdoor/open misses: 6 in 2016, 1 in 2017. At least 34 games are abroad, outside the HRRR domain: drop them. Run latency of about 2 hours is assumed, not verified. A full pull is roughly 10-15 GB (my estimate). Decoding needs `eccodes` (on PyPI; not installed).

Live and backtest must use the same model (HRRR both), or wind will be biased differently.

**Venue trap:** some `location = Neutral` rows carry the home team's stadium. 2025 `MIN_PIT` (week 4) is listed as Acrisure Stadium; I know it was played in Dublin (not checked). Build a per-game venue override before any weather join. [M]

### Stadiums and roofs
- `games.csv` already has `stadium_id` and `roof` (outdoors, dome, closed, open; 9 missing). For retractable roofs, open/closed is known only near kickoff: treat as "retractable" at the cutoff [I].
- [greerreNFL/Stadiums](https://github.com/greerreNFL/Stadiums) `data/stadiums.csv`: `stadium_id`, lat, lon, altitude, heading, roof, time zone [F]. **No licence file.** Safer: enter coordinates ourselves (public facts). Its Mercedes-Benz Stadium row says "Outdoors"; take roof from `games.csv`.

### Published effect sizes (all [S]; weak)
- Totals: wind, about 44 points in calm air against 33 above 22 mph (betting site). Rain, team scoring about -7% light and -21% heavy ([fantasypoints](https://www.fantasypoints.com/articles/fantasy-football-weather-how-it-affects-nfl-scoring-study)). Cold, roughly flat once wind is separated.
- Market: [Weather Biases in the NFL Totals Market](https://www.researchgate.net/publication/24071150) (1984-2004) says bettors underrate weather; a [2017 study](https://journals.sagepub.com/doi/full/10.1177/155862351701200102) finds no significant temperature or wind effect.
- Winners: nothing found. I expect about zero gain for a winner model [I]. Build weather for totals, or skip.

## Not verified
- Primary papers for Štrumbelj, Clarke et al., Stern and Boulier-Stekler-Amundson: no links opened.
- Which bookmaker(s) feed `games.csv`, and any maintainer statement on it.
- Line values outside the sampled weeks; whether post-kickoff values were in-play prices.
- The Odds API, ESPN, Kaggle, weather.gov, Open-Meteo and academic pages were not opened (the few non-GitHub hosts tried did not resolve); they rest on search summaries.
- HRRR file completeness inside each file for all years; NDFD and IEM access.
