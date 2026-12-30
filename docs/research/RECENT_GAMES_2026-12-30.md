> **Agent output, 2026-12-30.** Written by a Sonnet research agent for the lead; lightly trusted: items marked [web:...] or [S] rest on search summaries, not on opened pages. The lead's use of it is in RESULTS_ROUND4_5_2026-12-30.md.

# R4: recent games, 2026 weeks 14-16 (written 2026-12-30)

Tags: [table] = current 2026 rows of the processed tables; [json] = recorded_weeks_14_16.json; [inference]; [web:key] = URL in Sources, **search summary only, page not opened** (direct fetches of sports.yahoo.com and www.nbcsports.com failed: hosts not allowed).

## 0. Read first
- B0 had 18 misses in 46. Mean confidence 0.643 implies about 16.4 misses if calibrated, so the count itself needs no special explanation. [json, inference]
- The market favourite also lost 12 of the 18: weak evidence of any missing public input there. [json]
- In the 6 misses the market got right, B0's pick started a backup in 5 (PIT, NE twice, ARI, IND; not MIA). This is the best evidence for a QB input, and it is still anecdote selected on misses. [json, table, inference]
- 31 of 46 picks were recorded one or more games early, so "model lacks QB input" and "entry was stale" are confounded (e.g. PIT's week-15 QB injury). [json, inference]

## 1. The 18 misses
EPA/p and SR = (dropbacks + rushes), winner vs loser. TO = INT + lost fumbles (special teams not counted), W-L. Sk = sacks taken, W-L. EPA already includes turnovers. [table]
Verdict rule: **QB** = the team B0 *picked* lacked its main QB (most-used 2026 starter before that week, injured or replaced; MIN's near-even Murray/Cousins split not counted) (takes precedence); else **close** = margin ≤3; else **turnover/luck** = turnover margin ≥2 against the loser; else **winner better that day**. A backup on the winning side does not count as QB.
"Out/replaced" = qb_game primary/relief rows; "injured" only where a source says so.

| # | Game (B0 pick; conf; * = market also wrong) | EPA/p W v L | SR W v L | TO | Sk | Starting QBs (W / L) | Verdict |
|---|---|---|---|---|---|---|---|
|1|WAS 17 @ MIN 10 (MIN .76*)|+.10 v -.08|.54 v .50|0-2|4-2|Daniels / Cousins (MIN's starter since Murray)|turnover/luck label by rule; WAS also won EPA and SR, so not luck|
|2|CAR 16 @ PIT 6 (PIT .71)|-.17 v -.39|.37 v .35|3-5|3-1|Young / **Howard, 3rd QB; Allar in relief** (Rudolph hamstring [web:pit])|QB|
|3|NE 0 @ NYJ 34 (NE .69)|+.21 v -.32|.53 v .35|1-0|2-3|G.Smith hurt after 3 dropbacks, Klubnik [web:nyj] / **DeVito for Maye**, Morton in relief|QB (winner also lost its starter)|
|4|LAC 41 @ LV 18 (LV .67*)|+.30 v -.06|.48 v .36|1-0|3-7|Herbert / rookie Mendoza (replaced Cousins after 9 starts), O'Connell relief [web:lv]|QB (change, not injury; LAC also dominated)|
|5|NO 32 @ TB 20 (TB .67*)|+.06 v -.21|.36 v **.44**|1-4|4-3|**Rattler for Shough** / Mayfield|turnover/luck (backup won)|
|6|ATL 22 @ WAS 21 (WAS .65*)|-.00 v -.04|.42 v .39|2-3|2-2|**Dalton for Penix** / Daniels|close|
|7|NE 23 @ KC 20 (KC .63*)|+.03 v -.08|.44 v .41|1-0|4-2|**DeVito** / Mahomes|close (backup won)|
|8|IND 27 @ PHI 0 (PHI .61*)|+.14 v -.42|.48 v .36|1-2|2-4|**Richardson for D.Jones** / **Milton for Hurts**, McKee relief [web:phi]|QB|
|9|TB 33 @ BAL 32 (BAL .59*)|+.12 v -.03|.53 v .40|0-3|6-1|Mayfield / **Brissett for L.Jackson**|QB (also close)|
|10|NYJ 35 @ ARI 14 (ARI .58)|+.03 v -.17|.45 v .42|3-3|2-2|G.Smith / **Slovis, backup; Beck in relief**|QB|
|11|DET 27 @ MIN 24 (MIN .55*)|+.05 v -.09|.38 v **.53**|0-2|1-7|Goff / Cousins|close; MIN won SR|
|12|SF 9 @ KC 20 (SF .55*)|KC -.03 v -.30|.44 v .35|1-3|1-3|Mahomes / Purdy; SF without Evans, Samuel, Lenoir, Puni (OUT/DOUBTFUL)|turnover/luck by rule; non-QB injuries, penalties 91 v 15 yds|
|13|CIN 20 @ CAR 45 (CIN .54*)|+.38 v +.06|.44 v **.51**|0-1|1-1|Young / Burrow|winner better|
|14|LAC 22 @ MIA 20 (MIA .53)|+.05 v -.13|.40 v .37|0-2|3-4|Herbert / Willis|close|
|15|HOU 19 @ WAS 22 (HOU .53*)|+.12 v -.03|.49 v .34|0-1|3-1|Daniels / Stroud|close|
|16|MIN 10 @ NE 9 (NE .52)|-.15 v -.27|.39 v .29|3-2|2-3|Cousins / **DeVito**|QB (also close)|
|17|IND 14 @ TEN 20 (IND .52)|+.04 v -.12|.51 v .29|0-1|4-2|Ward / **Richardson**|QB|
|18|KC 20 @ CIN 30 (KC .51*)|CIN -.03 v **-.02**|.44 v **.47**|1-3|2-2|Burrow / Mahomes|turnover/luck: loser won EPA and SR (penalties 129 yds)|

Luck check: only KC (row 18, narrowly) lost while winning EPA/p. Losers won SR in rows 5, 11, 13, 18. [table]

## 2. Counts and what they imply
- **QB 8** (rows 2, 3, 4, 8, 9, 10, 16, 17; rows 4, 9, 16 would otherwise be winner-better, close, close); **close 5** (6, 7, 11, 14, 15); **turnover/luck 4** (1, 5, 12, 18); **winner better 1** (13); other 0. Rows 1 and 12 are weak "luck" calls: the winner also dominated success rate.
- Base rate: in weeks 14-16, 27 of 94 team-games (29%) had a primary QB other than the team's most-used 2026 starter (30 of 94 against most-used-to-date). Backups are common, so their presence in a miss is not by itself explanatory. Not checked: how often B0's *correct* picks involved backups (that would be an accuracy split). [table]
- Missing input suggested: expected starting QB versus the QB(s) who built the team's rating. Nothing here shows that EPA, weather or coaching inputs would have helped. 18 games is anecdote; test on the permitted historical folds. [inference]
- "Team really was better than its rating" cannot be established from one game. CAR is the one with support: last-5 net EPA/p +.154 vs season +.066. [table]

## 3. League, 2026
- Home win rate (non-neutral, ties half, 231 games): **52.4%**, mean home margin +1.17. By weeks 1-4 / 5-9 / 10-13 / 14-16: .59 / .45 / .58 / .48 (noisy). [table]
- Scoring 22.8 points per team-game; per game 46.2 / 45.7 / 46.3 / **44.2** in the same windows. [table]
- Last-5 vs season net EPA/p (through week 16): LA -.082 vs +.099; NYJ +.169 vs +.004; CIN -.046 vs +.078; BUF -.005 vs +.104; TEN -.023 vs -.126; KC +.082 vs +.179; JAX +.084 vs +.174; CAR +.154 vs +.066. No opponent adjustment; QB changes confound NYJ. [table]
- QB churn: 14 teams' latest primary passer differs from their week-1 primary (ARI, ATL, BAL, CLE, IND, LV, MIN, NE, NO, NYG, NYJ, PHI, PIT, SEA; week-1 is an imperfect baseline for MIN, SEA, ATL). [table]

### Week 17 QBs
| Team | Expected / status |
|---|---|
|PIT|**Allar** starts (Howard pulled; 4th starter this season) [web:allar]. dim_game still says Howard|
|PHI|**McKee** (Hurts out for season; Milton injured) [web:phi]. dim_game says Milton|
|ARI|**Beck** [web:ari]. dim_game says Slovis|
|NE|**DeVito**; Maye not practising, possible week 18 [web:ne]|
|ATL|**Daniel Jones** (released by IND, signed with ATL) [web:atl]|
|NO|**Rattler**; Shough ruled out, AC joint [web:inj]|
|BAL|**Brissett**; Jackson on IR, broken thumb, done for season [web:inj] (Thu at CIN)|
|NYJ|**Unresolved**: G.Smith MCL, starts if healthy, else Klubnik (first start) [web:nyj]|
|CIN / KC / WAS|Burrow (ribs), Mahomes (hamstring), Daniels (elbow): all FULL practice. KC backup Fields DNP, personal [table]|
|MIA|dim_game says McCord, but Willis was primary in the last two games: **unverified** [table]|
|IND, CLE|dim_game: Richardson, Sanders. Week-17 confirmation not found; search results on Richardson were from 2025 and are disregarded|

Other 2026 table rows are not confirmation: MIN Cousins, NYG McCarthy, and the rest look like their recent starters. [table]

### Week 17 injuries
- Practice-report DNPs, not game statuses (only early-week games reported so far): BAL Stanley, Humphrey, Hawkins, Hamilton; CIN Risner, D.Hill; KC Worthy; LAC Henley; WAS Diggs, Burks; JAX Bates. [table]
- From search: SF WRs Evans and Samuel ruled out; ATL RB B.Robinson day-to-day (knee); DAL WR Lamb in concussion protocol. [web:inj]
- All other teams: not yet reported or not verified.

### Coaching
- The table shows no 2026 head-coach change, and search found no in-season head-coach firing. [table, web:coach]
- OC changes: LAC fired Mike McDaniel on Dec 7 [web:coach]; Shane Day debuted as play-caller in the 41-18 win in row 4 [web:lv]. PIT headline mentions a new play-caller (unverified).

## 4. Feature ideas (none tested)
Data history per docs/DATA_AUDIT_ROUND3 and DATA_DICTIONARY: injury reports are timestamped 2011-2024 (2010 nearly all; 2009 none; **2025 none**; 2026 mostly none, a few first_seen_live). Depth charts are timestamped only from 2025; 2001-2024 are weekly, untimed. So **none of the injury/depth inputs has strict timestamps over all of 2009-present**.

1. **QB delta**: expected starter's prior EPA/dropback (shrunk; rookie/draft prior) minus the dropback-weighted value of QBs behind the team rating; fades as the backup's games enter Elo. Needs expected starter before cutoff. Values: play-by-play, 2009+. Identity: no clean timestamp back to 2009 (injury report 2010-2024; realised starter is post-game and must not be used as if known).
2. **Backup-start flag / starter's career-starts count**: same identity limits; counts from play-by-play.
3. **QB status from a source that covers IR and released players.** Jackson, Hurts, Penix and D.Jones did not appear in the OUT/DOUBTFUL rows for the affected games [table], so injury reports alone miss long absences. Needs dated roster/transaction status; historical timestamped availability not verified.
4. **Turnover-light efficiency** in the rating (success rate or EPA excluding turnovers), updating Elo less on turnover-driven margins. Play-by-play, 2009+; game end time gives availability. Motivated by rows 5, 18.
5. **Recent-form minus season EPA, opponent-adjusted**. Play-by-play, 2009+. CAR/LA anecdote only.
6. **Snap-weighted non-QB absences** (row 12). Already pre-registered in the repo (R2 injury burden); strict history limited as above, so no new work is suggested beyond it.

Feature warning: dim_game week-17 QB names disagree with current reporting for at least PIT, PHI, ARI. Do not treat that field as a pregame source. [table vs web]

## Sources (search summaries; pages not opened)
- pit: https://www.foxsports.com/articles/nfl/steelers-turning-to-will-howard-at-qb-after-injury-to-mason-rudolph
- allar: https://www.nfl.com/news/steelers-to-start-qb-drew-allar-in-week-17-vs-titans ; https://www.espn.com/nfl/story/_/id/50896428/steelers-stick-drew-allar-qb1-week-17
- phi: https://www.newsweek.com/sports/nfl/eagles-head-coach-nick-sirianni-names-starting-qb-for-49ers-matchup-12884494
- ari: https://www.thefantasyfootballers.com/news/655709/carson-beck-confirmed-starter-for-week-17/
- ne: https://www.espn.com.au/nfl/story/_/id/50902045/patriots-qb-drake-maye-not-practicing-likely-vs-broncos
- atl: https://www.espn.com.au/nfl/story/_/id/50895352/falcons-qb-daniel-jones-expected-start-week-17
- nyj: https://www.newyorkjets.com/news/jets-notebook-geno-smith-injury-update-cade-klubnik-12-28-2026
- lv: https://www.raiders.com/news/game-recap-missed-opportunities-prove-costly-in-raiders-home-loss-to-chargers ; https://abc7news.com/post/justin-herbert-accounts-4-tds-chargers-beat-raiders-41-18-shane-days-play-calling-debut/20159096/
- inj: https://www.inkl.com/news/nfl-week-17-injury-report-key-player-statuses-across-all-16-games ; https://www.forbes.com/sites/bryantoporek/2026/12/28/fantasy-football-week-17-injury-report-drake-maye-ceedee-lamb-and-more/ (the summary did not attribute individual items to one page)
- coach: https://www.foxsports.com/stories/nfl/2026-nfl-coaching-gm-tracker-interviews-rumors-personnel-changes (summary-level; per-claim page not identified)
