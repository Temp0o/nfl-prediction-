<!-- Agent A5 (round 3) code and data audit, integrated by the lead after reading it. Read-only; no outcome metric was computed. Script references are the agent's scratch files (not kept in the repository). -->

# A5 code and data audit: frozen B0 inputs and the live serving path

Repo `/home/user/nfl-prediction-` @ 475aa34 (read-only). Scripts and outputs: `/tmp/claude-0/s/645351307691/scratchpad/a5_audit/`.
Run each script with `cd /home/user/nfl-prediction- && PYTHONPATH=.:/tmp/claude-0/s/645351307691/scratchpad/a5_audit python <script>`.
No outcome metric was computed. Scores were read only to replay Elo. The ledger was read through `read_entries`. Nothing was written to the repo.

## Verdict

**MUST-FIX: none.** I found no leak and no wrong value that changes B0's predictions.

- **Independent recomputation matches.** `recompute_b0.py` uses its own code, reads raw `games.csv`, and applies its own team aliases, division map and Elo replay. It reproduces all six B0 inputs for all 7,548 games (1999-2026) at the final cutoff with **0 mismatches**.
- **Elo uses only available results.** A brute-force replay over only the results available at each cutoff (`chk_elo_bruteforce.py`, 239 games across all eras and edge cases) gives 0 mismatches. `elo_*_stale` is 0 for every game.
- **There is always slack before the cutoff.** The smallest gap between a team's previous result becoming available and its next final cutoff is **44.5 h**, over all seasons 1999-2026, with no team-game under 24 h (`chk_kickoff_rerun.py`).
- **Timing errors don't change B0.** After correcting the 107 source kickoff errors, the rebuilt B0 frame is unchanged (0 values differ). The kickoff errors are a serving risk, not a B0 leak.
- **No row-order dependence.** Shuffling `dim_game` rows (3 seeds) changes 0 cells of the final-cutoff frame and of an as-of frame (`chk_shuffle.py`).
- **The live artifact was fitted on the verified frame.** `mdl-af84bea4ab0af6973ade` has `frame_hash` 31f49d3f2043de49, equal to the rebuilt frame, with 7,276 / 7,261 rows (`chk_artifact_frame.py`).
- **Every issued entry reproduces exactly.** All 79 primary-ledger entries were recomputed from data available at their `as_of`: feature diff 0.0, p_home diff 0.0, Elo source games identical, `games_ahead` identical (`chk_ledger.py`, `chk_live_stale.py`).

Everything below concerns source facts the code trusts, or latent serving risks.

---

## SHOULD-FIX

### S1. Kickoff times are trusted without a cross-check, and the source has 12-hour errors

**Code.** `nflpred/data/asof.py:21-32` (gametime is assumed to be ET); `data/tables/games.py:89-115`. The live path uses the same `kickoff_utc` everywhere: `serving/issue.py:65,82` (not-started test), `predictions/status.py:60-73` (final cutoff, issued-before-kickoff check) and `serving/ledger.py:241` (no write at or after kickoff).

**Evidence.** Kickoff vs. play-by-play first-play time, plus a scan of every listed time before 12:00 ET (`chk_kickoff.py`, `chk_gametime_plausibility.py`, `chk_gametime_scan.py`):
- **5 London games, 2017-18, listed `21:30` ET.** They are 12 h late: 2017_03_BAL_JAX, 2017_04_NO_MIA, 2017_08_MIN_CLE, 2018_07_TEN_LAC, 2018_08_PHI_JAX. Their "final cutoff" falls 10.4 h after the real kickoff and about 7.4 h after the real end of the game.
- **102 games, 2000-2005, listed `09:00`:** 97 Monday, 3 Thursday, 2 Saturday (2001_15_TEN_OAK, 2001_16_BAL_TB). The real time is 21:00 ET, so these are 12 h early. 2000-2004 have no usable pbp clock to catch this. The cutoff is conservative. The fallback availability, kickoff + 42 h, lands up to 12 h before true end + 36 h. That is the non-conservative direction; the 44.5 h slack covers it.
- **Other differences are pbp clock errors, handled by the plausibility check.** In 3 West Coast late games (2006 SD ×2, 2011 SF) the pbp clock reads 3 h before the listed 16:05 ET kickoff. 2003-04 pbp clocks are local time labelled UTC (median first play − kickoff = −297 min). DST weeks in 2007-11 are off by +1 h.
- **No error among played games in 2019-2026.** The worst is 86 min, a delayed start.

**Effect on B0.** None. With the corrected kickoff, availability and cutoff for all 107 games, the rebuilt frame changes 0 values (`chk_kickoff_rerun.py`). There are 0 injury rows between the true kickoff and the late cutoff of the London games.

**Live risk.** A London-style error in an upcoming game would let an entry, including an official one, be written up to about 10 h after the real kickoff. B0's own inputs still could not see that game's result, because its own end/availability is computed from the same wrong kickoff.

**Fix.**
- Validate: for played games, |first play − kickoff| < 30 min; for upcoming games, flag ET times outside 09:00-23:59 and international games listed after 18:00 ET.
- Refuse official status when the kickoff is not confirmed by a second source.

**Affected:** 107 historical games (5 late, 102 early); 0 issued entries.

### S2. `observed_ingest` can date a result to the end of a game it never saw complete

**Code.** `data/tables/games.py:122-127` sets `result_available_at = max(first_seen_at, game_end_utc)`. `first_seen_at` is the first refresh in which the game_id appears in pbp (`data/ledger.py:84-97`), and the game can be mid-game at that point. `n_plays_at_first_seen` is stored but never checked. The basis maps to `observed_live` (`features/provenance.py:45`), which is allowed for official predictions.

**Effect.** Replacing the 36 h bound with real ingestion times is documented design (`config/data.toml [result_availability]`: "conservative bound ... live data uses real ingestion times"). The defect is narrower:
- a game first seen in a refresh taken during the game gets availability = its final play;
- the complete data were never observed at that moment, and nothing compares `n_plays_at_first_seen` with the final play count.

**Affected:** 0 games today (there is no `pbp_games.jsonl`). Latent from the first pbp refresh. No effect on official B0 values in practice: the next final cutoff comes at least about 80 h after a team's previous game ends (44.5 h minimum slack plus the 36 h buffer).

**Fix.** Take `first_seen` from the first refresh whose play count equals the final count; otherwise keep the rule time.

### S3. Venue and neutral-site source errors are not validated, and the pattern continues in the live season

The evidence comes from `chk_venue_rest.py` and `chk_venue_effect.py`.

**2025 international games carry the home team's `stadium_id` and roof.** This affects 7 games:
- 2025_01_KC_LAC (São Paulo listed as LAX01 "dome")
- 2025_04_MIN_PIT, 2025_05_MIN_CLE, 2025_06_DEN_NYJ, 2025_07_LA_JAX
- 2025_10_ATL_IND (Berlin listed as IND00 "closed")
- 2025_11_WAS_MIA

The same happens in the live season: `2026_05_PHI_JAX` has id JAX00 while its name is "Tottenham". Consequences:
- `indoor_prior` is wrong on those games (KC_LAC 1.0, ATL_IND 0.772, where it should be missing).
- Foreign-venue roof records end up in the home stadiums' histories.
- Correcting them changes 11 other games by ≤0.0015 in `indoor_prior` (5e-5 logit).

**`neutral_site` (from `location`, `games.py:81`) is inconsistent:**
- Toronto series: 2009-12 is listed Home (4 games) while 2008 and 2013 are listed Neutral.
- 2005_02_NYG_NO: the Saints are "home" at Giants Stadium, so NO gets the +55 home term.
- SB 2020_21_KC_TB: TB played in its own stadium but is flagged neutral.
- SB 2021_22_LA_CIN: LA played in its own stadium as the listed away team.

**Size of the neutral-site errors.**
- Up to 55 Elo points = **0.29 logit on 6 games** (artifact: 0.00528 logit per Elo point).
- The Elo chain carries this into later games by up to 6 Elo points.
- In 2026 games the change is ≤0.004 Elo.

**Affected:** these are training rows; none of the 79 issued entries is a neutral or international game.

**Fix.** Add a validation rule: neutral or 09:30 ET game ⇒ `stadium_id` must not be a home stadium; Home game ⇒ venue must be the home team's.

---

## NOTE

### N1. The `missing:indoor_prior` indicator is identified by confounded rows

The 63 training rows are:
- **30 rows from 1999**: each stadium's first game, weeks 1-3, all in the Elo burn-in; 15 have elo_diff exactly 55.
- **25 rows from new home stadiums.**
- **8 rows from first visits to neutral or international venues.**

At serving time the indicator fires for every first-time venue. In 2026 that was 5 international games (MEL00, RIO00, PAR00, MAD01, MUN01), all already played, none issued. It shifts p_home by **−2.2 pp** (logit −0.091) on top of the neutral-site effect (`chk_indoor_missing.py`, `chk_artifact_terms.py`; `features/context.py:41-55`, `models/game_model.py:50-53`).

**Direction:** the prediction moves 2.2 pp toward the away team, through an indicator learned from confounded rows. At a neutral venue the home designation is arbitrary, so the shift has no basis there. The truth is unknown: no outcomes were used.

### N2. Source rest values are sometimes the pre-reschedule state, and the defaults are fixed

**Pre-reschedule rest.** In 32 team-games the source still gives the original schedule's rest, about 1-3 days off. Together with the 2 ambiguous rows below they make 34 team-games; some cancel within a game, leaving 21 games where `rest_diff` differs from the calendar:
- 2019 weeks 16-17 ignore that week 16 was played on Saturday.
- 2021 weeks 15-18 follow the original schedule, not the COVID moves. For example, PHI's week-15 game was played on Tue 2021-12-21, yet the source gives 7 days for 2021_16_NYG_PHI where the true figure is 5.

**Ambiguous rows.** 2022_18 BUF/CIN counts rest from the suspended game. That reading is defensible.

**Defaults.**
- Every team's first game of a season has source rest 7, so `rest_diff` = 0 in all 444 week-1 games.
- A first game played in week 2 gets source rest 14 (5 team-games).

**Size:** 0.021 logit per day (≤0.06 logit per affected game). Training rows only. The package reproduces the source exactly; the source is what disagrees with `gameday`.

### N3. Ties do not move Elo

The multiplier is ln(1) = 0 (`features/elo.py:64`, which is FiveThirtyEight's margin-of-victory formula). That covers 15 tied games. The classifier excludes ties; the margin head keeps them.

### N4. The home edge is pooled over 1999-2025 with no era term

- An equal-strength home game gives p_home = **0.580** (`chk_artifact_terms.py`).
- The +55 Elo term was also applied to 2020, the no-fans season.
- **Direction:** if the home advantage has declined, live probabilities over-favour home teams. This was not measured, because measuring it would mean scoring outcomes.

### N5. 1999 burn-in rows are in live training

Training uses `first_season = 1999` (`config/phase3.toml:14,92`). That brings in 259 rows from 1999, where every team starts at 1500 and 15 openers carry elo_diff exactly 55. The effect is small and its direction is ambiguous.

### N6. Where the Elo constants come from

- K=20, home 55 and reversion 0.33 are the function defaults at `src/features.py:25`, copied to `features/elo.py:27-30`.
- README:196 says: "Tuning Elo (K, home advantage, season reversion): negligible gain, so defaults kept."
- The repo has a single legacy commit (463ef60, 2026-12-09) and no tuning record.

**Accurate wording:** *defaults, compared against tuned values on 2010-2019 and kept*. That is selection exposure on 2010-2019, not constants fitted there. `docs/EVALUATION_65_DESIGN.md:50-58` already states it correctly.

### N7. Stale snapshots are flagged, not silent

The checks were simulated in memory (`chk_live_stale.py`).

- **games.csv stale** (week-13 scores missing): `games_ahead`=1 gives `projection_games_ahead`, so the entry is provisional and flagged. p moves by up to 0.089. `elo_*_stale` stays 0, because unseen games are not in the history; only `games_ahead` catches this (`features/provenance.py:90-118`, `status.py:93`).
- **pbp stale, scores present:** the basis becomes `rule_event_lag_estimated` and the D12 bound (kickoff + 60 h) passes by Thursday. The entry carries a "degraded" note.
- **A missing B0 input that was never missing in training**, or a team with no history: the prediction is **withheld** (`predictions/guard.py`).

### N8. The live path is only partly exercised

- All 79 entries come from one provisional run: `as_of` 2026-12-10T15:20:30Z, snapshot `snap-fa85e67ad20b7f7b`, extract version 1.
- That run's version-1 horizon is the latest fetch (the depth-chart refresh), while `pbp_2026` was last fetched 2026-12-09T18:45Z. The horizon overstates how current the data are, but version-1 horizons can never be official.
- The three games.csv versions differ only in market columns, so `dim_game` is identical across all snapshots (`chk_games_versions.py`).
- **Not exercised by any real entry:** the official final-cutoff path and the D12 version-2 path.

### N9. Week-18 placeholder kickoffs are not flagged

All 16 week-18 games of 2026 are listed Sunday 13:00 with `kickoff_estimated=False`. The 16 issued provisional entries therefore carry placeholder kickoffs, cutoffs and rest. The witness rule (`provenance.py:243`) keeps them from becoming official if the time changes after the witness snapshot, but nothing marks them as placeholders.

### N10. Data cosmetics with no effect

- Allianz Arena has two ids (GER00, MUN01).
- MEL00, PAR00 and MUN01 roofs are recorded as "dome" although these are open-air venues.
- 68 `indoor_prior` NaNs, all from new venues, kept as NaN by design.

---

## Task item 2: schedule fields at their final state

**Fields that can differ from the pre-game state:**
- **Kickoff:** flexes, postponements, and the 107 source errors above.
- **Rest:** it follows the kickoff. In 32 team-games the source still holds the pre-reschedule value, plus 2 ambiguous rows (N2).
- **Venue and neutral site:** 18 games were moved to another venue (9 flagged neutral: 2003 MIA_SD, 2010 NYG_MIN, 2014 NYJ_BUF, 3 SF games in 2020, 2021 GB_NO, 2022 CLE_BUF, 2024 MIN_LA; 9 flagged home: the 2005 Saints' 8 and 2010 CHI_MIN at TCF), all correct in their final state. There are also 7+1 mislabelled international venues and 6-7 inconsistent neutral flags (S3).
- **game_type** never changes.

**B0 at the final cutoff cannot leak through these.** Each value is known 90 min before kickoff, and a rerun with the corrected kickoffs changes no B0 value.

**The real exposures are elsewhere:**
- live cutoffs built from a wrong kickoff (S1);
- provisional entries using schedule values that may change later (N9, flexes);
- official status needs a witness snapshot taken between a schedule change and the cutoff.

## Task item 3: Elo

These were confirmed by code reading and the recomputations:
- the availability rule (score tier = game end + 36 h, strictly before the cutoff, `pit.py:103-155`);
- lazy reversion, applied exactly once per season change (`elo.py:49-50,109`);
- the +55 home term, set to 0 for neutral sites in both the update and the feature;
- playoffs treated as ordinary games;
- relocation continuity: STL→LA, SD→LAC, OAK→LV each keep one id;
- a team's first game, including HOU 2002, starts at 1500.

My chain replays games in kickoff order and the package's in gameday order; the two give identical results.

## Task item 5: other silent failures

**Checked; none found.**
- **Row order and joins:** shuffling the rows leaves both frames unchanged (`chk_shuffle.py`). `build_frame` checks every group's index against the targets (`pit.py:189`); `_indoor_prior` reindexes by `game_id` (`context.py:49-50`).
- **`fillna(False)` on `neutral_site`** (`elo.py:39,96`) is a no-op: the column is non-nullable in `dim_game`.
- **NaN at serving time** in `elo_diff`, `rest_diff`, `neutral_site`, `is_playoff` or `div_game` (never missing in training): the prediction is withheld (`guard.py:44-51`).
- **`indoor_prior`** is the only imputed input (median 0.0) and carries an indicator. `None`→NaN→median applies only to modelled-missing features.
- **Teams with no earlier game:** `elo_asof` returns 1500 in training (1999 and HOU 2002 only). At serving, `check_teams` (`guard.py:55`) withholds the prediction.
- **Dropped rows:** none. The frame keeps every scheduled game (7,548); labels come from a 1:1 merge (`labels.py:17`); the classifier drops exactly the 15 ties.
- **Monotonicity guard** (`pit.py:131`): the per-team and per-stadium availability chains are monotone in every season (the frame builds without `LeakageError`). It would raise, not fail silently.

## Scripts

| script | what it shows |
|---|---|
| `common.py` | read-only loaders |
| `recompute_b0.py` | independent recomputation of all six inputs, 7,548 games (`recompute_b0.out`). `b0_mismatches.csv` lists only the 21 `rest_diff~own` rows, where the calendar disagrees with the source (N2); the package matches the source in all 7,548 |
| `chk_elo_bruteforce.py` | brute-force available-only Elo, 239 games |
| `chk_kickoff.py` | kickoff vs. first-play time (`chk_kickoff.out`) |
| `chk_gametime_plausibility.py` | the 09:00 and 21:30 error patterns |
| `chk_gametime_scan.py` | every listed time before 12:00 ET (102 games) |
| `chk_shuffle.py` | row-shuffle invariance of the final-cutoff and as-of frames |
| `chk_kickoff_rerun.py` | corrected-kickoff rebuild, minimum slack, injury-gap check |
| `chk_venue_rest.py` | venue, neutral and rest anomaly lists |
| `chk_venue_effect.py` | size of the venue/neutral corrections |
| `chk_indoor_missing.py` | rows that identify the missing-indoor indicator |
| `chk_artifact_frame.py` | artifact frame hash and row counts |
| `chk_artifact_terms.py` | per-unit logit effects |
| `chk_ledger.py` | recomputation of all 79 ledger entries |
| `chk_live_stale.py` | `games_ahead` check and stale-snapshot simulation |
| `chk_games_versions.py` | diff of the three games.csv versions |
