# Phase 3 G1 review: provisional pass (in memory, not a ledger)

Every prediction below is `provisional`: nothing was recorded in any ledger, nothing was scored, and no reserved window was touched.

## Provenance of this run

- data snapshot `snap-55b02cb76ac5a6f5`, created 2026-12-09T19:31:25.000000Z; data horizon 2026-12-09T18:45:42.000000Z (116 raw files, fetch kinds {'initial_load': 116})
- as_of = data horizon = 2026-12-09T18:45:42.000000Z; issued_at = 2026-12-10T14:24:03.422143Z
- model `mdl-af84bea4ab0af6973ade` (B0 p3.live_b0.1); trained on seasons 1999-2025 (n classifier 7261, n margin 7276); latest training result known at 2026-02-10T15:22:41.000000Z; code commit `6fdba38321ed`
- schedule witness: none (no_earlier_phase1_snapshot)
- games not yet kicked off at as_of: 79; started before this run (not recorded): 0
- history games usable at as_of: 7469

## Status

- statuses: {'provisional': 79}; projections (a team has unplayed games ahead): 64
- reasons not official: {'as_of_is_not_the_final_cutoff': 79, 'issued_before_final_cutoff': 79, 'data_horizon_before_final_cutoff': 79, 'schedule_not_witnessed': 79, 'projection_games_ahead': 64}

No game can be `official` in this pass: official status needs issuance at or after the game's own final cutoff, a witnessed schedule and no games ahead for either team.

## Predictions

| game | kickoff (UTC) | p(home) | margin | sd | ahead h/a | basis (h/a) | max input known | degraded | status |
|---|---|---:|---:|---:|---|---|---|---|---|
| 2026_14_MIN_NE | 2026-12-11T01:15 | 0.521 | +0.7 | 13.51 | 0/0 | event_lag/event_lag | 2026-12-08T12:31 | 1 | provisional |
| 2026_14_ATL_CLE | 2026-12-13T18:00 | 0.682 | +5.9 | 13.51 | 0/0 | event_lag/event_lag | 2026-12-08T09:20 | 1 | provisional |
| 2026_14_CHI_MIA | 2026-12-13T18:00 | 0.171 | -12.3 | 13.51 | 0/0 | event_lag/event_lag | 2026-12-08T12:00 | 1 | provisional |
| 2026_14_DEN_NYJ | 2026-12-13T18:00 | 0.304 | -6.2 | 13.51 | 0/0 | event_lag/event_lag | 2026-12-08T12:00 | 0 | provisional |
| 2026_14_HOU_WAS | 2026-12-13T18:00 | 0.467 | -1.0 | 13.51 | 0/0 | event_lag/event_lag | 2026-12-08T16:08 | 1 | provisional |
| 2026_14_IND_PHI | 2026-12-13T18:00 | 0.607 | +3.1 | 13.51 | 0/0 | event_lag/event_lag | 2026-12-08T12:08 | 1 | provisional |
| 2026_14_KC_CIN | 2026-12-13T18:00 | 0.495 | -0.2 | 13.51 | 0/0 | event_lag/event_lag | 2026-12-08T09:20 | 1 | provisional |
| 2026_14_NO_CAR | 2026-12-13T18:00 | 0.690 | +6.3 | 13.51 | 0/0 | event_lag/event_lag | 2026-12-08T12:31 | 1 | provisional |
| 2026_14_TB_BAL | 2026-12-13T18:00 | 0.593 | +3.1 | 13.51 | 0/0 | event_lag/event_lag | 2026-12-08T08:57 | 1 | provisional |
| 2026_14_TEN_DET | 2026-12-13T18:00 | 0.878 | +15.5 | 13.51 | 0/0 | event_lag/event_lag | 2026-12-08T09:11 | 1 | provisional |
| 2026_14_LAC_LV | 2026-12-13T21:05 | 0.672 | +6.1 | 13.51 | 0/0 | event_lag/event_lag | 2026-12-08T08:57 | 0 | provisional |
| 2026_14_LA_SF | 2026-12-13T21:25 | 0.657 | +5.0 | 13.51 | 0/0 | event_lag/event_lag | 2026-12-08T09:06 | 0 | provisional |
| 2026_14_NYG_SEA | 2026-12-13T21:25 | 0.758 | +8.8 | 13.51 | 0/0 | event_lag/event_lag | 2026-12-09T16:04 | 1 | provisional |
| 2026_14_BUF_GB | 2026-12-14T01:20 | 0.380 | -3.8 | 13.51 | 0/0 | event_lag/event_lag | 2026-12-08T12:29 | 1 | provisional |
| 2026_14_PIT_JAX | 2026-12-15T01:15 | 0.616 | +3.7 | 13.51 | 0/0 | event_lag/event_lag | 2026-12-08T16:08 | 1 | provisional |
| 2026_15_SF_LAC | 2026-12-18T01:15 | 0.166 | -12.3 | 13.51 | 1/1 | event_lag/event_lag | 2026-12-08T09:06 | 0 | provisional |
| 2026_15_SEA_PHI | 2026-12-19T22:00 | 0.289 | -7.0 | 13.51 | 1/1 | event_lag/event_lag | 2026-12-09T16:04 | 1 | provisional |
| 2026_15_CHI_BUF | 2026-12-20T01:20 | 0.613 | +3.6 | 13.51 | 1/1 | event_lag/event_lag | 2026-12-08T12:29 | 1 | provisional |
| 2026_15_ATL_WAS | 2026-12-20T18:00 | 0.648 | +4.7 | 13.51 | 1/1 | event_lag/event_lag | 2026-12-08T09:11 | 1 | provisional |
| 2026_15_BAL_PIT | 2026-12-20T18:00 | 0.724 | +7.5 | 13.51 | 1/1 | event_lag/event_lag | 2026-12-08T16:08 | 1 | provisional |
| 2026_15_CIN_CAR | 2026-12-20T18:00 | 0.461 | -1.2 | 13.51 | 1/1 | event_lag/event_lag | 2026-12-08T12:31 | 1 | provisional |
| 2026_15_CLE_NYG | 2026-12-20T18:00 | 0.593 | +2.9 | 13.51 | 1/1 | event_lag/event_lag | 2026-12-08T09:20 | 0 | provisional |
| 2026_15_IND_TEN | 2026-12-20T18:00 | 0.483 | -0.4 | 13.51 | 1/1 | event_lag/event_lag | 2026-12-08T08:55 | 1 | provisional |
| 2026_15_JAX_HOU | 2026-12-20T18:00 | 0.462 | -0.9 | 13.51 | 1/1 | event_lag/event_lag | 2026-12-08T16:08 | 1 | provisional |
| 2026_15_MIA_GB | 2026-12-20T18:00 | 0.825 | +12.0 | 13.51 | 1/1 | event_lag/event_lag | 2026-12-08T12:00 | 1 | provisional |
| 2026_15_NO_TB | 2026-12-20T18:00 | 0.667 | +5.5 | 13.51 | 1/1 | event_lag/event_lag | 2026-12-08T09:13 | 1 | provisional |
| 2026_15_NYJ_ARI | 2026-12-20T21:05 | 0.576 | +2.8 | 13.51 | 0/1 | event_lag/event_lag | 2026-12-08T12:08 | 0 | provisional |
| 2026_15_DAL_LA | 2026-12-20T21:25 | 0.739 | +8.1 | 13.51 | 1/0 | event_lag/event_lag | 2026-12-09T16:04 | 0 | provisional |
| 2026_15_DEN_LV | 2026-12-20T21:25 | 0.284 | -6.9 | 13.51 | 1/1 | event_lag/event_lag | 2026-12-08T12:00 | 0 | provisional |
| 2026_15_DET_MIN | 2026-12-21T01:20 | 0.550 | +2.0 | 13.51 | 1/1 | event_lag/event_lag | 2026-12-08T12:31 | 0 | provisional |
| 2026_15_NE_KC | 2026-12-22T01:15 | 0.625 | +3.9 | 13.51 | 1/1 | event_lag/event_lag | 2026-12-08T12:29 | 1 | provisional |
| 2026_16_HOU_PHI | 2026-12-25T01:15 | 0.427 | -2.2 | 13.51 | 2/2 | event_lag/event_lag | 2026-12-08T16:08 | 1 | provisional |
| 2026_16_GB_CHI | 2026-12-25T18:00 | 0.717 | +7.3 | 13.51 | 2/2 | event_lag/event_lag | 2026-12-08T09:13 | 1 | provisional |
| 2026_16_BUF_DEN | 2026-12-25T21:30 | 0.471 | -0.9 | 13.51 | 2/2 | event_lag/event_lag | 2026-12-08T12:29 | 1 | provisional |
| 2026_16_LA_SEA | 2026-12-26T01:15 | 0.610 | +3.6 | 13.51 | 2/2 | event_lag/event_lag | 2026-12-09T16:04 | 1 | provisional |
| 2026_16_ARI_NO | 2026-12-27T18:00 | 0.596 | +3.2 | 13.51 | 2/1 | event_lag/event_lag | 2026-12-08T12:08 | 1 | provisional |
| 2026_16_CAR_PIT | 2026-12-27T18:00 | 0.707 | +6.8 | 13.51 | 2/2 | event_lag/event_lag | 2026-12-08T16:08 | 1 | provisional |
| 2026_16_CIN_IND | 2026-12-27T18:00 | 0.321 | -5.7 | 13.51 | 2/2 | event_lag/event_lag | 2026-12-08T09:20 | 0 | provisional |
| 2026_16_CLE_BAL | 2026-12-27T18:00 | 0.502 | +0.2 | 13.51 | 2/2 | event_lag/event_lag | 2026-12-08T09:20 | 1 | provisional |
| 2026_16_LAC_MIA | 2026-12-27T18:00 | 0.534 | +0.9 | 13.51 | 2/2 | event_lag/event_lag | 2026-12-08T12:00 | 1 | provisional |
| 2026_16_NE_NYJ | 2026-12-27T18:00 | 0.312 | -6.0 | 13.51 | 2/2 | event_lag/event_lag | 2026-12-08T12:29 | 0 | provisional |
| 2026_16_TB_ATL | 2026-12-27T18:00 | 0.473 | -0.6 | 13.51 | 2/2 | event_lag/event_lag | 2026-12-08T09:11 | 0 | provisional |
| 2026_16_WAS_MIN | 2026-12-27T18:00 | 0.764 | +9.3 | 13.51 | 2/2 | event_lag/event_lag | 2026-12-08T12:31 | 0 | provisional |
| 2026_16_TEN_LV | 2026-12-27T21:05 | 0.693 | +6.5 | 13.51 | 2/2 | event_lag/event_lag | 2026-12-08T08:55 | 0 | provisional |
| 2026_16_SF_KC | 2026-12-27T21:25 | 0.452 | -1.6 | 13.51 | 2/2 | event_lag/event_lag | 2026-12-08T09:06 | 1 | provisional |
| 2026_16_JAX_DAL | 2026-12-28T01:20 | 0.361 | -4.2 | 13.51 | 1/2 | event_lag/event_lag | 2026-12-09T16:04 | 0 | provisional |
| 2026_16_NYG_DET | 2026-12-29T01:15 | 0.737 | +8.2 | 13.51 | 2/2 | event_lag/event_lag | 2026-12-08T09:11 | 1 | provisional |
| 2026_17_BAL_CIN | 2027-01-01T01:15 | 0.713 | +7.2 | 13.51 | 3/3 | event_lag/event_lag | 2026-12-08T09:20 | 1 | provisional |
| 2026_17_BUF_MIA | 2027-01-03T18:00 | 0.135 | -14.3 | 13.51 | 3/3 | event_lag/event_lag | 2026-12-08T12:29 | 1 | provisional |
| 2026_17_DEN_NE | 2027-01-03T18:00 | 0.505 | +0.1 | 13.51 | 3/3 | event_lag/event_lag | 2026-12-08T12:29 | 1 | provisional |
| 2026_17_IND_CLE | 2027-01-03T18:00 | 0.714 | +7.1 | 13.51 | 3/3 | event_lag/event_lag | 2026-12-08T09:20 | 1 | provisional |
| 2026_17_KC_LAC | 2027-01-03T18:00 | 0.217 | -9.6 | 13.51 | 3/3 | event_lag/event_lag | 2026-12-08T08:57 | 0 | provisional |
| 2026_17_LA_TB | 2027-01-03T18:00 | 0.370 | -4.2 | 13.51 | 3/3 | event_lag/event_lag | 2026-12-08T08:57 | 1 | provisional |
| 2026_17_MIN_NYJ | 2027-01-03T18:00 | 0.278 | -7.4 | 13.51 | 3/3 | event_lag/event_lag | 2026-12-08T12:31 | 0 | provisional |
| 2026_17_NO_ATL | 2027-01-03T18:00 | 0.589 | +3.0 | 13.51 | 3/3 | event_lag/event_lag | 2026-12-08T09:13 | 0 | provisional |
| 2026_17_NYG_DAL | 2027-01-03T18:00 | 0.497 | +0.2 | 13.51 | 2/3 | event_lag/event_lag | 2026-12-09T16:04 | 0 | provisional |
| 2026_17_PIT_TEN | 2027-01-03T18:00 | 0.250 | -8.5 | 13.51 | 3/3 | event_lag/event_lag | 2026-12-08T16:08 | 1 | provisional |
| 2026_17_SEA_CAR | 2027-01-03T18:00 | 0.348 | -4.9 | 13.51 | 3/3 | event_lag/event_lag | 2026-12-09T16:04 | 1 | provisional |
| 2026_17_WAS_JAX | 2027-01-03T18:00 | 0.761 | +9.0 | 13.51 | 3/3 | event_lag/event_lag | 2026-12-08T09:13 | 1 | provisional |
| 2026_17_LV_ARI | 2027-01-03T21:05 | 0.495 | +0.0 | 13.51 | 2/3 | event_lag/event_lag | 2026-12-08T12:08 | 0 | provisional |
| 2026_17_DET_CHI | 2027-01-03T21:25 | 0.632 | +4.4 | 13.51 | 3/3 | event_lag/event_lag | 2026-12-08T09:13 | 1 | provisional |
| 2026_17_PHI_SF | 2027-01-04T01:20 | 0.854 | +13.6 | 13.51 | 3/3 | event_lag/event_lag | 2026-12-08T12:08 | 0 | provisional |
| 2026_17_HOU_GB | 2027-01-05T01:15 | 0.590 | +2.8 | 13.51 | 3/3 | event_lag/event_lag | 2026-12-08T16:08 | 1 | provisional |
| 2026_18_ATL_CAR | 2027-01-10T18:00 | 0.656 | +5.1 | 13.51 | 4/4 | event_lag/event_lag | 2026-12-08T12:31 | 1 | provisional |
| 2026_18_CHI_MIN | 2027-01-10T18:00 | 0.472 | -0.6 | 13.51 | 4/4 | event_lag/event_lag | 2026-12-08T12:31 | 0 | provisional |
| 2026_18_CLE_CIN | 2027-01-10T18:00 | 0.680 | +6.0 | 13.51 | 4/4 | event_lag/event_lag | 2026-12-08T09:20 | 1 | provisional |
| 2026_18_DAL_WAS | 2027-01-10T18:00 | 0.564 | +2.1 | 13.51 | 4/3 | event_lag/event_lag | 2026-12-09T16:04 | 1 | provisional |
| 2026_18_DET_GB | 2027-01-10T18:00 | 0.445 | -1.6 | 13.51 | 4/4 | event_lag/event_lag | 2026-12-08T09:13 | 1 | provisional |
| 2026_18_JAX_IND | 2027-01-10T18:00 | 0.256 | -8.0 | 13.51 | 4/4 | event_lag/event_lag | 2026-12-08T09:13 | 0 | provisional |
| 2026_18_LAC_DEN | 2027-01-10T18:00 | 0.848 | +13.5 | 13.51 | 4/4 | event_lag/event_lag | 2026-12-08T12:00 | 1 | provisional |
| 2026_18_LV_KC | 2027-01-10T18:00 | 0.792 | +10.5 | 13.51 | 4/4 | event_lag/event_lag | 2026-12-05T16:03 | 1 | provisional |
| 2026_18_MIA_NE | 2027-01-10T18:00 | 0.830 | +12.4 | 13.51 | 4/4 | event_lag/event_lag | 2026-12-08T12:29 | 1 | provisional |
| 2026_18_NYJ_BUF | 2027-01-10T18:00 | 0.876 | +15.2 | 13.51 | 4/4 | event_lag/event_lag | 2026-12-08T12:29 | 1 | provisional |
| 2026_18_PHI_NYG | 2027-01-10T18:00 | 0.649 | +4.9 | 13.51 | 4/4 | event_lag/event_lag | 2026-12-08T12:08 | 0 | provisional |
| 2026_18_PIT_BAL | 2027-01-10T18:00 | 0.386 | -3.4 | 13.51 | 4/4 | event_lag/event_lag | 2026-12-08T16:08 | 1 | provisional |
| 2026_18_SEA_LA | 2027-01-10T18:00 | 0.500 | +0.3 | 13.51 | 4/4 | event_lag/event_lag | 2026-12-09T16:04 | 0 | provisional |
| 2026_18_SF_ARI | 2027-01-10T18:00 | 0.160 | -12.6 | 13.51 | 3/4 | event_lag/event_lag | 2026-12-08T12:08 | 0 | provisional |
| 2026_18_TB_NO | 2027-01-10T18:00 | 0.433 | -1.8 | 13.51 | 4/4 | event_lag/event_lag | 2026-12-08T09:13 | 1 | provisional |
| 2026_18_TEN_HOU | 2027-01-10T18:00 | 0.798 | +10.9 | 13.51 | 4/4 | event_lag/event_lag | 2026-12-08T16:08 | 1 | provisional |

## One entry in full (as it would be recorded)

```json
{
 "prediction": {
  "as_of": "2026-12-09T18:45:42.000000Z",
  "code_commit": "6fdba38321edc9647b38915c21eec8e3a3e56f4a",
  "cutoff": "asof",
  "cutoff_utc": "2026-12-09T18:45:42.000000Z",
  "data_horizon": "2026-12-09T18:45:42.000000Z",
  "data_snapshot_id": "snap-55b02cb76ac5a6f5",
  "degraded": [
   "29 input record(s) rely on a fallback (estimated) availability time"
  ],
  "evidence_tier": "baseline",
  "factors": [
   {
    "name": "elo_diff",
    "note": "",
    "unit": "logit",
    "value": -0.24440891358210018
   },
   {
    "name": "rest_diff",
    "note": "",
    "unit": "logit",
    "value": -0.0009201663238660483
   },
   {
    "name": "neutral_site",
    "note": "",
    "unit": "logit",
    "value": 0.0009477162044431706
   },
   {
    "name": "is_playoff",
    "note": "",
    "unit": "logit",
    "value": -0.0022703253329967254
   },
   {
    "name": "div_game",
    "note": "",
    "unit": "logit",
    "value": 0.03610426069999087
   },
   {
    "name": "indoor_prior",
    "note": "",
    "unit": "logit",
    "value": 0.007141449452083874
   },
   {
    "name": "missing:indoor_prior",
    "note": "",
    "unit": "logit",
    "value": 0.0007907022722656216
   }
  ],
  "feature_hash": "2c6d0b054e8f1701",
  "game_id": "2026_14_MIN_NE",
  "games_ahead_away": 0,
  "games_ahead_home": 0,
  "is_official": false,
  "issued_at": "2026-12-10T14:24:03.422143Z",
  "kickoff_utc": "2026-12-11T01:15:00.000000Z",
  "margin_mean": 0.6564519614573925,
  "margin_sd": 13.506736393796972,
  "max_input_known_at": "2026-12-08T12:31:08.000000Z",
  "model_id": "mdl-af84bea4ab0af6973ade",
  "model_name": "B0",
  "model_version": "p3.live_b0.1",
  "p_home_win": 0.5210775860212011,
  "prediction_id": "prv-8dcc84cf3597ace36987",
  "projection": false,
  "role": "primary",
  "schema_version": 2,
  "snapshot_created_at": "2026-12-09T19:31:25.000000Z",
  "status": "provisional",
  "witness_snapshot_id": null
 },
 "provenance_summary": {
  "bases_allowed": true,
  "elo_bases": {
   "rule_event_lag": 2
  },
  "elo_stale": {
   "away": 0,
   "home": 0
  },
  "estimated_input_records": 29,
  "excluded_post_as_of_records_present_in_snapshot": 0,
  "history_games": 7469,
  "indoor_prior_records": 224,
  "max_input_known_at": "2026-12-08T12:31:08.000000Z",
  "schedule_witness_reason": "no_witness_snapshot",
  "schedule_witnessed": false
 }
}
```
