# Architecture (approved)

Goal: an independent, well-calibrated NFL forecasting system that predicts winner + win probability, scores,
spread and total for every game, updates automatically, logs every prediction, and *measures* whether each
change helps. The betting market is a benchmark, never an input to the independent model.

## Decisions and rules
1. **Full play-by-play history (1999+)**, raw files kept outside git (`data/` is git-ignored).
2. **Package structure** `nflpred/` with tests, config, and separated data / features / models / evaluation / predictions.
3. **GitHub Actions** for scheduled updates (Phase 7), kept within free-tier limits.
4. **Dashboard later.** The backend emits structured predictions + factor explanations so a UI can be added cleanly;
   prediction quality has priority over UI.
5. **Market separation.** `ModelSpec.uses_market` flags any model touching betting data; `assert_independent`
   refuses it. Market-aware models exist only as benchmarks / stacking diagnostics.
6. **v0 is a permanent baseline.** `src/` is frozen (hash-guarded); `nflpred.models.baseline_v0` re-expresses it and is
   verified bit-for-bit against `tests/golden/baseline_v0.json`.
7. **Reproducibility.** Every run/prediction records code commit, model-spec hash, config hash and a content-addressed
   data snapshot id. Snapshot blobs are git-ignored; manifests (`experiments/snapshots/`) and run records
   (`experiments/runs/`) are committed.

Also: modular components that can be swapped independently, detailed experiment logs, minimal dependencies
(pandas, numpy, scikit-learn; pytest for dev), no premature optimisation, no speculative features.

## Evaluation protocol
- Splits (config/default.toml): warm-up 1999-2008 (never scored) | dev 2009-2021 | validation 2022-2023 |
  **2024-2025 (contaminated holdout)** | live 2026+. These two seasons were inspected during the v0 work, before any
  lockbox existed, so they are **contaminated** and are never treated as clean evidence; the live ledger is the only
  truly clean test. Phase 2 does not score them.
- Walk-forward: to predict season S, train on seasons < S only. `Splits.authorize` mints the only token the engine
  accepts, so the lockbox cannot be scored by accident; any lockbox contact is appended to `experiments/lockbox_access.jsonl`.
- Primary metrics: log loss of P(home win) and margin RMSE. Secondary: Brier, accuracy, calibration error.
  Uncertainty: cluster bootstrap by (season, week).
- **Promotion rule:** a change ships only if the paired 90% CI of the log-loss difference excludes zero on pooled
  dev + validation **and** it wins in >= 70% of seasons. Accuracy alone never justifies a change.
- Leakage tests run against every feature pipeline: shuffle test, replay test, and outcome-column check, each with a
  negative control.
- Statistical power: ~1,100 games to detect a 0.005 log-loss gain over a market-informed model; ~4,900 bets to prove a
  2-point edge over the 52.4% break-even. Do not chase gains smaller than the data can resolve.

## Phases
| Phase | Build | Status |
|---|---|---|
| 0 | Foundation: package, config, snapshots, as-of layer, walk-forward engine, metrics + bootstrap, leakage tests, lockbox guard, experiment log, v0 baseline reproduction | **done** |
| 1 | Data layer: full play-by-play, team-game + QB tables, snap counts, timestamped injuries, depth charts, players (see docs/PHASE1_PLAN.md, docs/DATA_SOURCES.md) | **done** |
| 2 | Point-in-time prediction engine: opponent-adjusted ratings (time-decayed ridge, pass/rush split), QB value + expected starter, evaluation upgrades, prediction/observation contracts (docs/PHASE2_PLAN.md, docs/PHASE2_REPORT.md). Screening kept no feature group; B0 stays the published baseline | **done** |
| 3 | Live prediction service and the joint (margin, total) distribution: as-of prediction engine with per-record provenance, model artifacts, append-only ledger, score baselines, Gaussian vs empirical residuals (docs/PHASE3_PLAN.md). Steps S0-S9 with gates G1-G4; S1 (as-of engine, provenance, artifact) passed G1; S2 (per-role hash-chained ledgers, `nflpred predict`, frozen shadow B0+F1, first provisional entries) built; G2 cleared with D9-B (source-check log, version 2 horizon) and D10 (`official_enabled = false`); the G2b eligibility review is written (`experiments/phase3/s2/g2b_report.md`) and approved with D11; G2c adds the estimated-availability bound (D12), the persistent missed-window record (D13) and the automation proposal (D14, `docs/PHASE3_AUTOMATION.md`, owner decisions recorded 2026-12-14, not implemented); windows held by D10 are not missed windows (D15, implemented in G2d: a hash-chained rollout marker and explicitly armed slates decide which windows are expected, closures are refused for held windows, and the audit reports them as held); official issuance is held and no rollout has started | **in progress (S2 built; official issuance held)** |
| 4 | Availability / injuries, weighted by player value | |
| 5 | Game model: margin + total -> scores, win probability, calibration, LightGBM challenger, blend | |
| 6 | Market layer: benchmarks, stacking diagnostic, pre-registered edge tests, line snapshots | |
| 7 | Automation (GitHub Actions) + append-only prediction ledger + champion/challenger | |
| 8 | Optional: weather, referees, simulation | |

Realistic targets (hypotheses, not promises): independent model log loss <= ~0.618 after Phase 3; within ~0.010 of the
market after Phase 5; totals within ~0.15 RMSE of the market. Stop rule: if the model phases together improve log loss by
< ~0.005 over v0, reassess before adding complexity. **Status of the stop rule:** effectively triggered at the end of Phase 2
(the K=10 screening kept no group; B0 tune-window log loss 0.6213 against v0_elo 0.6211, docs/PHASE2_REPORT.md). Phase 3 therefore does not try to improve the
classifier; it makes the existing B0 predictions auditable and adds the score distribution, and any candidate (F1) is held to the
rules in docs/PHASE3_PLAN.md sections 5 and 8.
