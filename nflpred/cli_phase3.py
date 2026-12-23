"""`nflpred phase3 ...` subcommands: thin wrappers only. All logic lives in library modules, which never import this file."""
from __future__ import annotations

import json


def register(sub) -> None:
    p = sub.add_parser("phase3", help="Phase 3: live prediction serving (artifact fit, G1 report); `nflpred predict` writes the ledgers")
    ps = p.add_subparsers(dest="phase3_cmd", required=True)
    f = ps.add_parser("fit-live", help="fit the frozen B0 pair once on seasons < target season and save the artifact (fitting only; nothing is scored)")
    f.add_argument("--snapshot", required=True)
    f.add_argument("--target-season", type=int, required=True, help="the season the model will serve; it is fitted on the seasons before it")
    f.add_argument("--model", choices=("B0", "B0+F1_score_ridge"), default="B0",
                   help="which frozen specification to fit: the official baseline B0 (default) or the frozen shadow B0+F1_score_ridge")
    f.add_argument("--dry-run", action="store_true", help="fit and print the parameter hash without saving or requiring a clean tree")
    f.set_defaults(fn=cmd_fit_live)
    g = ps.add_parser("g1-report", help="read-only provisional pass over the unplayed games, written as a review report (not a ledger)")
    g.add_argument("--snapshot", required=True)
    g.add_argument("--model", required=True, help="model_id of a saved artifact")
    g.set_defaults(fn=cmd_g1_report)
    t = ps.add_parser("tune-study", help="S5: baselines, T1 grid, B0 margin, joint distribution and dependence on the TUNE window only (2009-2015); writes the G3 report. "
                                          "The confirm window is never touched.")
    t.add_argument("--placebos", type=int, default=None, help="margin placebo permutations (default: config [placebo] margin_permutations)")
    t.add_argument("--placebos-total", type=int, default=None, help="totals placebo permutations (default: config [placebo] totals_permutations)")
    t.add_argument("--workers", type=int, default=1, help="processes for the totals placebos (independent, seeded permutations: the result does not depend on it); set OPENBLAS_NUM_THREADS=1 when > 1; a pool that does not finish within 12 hours is stopped with an error")
    t.set_defaults(fn=cmd_tune_study)
    r = ps.add_parser("render-report", help="re-render the S5 tune report text from the saved tune_results.json: no scoring, no authorisation, reads nothing but the saved numbers")
    r.add_argument("--name", default="s5")
    r.set_defaults(fn=cmd_render_report)


def _setup(a, cfg):
    from .data.settings import load_data_cfg
    from .data.snapshot import SnapshotStore
    from .phase3_config import load_phase3_config
    from .serving import runner
    store = SnapshotStore(cfg.paths.store, cfg.paths.manifests)
    run = runner.load_run_inputs(cfg, store, a.snapshot, load_data_cfg(cfg).raw_dir)
    return store, run, load_phase3_config(), cfg.paths.experiments / "models"


def season_not_finished(dim_game, season: int) -> str | None:
    """None if `season` is complete (its Super Bowl has a result), else why not. A model fitted before then would silently miss the rest of the season."""
    sb = dim_game[(dim_game["season"] == season) & (dim_game["game_type"] == "SB")]
    if len(sb) and sb["home_score"].notna().all():
        return None
    return f"season {season} is not complete in this snapshot (no Super Bowl result)"


def cmd_fit_live(a, cfg) -> int:
    from .data.asof import LeakageError
    from .serving import registry, runner
    store, run, p3, models = _setup(a, cfg)
    unfinished = season_not_finished(run.dim_game, a.target_season - 1)
    if unfinished:                                    # a dry run too: the fit cannot succeed on a season that is still being played
        print(f"refused: {unfinished}: refresh the data after the Super Bowl, make a new snapshot and fit again")
        return 1
    commit = runner.code_commit(cfg, require_clean=not a.dry_run)
    try:
        if a.model == "B0":
            art = runner.fit_live_artifact(cfg, p3, run, target_season=a.target_season, created_at=runner.utc_now(), commit=commit)
        else:
            from .serving import shadow_f1
            art = shadow_f1.fit_live_f1(cfg, p3, run, target_season=a.target_season, created_at=runner.utc_now(), commit=commit)
    except LeakageError as e:                          # typically: the last games were first seen by this very refresh, or are under 36 h old
        print(f"refused: {e}. If these are results newer than the data horizon: run `data update` again (two days after the Super Bowl at "
              "the earliest), rebuild, make a new snapshot and fit again")
        return 1
    print(f"model {art.model_id}  params {art.params_hash()}  seasons {art.train['first_season']}-{art.train['last_season']} "
          f"(n clf {art.train['n_classifier']}, n margin {art.train['n_margin']})  max training result known {art.train['max_known_at']}")
    print(f"modelled-missing features: {list(art.modelled_missing)}  margin sigma {art.margin['sigma']:.4f}")
    if a.dry_run:
        print("dry run: nothing saved")
        return 0
    print(f"saved {registry.save_artifact(models, art)}")
    return 0


def cmd_g1_report(a, cfg) -> int:
    from .serving import registry, report, runner
    store, run, p3, models = _setup(a, cfg)
    art = registry.load_artifact(models, a.model)
    commit = runner.code_commit(cfg, require_clean=False)
    issued = runner.utc_now()
    outcomes, extracts, meta = runner.provisional_pass(cfg, p3, run, store, art, issued_at=issued, commit=commit)
    text = report.render_g1(art, outcomes, extracts, meta, run.info)
    out = cfg.paths.experiments / "phase3" / "g1"
    out.mkdir(parents=True, exist_ok=True)
    (out / "g1_report.md").write_text(text)
    rows = [{"game_id": o.game_id, "status": o.status, "reasons": list(o.reasons),
             "prediction": None if o.prediction is None else o.prediction.to_dict(), "extract": extracts[o.game_id]} for o in outcomes.values()]
    (out / "g1_provisional.json").write_text(json.dumps({"note": "in-memory G1 review output; NOT a ledger; every entry is provisional",
                                                         "model_id": art.model_id, "rows": rows}, indent=1, sort_keys=True))
    print(text)
    print(f"wrote {out / 'g1_report.md'} and {out / 'g1_provisional.json'}")
    return 0


def cmd_tune_study(a, cfg) -> int:
    from .evaluation import phase3_report as R
    from .features.config import load_phase2_config
    from .phase3_config import load_phase3_config
    res = R.run_and_write(cfg, load_phase2_config(), load_phase3_config(), n_placebo=a.placebos, n_placebo_total=a.placebos_total, workers=a.workers)
    print(f"tune study complete: report and results in {res['report_dir']} (run {res['run_id']}); the confirm window was not touched")
    return 0


def cmd_render_report(a, cfg) -> int:
    from .evaluation import phase3_report as R
    out = R.render_saved(cfg, a.name)
    print(f"re-rendered {out / 'tune_report.md'} from the saved results")
    return 0
