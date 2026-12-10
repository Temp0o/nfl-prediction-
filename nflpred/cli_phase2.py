"""`nflpred phase2 ...` subcommands: thin wrappers only. All logic lives in library modules, which never import this file."""
from __future__ import annotations

import json


def register(sub) -> None:
    p = sub.add_parser("phase2", help="Phase 2: point-in-time prediction engine")
    ps = p.add_subparsers(dest="phase2_cmd", required=True)
    a = ps.add_parser("availability", help="write the prior-result availability report (experiments/phase2/)")
    a.set_defaults(fn=cmd_availability)
    t = ps.add_parser("tune-ratings", help="score the pre-registered rating grids on the TUNE window (2009-2015) only")
    t.set_defaults(fn=cmd_tune_ratings)
    c = ps.add_parser("confirm-ratings", help="score the FROZEN ratings against Elo on the CONFIRM window (2016-2021), rating level only")
    c.set_defaults(fn=cmd_confirm_ratings)
    sc = ps.add_parser("screen", help="screen the DECLARED feature-group family on the tune window, confirm survivors on the confirm window")
    sc.add_argument("--placebo", type=int, default=None, metavar="SEED", help="shuffle outcomes within season first; a sound pipeline keeps nothing")
    sc.set_defaults(fn=cmd_screen)
    q = ps.add_parser("qb-calibration", help="Step 6 gate: score the expected-starter probabilities against the actual starters (labels only)")
    q.set_defaults(fn=cmd_qb_calibration)
    d = ps.add_parser("features-doc", help="regenerate docs/FEATURES.md from the feature registry and the recorded screening decision")
    d.set_defaults(fn=cmd_features_doc)


def cmd_availability(a, cfg) -> int:
    from .data.pregame import PregameData
    from .data.settings import load_data_cfg
    from .features import availability as av
    from .features.config import load_phase2_config

    p2 = load_phase2_config()
    pg = PregameData(cfg, load_data_cfg(cfg))
    rep = av.gap_report(pg.table("dim_game"), cfg.asof, p2)
    out = cfg.paths.experiments / "phase2"
    out.mkdir(parents=True, exist_ok=True)
    (out / "availability_report.md").write_text(av.render_markdown(rep))
    print(f"wrote {out / 'availability_report.md'}")
    print(av.render_markdown(rep))
    return 0


def cmd_tune_ratings(a, cfg) -> int:
    from .evaluation import rating_study as rs
    from .features.config import load_phase2_config

    p2 = load_phase2_config()
    dg, tg = rs.load_inputs(cfg)
    res = rs.tune_all(cfg, p2, dg, tg)
    out = cfg.paths.experiments / "phase2"
    out.mkdir(parents=True, exist_ok=True)
    md = rs.render_tuning_markdown(res, p2)
    (out / "rating_tuning.md").write_text(md)
    json.dump({fam: {"best": {k: (float(v) if not isinstance(v, str) else v) for k, v in d["best"].items()}}
               for fam, d in res["families"].items()} | {"n_configs": res["n_configs"], "phase2_config_hash": p2.hash()},
              open(out / "rating_tuning_best.json", "w"), indent=2, sort_keys=True)
    print(md)
    return 0


def cmd_confirm_ratings(a, cfg) -> int:
    from .evaluation import rating_study as rs
    from .features.config import load_phase2_config

    p2 = load_phase2_config()
    dg, tg = rs.load_inputs(cfg)
    res = rs.confirm_ratings(cfg, p2, dg, tg)
    out = cfg.paths.experiments / "phase2"
    out.mkdir(parents=True, exist_ok=True)
    md = rs.render_confirm_markdown(res)
    (out / "rating_confirm.md").write_text(md)
    print(md)
    return 0


def cmd_screen(a, cfg) -> int:
    from .data.snapshot import SnapshotStore
    from .evaluation import phase2_suite as S
    from .evaluation import rating_study as rs
    from .evaluation.baseline_suite import load_frame, load_golden
    from .features.config import load_phase2_config

    p2 = load_phase2_config()
    try:
        S.require_complete_family(p2.screening_family)
    except S.FamilyIncomplete as e:
        print(f"refusing to run: {e}")
        return 2
    from .evaluation import qb_study as QS

    dg, tg = rs.load_inputs(cfg)
    qg, inj = QS.load_qb_inputs(cfg)
    v0_frame = load_frame(SnapshotStore(cfg.paths.store, cfg.paths.manifests), load_golden()["meta"]["snapshot_id"])
    fn = S.make_frame_fn(cfg, p2, dg, tg, p2.screening_family, qb_game=qg, injuries=inj)
    res = S.run_screening(cfg, p2, fn, v0_frame=v0_frame, placebo_seed=a.placebo, log=a.placebo is None)
    out = cfg.paths.experiments / "phase2"
    out.mkdir(parents=True, exist_ok=True)
    stem = "screening_placebo" if a.placebo is not None else "screening"
    md = S.render_markdown(res, p2)
    (out / f"{stem}.md").write_text(md)
    json.dump({"K": res["K"], "family": list(res["family"]), "passed_screening": res["passed_screening"], "kept": res["kept"],
               "placebo": res["placebo"], "frame_hash": res["frame_hash"], "phase2_config_hash": p2.hash(),
               "variants_total_logged": res["variants_total_logged"], "corroboration": res["corroboration"]},
              open(out / f"{stem}_decision.json", "w"), indent=2, sort_keys=True)
    print(md)
    return 0


def cmd_qb_calibration(a, cfg) -> int:
    from .evaluation import qb_study as QS
    from .evaluation import rating_study as rs
    from .features.config import load_phase2_config

    p2 = load_phase2_config()
    dg, _ = rs.load_inputs(cfg)
    qg, inj = QS.load_qb_inputs(cfg)
    res = QS.run_gate(cfg, p2, dg, qg, inj)
    out = cfg.paths.experiments / "phase2"
    out.mkdir(parents=True, exist_ok=True)
    md = QS.render_markdown(res)
    (out / "qb_calibration.md").write_text(md)
    json.dump({"gate": res["gate"], "pass": res["pass"], "phase2_config_hash": p2.hash()}, open(out / "qb_calibration_decision.json", "w"), indent=2, sort_keys=True)
    print(md)
    return 0 if res["pass"] else 3


def cmd_features_doc(a, cfg) -> int:
    from pathlib import Path

    from .features import docs

    root = Path(cfg.paths.data).resolve().parent
    path = root / "docs" / "FEATURES.md"
    path.write_text(docs.render(root), encoding="utf-8")
    print(f"wrote {path}")
    return 0
