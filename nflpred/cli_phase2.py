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
