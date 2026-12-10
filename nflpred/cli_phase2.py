"""`nflpred phase2 ...` subcommands: thin wrappers only. All logic lives in library modules, which never import this file."""
from __future__ import annotations

import json


def register(sub) -> None:
    p = sub.add_parser("phase2", help="Phase 2: point-in-time prediction engine")
    ps = p.add_subparsers(dest="phase2_cmd", required=True)
    a = ps.add_parser("availability", help="write the prior-result availability report (experiments/phase2/)")
    a.set_defaults(fn=cmd_availability)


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
