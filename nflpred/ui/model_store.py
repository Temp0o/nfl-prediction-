"""Fit QB2 for a season once, save it as plain numbers, and load it. A saved model is never refitted or overwritten."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from ..config import Config
from ..data.pregame import PregameData
from ..data.settings import load_data_cfg
from ..features import labels, pit
from ..features.availability import PHASE1_RULE
from ..features.config import load_phase2_config
from ..models import qb2
from ..provenance import sha256_file, stable_hash


def model_path(cfg: Config, season: int) -> Path:
    return cfg.paths.root / "experiments" / "qb2" / f"qb2_{season}.json"


def build_frame(cfg: Config, pg: PregameData | None = None, *, chart: bool = True):
    """(frame, context): QB2's inputs for every scheduled game at its final cutoff, from the tables on disk."""
    pg = pg or PregameData(cfg, load_data_cfg(cfg))
    ctx = pit.make_context(pg.table("dim_game"), "final", load_phase2_config(), cfg.asof, PHASE1_RULE, team_game=pg.table("team_game"),
                           qb_game=pg.table("qb_game"), injuries=pg.injuries_asof("final"))
    return qb2.build_frame(ctx, pg.depth_asof("final")[1] if chart else None), ctx


def fit_and_save(cfg: Config, season: int) -> Path:
    """Train on every season before `season`, 1999 on. Refuses to overwrite."""
    path = model_path(cfg, season)
    if path.exists():
        raise FileExistsError(f"{path} exists: a saved model is never replaced")
    dcfg = load_data_cfg(cfg)
    pg = PregameData(cfg, dcfg)
    frame, _ = build_frame(cfg, pg)
    dg = pg.table("dim_game")
    before = dg["season"].astype(int) < season
    done = dg.loc[before, "is_played"].fillna(False).astype(bool)
    if not done.all():
        raise ValueError(f"{int((~done).sum())} games before {season} have no result yet: finish the season and refresh the data first")
    train = labels.attach_labels(frame[frame["season"] < season], dg[before])
    model = qb2.fit(train, season, offset=True)
    body = json.loads(model.to_json())
    out = {"name": qb2.NAME, "version": qb2.VERSION, "model_id": f"qb2-{stable_hash(body, 12)}", "fitted_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "data_sha256": {n: sha256_file(dcfg.core_dir / f"{n}.csv.gz") for n in ("dim_game", "team_game", "qb_game", "injury_report", "depth_chart")}, "model": body}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x") as fh:
        fh.write(json.dumps(out, indent=1) + "\n")
    return path


def load(cfg: Config, season: int) -> tuple[qb2.Fitted, str]:
    path = model_path(cfg, season)
    if not path.exists():
        raise FileNotFoundError(f"no QB2 model for {season}: run `python -m nflpred ui fit --season {season}` once the {season - 1} season is complete")
    d = json.loads(path.read_text())
    if d["model_id"] != f"qb2-{stable_hash(d['model'], 12)}":
        raise ValueError(f"{path} was changed after it was saved")
    return qb2.Fitted.load(path), d["model_id"]
