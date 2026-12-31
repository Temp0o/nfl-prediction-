"""What has to survive between runs on a machine that starts empty (a GitHub runner).

Everything can be downloaded again except one thing: WHEN we first saw each injury-report row. The source gives no times for 2025 on, so our own first sighting is the
only honest "known by" time. The existing first-seen record (`nflpred.data.ledger`) makes it by comparing a new injury file with the previous copy, so the previous
copy and the record are kept in the repository (`experiments/live/injuries/`) and put back before the next download.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from ..config import Config
from ..data.settings import DataCfg

LEDGER = "injury_rows.jsonl"


def folder(cfg: Config) -> Path:
    return cfg.paths.root / "experiments" / "live"


def _pairs(cfg: Config, dcfg: DataCfg, season: int) -> list[tuple[Path, Path]]:
    """(kept copy, place in the data folder)"""
    keep, raw = folder(cfg) / "injuries", dcfg.raw_dir / "injuries"
    name = f"injuries_{season}.csv"
    return [(keep / name, raw / name), (keep / f"{name}.meta.json", raw / f"{name}.meta.json"), (keep / LEDGER, dcfg.ledger_dir / LEDGER)]


def extends(longer: Path, shorter: Path) -> bool:
    """True when `longer` starts with exactly the bytes of `shorter`: an append-only record may only grow."""
    if not shorter.exists():
        return True
    return longer.exists() and longer.read_bytes().startswith(shorter.read_bytes())


def restore(cfg: Config, dcfg: DataCfg, season: int) -> str:
    """Put the kept injury file and first-seen record back. A data folder that already has a longer record is left alone."""
    pairs = _pairs(cfg, dcfg, season)
    if not all(k.exists() for k, _ in pairs):
        return "nothing kept for this season yet"
    ledger_kept, ledger_here = pairs[2]
    if ledger_here.exists() and extends(ledger_here, ledger_kept):
        return "the data folder already has this record"
    if ledger_here.exists() and not extends(ledger_kept, ledger_here):
        raise ValueError(f"{ledger_here} and the kept record {ledger_kept} disagree: neither continues the other. Nothing was changed")
    for kept, here in pairs:
        here.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(kept, here)
    return "restored"


def save(cfg: Config, dcfg: DataCfg, season: int) -> str:
    """Keep the current injury file and the first-seen record. Refuses a record that does not continue the kept one."""
    pairs = _pairs(cfg, dcfg, season)
    raw, meta, ledger = (here for _, here in pairs)
    if not raw.exists() or not meta.exists():
        return "no injury file to keep"
    kept_ledger = pairs[2][0]
    if kept_ledger.exists() and not extends(ledger, kept_ledger):
        raise ValueError("the first-seen record no longer continues the kept one; nothing was changed")
    json.loads(meta.read_text())
    for kept, here in pairs:
        kept.parent.mkdir(parents=True, exist_ok=True)
        if here.exists():
            shutil.copyfile(here, kept)
        elif kept.name == LEDGER and not kept.exists():
            kept.write_text("")                                  # first copy of a season: nothing has a known time yet
    return "kept"
