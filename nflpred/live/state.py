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
SEED = "nothing_there_yet"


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


def _absent(cfg: Config, season: int) -> Path:
    return folder(cfg) / "injuries" / f"injuries_{season}.absent.json"


def _latest_header(cfg: Config) -> str | None:
    """The column names of the newest kept injury file."""
    kept = sorted((folder(cfg) / "injuries").glob("injuries_[0-9]*.csv"))
    return kept[-1].read_text(encoding="utf-8", errors="replace").splitlines()[0] if kept else None


def restore(cfg: Config, dcfg: DataCfg, season: int) -> str:
    """Put the kept injury file and first-seen record back. A data folder that already has a longer record is left alone.

    A new season: an earlier run noted that this season's file did not exist yet. Then a file with only column names stands in for "nothing was there", so that every row of
    the first real file gets the time we first saw it. Without such a note the first file's rows have no known time, as before.
    """
    (kept_csv, raw_csv), (kept_meta, raw_meta), (ledger_kept, ledger_here) = _pairs(cfg, dcfg, season)
    if not ledger_kept.exists():
        return "nothing kept yet"
    if ledger_here.exists() and not extends(ledger_here, ledger_kept) and not extends(ledger_kept, ledger_here):
        raise ValueError(f"{ledger_here} and the kept record {ledger_kept} disagree: neither continues the other. Nothing was changed")
    here_is_newer = ledger_here.exists() and extends(ledger_here, ledger_kept)
    if here_is_newer and raw_csv.exists():
        return "the data folder already has this record"
    todo = [] if here_is_newer else [(ledger_kept, ledger_here)]
    if kept_csv.exists() and kept_meta.exists():
        todo += [(kept_csv, raw_csv), (kept_meta, raw_meta)]
    for kept, here in todo:
        here.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(kept, here)
    if kept_csv.exists():
        return "restored"
    header = _latest_header(cfg)
    if _absent(cfg, season).exists() and header and not raw_csv.exists():
        raw_csv.parent.mkdir(parents=True, exist_ok=True)
        raw_csv.write_text(header + "\n", encoding="utf-8")
        raw_meta.write_text(json.dumps({"fetch_kind": SEED, "note": "no such file existed at the last check"}) + "\n")
        return "record restored; this season had no injury file at the last check"
    return "record restored; no injury file kept for this season yet"


def unseed(cfg: Config, dcfg: DataCfg, season: int) -> None:
    """Take the stand-in away again when the source still has no file, so that the tables are not built from it."""
    raw, meta = (here for _, here in _pairs(cfg, dcfg, season)[:2])
    if meta.exists() and json.loads(meta.read_text()).get("fetch_kind") == SEED:
        raw.unlink(missing_ok=True)
        meta.unlink()


def save(cfg: Config, dcfg: DataCfg, season: int, now: str | None = None) -> str:
    """Keep the current injury file and the first-seen record. Refuses a record that does not continue the kept one."""
    unseed(cfg, dcfg, season)
    pairs = _pairs(cfg, dcfg, season)
    raw, meta, ledger = (here for _, here in pairs)
    if not raw.exists() or not meta.exists():
        if now and _latest_header(cfg) and not pairs[0][0].exists():
            _absent(cfg, season).write_text(json.dumps({"season": season, "no_file_at": now}) + "\n")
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
    _absent(cfg, season).unlink(missing_ok=True)
    return "kept"
