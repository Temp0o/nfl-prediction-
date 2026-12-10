"""Raw data acquisition: conditional, atomic, and fully logged. Standard library only.

For every file: HEAD (ETag / Last-Modified / length) -> skip if unchanged -> download to a temp file -> verify ->
move the previous version to `_superseded/` (never deleted here) -> write a `.meta.json` sidecar -> append to the
ingest log. A replaced file triggers the first-seen ledger diff (see ledger.py).

`fetch_kind` is 'initial_load' for the first copy of a file and 'refresh' for a later replacement. The ledger and
result-availability rules depend on that distinction: only a *refresh* yields a real observed ingestion time.

Source checks (additive, Phase 3 decision D9-B): every SUCCESSFUL check of a file against its source is also appended to
`_source_checks.jsonl` (result `unchanged`, `same_content` or `downloaded`, the SHA-256 of the copy that was confirmed, the method and the
time). It records that the local copy matched the source at that time, i.e. how current the data are. It says NOTHING about when any record
first existed or became available: nothing in this module or in the availability rules reads it, and `fetch_kind`, the sidecars, the ingest
log and the processed tables are exactly what they were before it existed.
"""
from __future__ import annotations

import gzip
import json
import shutil
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from ..provenance import sha256_file, utc_now_iso
from .settings import DataCfg
from .sources import Item


class DownloadError(RuntimeError):
    pass


@dataclass(frozen=True)
class Head:
    status: int
    etag: str | None = None
    last_modified: str | None = None
    length: int | None = None


@dataclass
class Outcome:
    key: str
    action: str                 # downloaded | unchanged | same_content | absent | error
    fetch_kind: str | None = None
    detail: str = ""
    sha256: str | None = None
    bytes: int | None = None
    replaced: bool = False


@dataclass
class Report:
    outcomes: list[Outcome] = field(default_factory=list)

    def count(self, action: str) -> int:
        return sum(o.action == action for o in self.outcomes)

    def errors(self) -> list[Outcome]:
        return [o for o in self.outcomes if o.action == "error"]


# ---------------------------------------------------------------- HTTP (replaceable in tests)
def _request(url: str, method: str, cfg: DataCfg):
    req = urllib.request.Request(url, method=method, headers={"User-Agent": cfg.section("download")["user_agent"]})
    return urllib.request.urlopen(req, timeout=cfg.section("download")["timeout_seconds"])


def head(url: str, cfg: DataCfg) -> Head:
    try:
        with _request(url, "HEAD", cfg) as r:
            h = {k.lower(): v for k, v in r.headers.items()}
            ln = h.get("content-length")
            return Head(r.status, h.get("etag"), h.get("last-modified"), int(ln) if ln and ln.isdigit() else None)
    except urllib.error.HTTPError as e:
        if e.code in (403, 404, 410):  # missing / not yet published (GitHub answers 404 for absent assets)
            return Head(404 if e.code != 410 else 410)
        raise


def _download(url: str, dest: Path, cfg: DataCfg) -> int:
    n = 0
    with _request(url, "GET", cfg) as r, open(dest, "wb") as f:
        while block := r.read(1 << 20):
            f.write(block)
            n += len(block)
    return n


# ---------------------------------------------------------------- verification
def verify_file(path: Path, expected_length: int | None, name: str) -> None:
    size = path.stat().st_size
    if size == 0:
        raise DownloadError(f"{name}: downloaded file is empty")
    if expected_length is not None and size != expected_length:
        raise DownloadError(f"{name}: size {size} != Content-Length {expected_length} (truncated?)")
    if name.endswith(".gz"):
        try:
            with gzip.open(path, "rb") as g:
                while g.read(1 << 22):
                    pass
        except (OSError, EOFError) as e:
            raise DownloadError(f"{name}: corrupt gzip ({e})") from e
        opener = lambda: gzip.open(path, "rt", encoding="utf-8", errors="replace")
    else:
        opener = lambda: open(path, "rt", encoding="utf-8", errors="replace")
    if name.endswith((".csv", ".csv.gz")):
        with opener() as f:
            first = f.readline()
        if "," not in first or first.lstrip().startswith("<"):
            raise DownloadError(f"{name}: does not look like CSV (first line: {first[:60]!r})")


# ---------------------------------------------------------------- local state
def raw_path(cfg: DataCfg, item: Item) -> Path:
    return cfg.raw_dir / item.source.name / item.filename


def sidecar_path(p: Path) -> Path:
    return p.with_name(p.name + ".meta.json")


def read_sidecar(p: Path) -> dict | None:
    sc = sidecar_path(p)
    return json.loads(sc.read_text()) if sc.exists() else None


def append_log(cfg: DataCfg, entry: dict) -> None:
    cfg.ingest_log.parent.mkdir(parents=True, exist_ok=True)
    with open(cfg.ingest_log, "a") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")


def unchanged_method(local: dict | None, h: Head) -> str | None:
    """How the source proves the local copy is current: 'etag', 'last_modified+length', or None (cannot prove it)."""
    if not local:
        return None
    if h.etag and local.get("etag"):
        return "etag" if h.etag == local["etag"] else None
    if h.last_modified and h.length is not None:
        return "last_modified+length" if (h.last_modified == local.get("last_modified") and h.length == local.get("bytes")) else None
    return None


def _unchanged(local: dict | None, h: Head) -> bool:
    return unchanged_method(local, h) is not None


def append_check(cfg: DataCfg, entry: dict) -> None:
    """One line per successful source check. Single write per line so concurrent workers cannot interleave."""
    cfg.source_checks.parent.mkdir(parents=True, exist_ok=True)
    with open(cfg.source_checks, "a") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")


def supersede(cfg: DataCfg, item: Item, path: Path) -> Path:
    """Move the current version into _superseded/ (kept until an explicit prune)."""
    meta = read_sidecar(path) or {}
    tag = (meta.get("sha256") or sha256_file(path))[:12]
    stamp = (meta.get("fetched_at") or utc_now_iso()).replace(":", "").replace("-", "")
    dest = cfg.superseded_dir / item.source.name / f"{item.filename}.{stamp}.{tag}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(path), dest)
    if sidecar_path(path).exists():
        shutil.move(str(sidecar_path(path)), sidecar_path(dest))
    return dest


# ---------------------------------------------------------------- one item
def update_item(cfg: DataCfg, item: Item, *, force: bool = False, on_refresh=None, now: str | None = None) -> Outcome:
    """Bring one raw file up to date. `on_refresh(item, old_path, new_path, fetched_at)` is called after a
    replacement so the first-seen ledger can record what is new."""
    dest = raw_path(cfg, item)
    local = read_sidecar(dest) if dest.exists() else None
    attempts = cfg.section("download")["retries"]
    h = None
    for i in range(attempts):
        checked_at = now or utc_now_iso()        # taken BEFORE the request: the claim "matched at this time" is never later than the truth
        try:
            h = head(item.url, cfg)
            break
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            err = e
    if h is None:
        return Outcome(item.key, "error", detail=f"HEAD failed: {err}")
    if h.status in (404, 410):
        append_log(cfg, {"at": now or utc_now_iso(), "key": item.key, "action": "absent", "url": item.url})
        return Outcome(item.key, "absent", detail="not published at source")
    method = unchanged_method(local, h) if dest.exists() and not force else None
    if method is not None:
        append_check(cfg, {"at": checked_at, "key": item.key, "result": "unchanged", "method": method, "sha256": local.get("sha256"),
                           "etag": h.etag})
        return Outcome(item.key, "unchanged", sha256=local.get("sha256"), bytes=local.get("bytes"))

    tmp = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    for i in range(attempts):
        try:
            _download(item.url, tmp, cfg)
            verify_file(tmp, h.length, item.filename)
            break
        except (urllib.error.URLError, TimeoutError, ConnectionError, DownloadError) as e:
            tmp.unlink(missing_ok=True)
            err = e
    else:
        return Outcome(item.key, "error", detail=f"download failed after {attempts} attempts: {err}")

    sha = sha256_file(tmp)
    fetched_at = now or utc_now_iso()
    size = tmp.stat().st_size
    meta = {"url": item.url, "sha256": sha, "bytes": size, "etag": h.etag, "last_modified": h.last_modified,
            "fetched_at": fetched_at, "fetch_kind": "initial_load", "previous_sha256": None}
    if dest.exists():
        if local and local.get("sha256") == sha:  # re-published with identical bytes: record, do not supersede
            tmp.unlink()
            local.update({"etag": h.etag, "last_modified": h.last_modified, "checked_at": fetched_at})
            sidecar_path(dest).write_text(json.dumps(local, indent=2, sort_keys=True) + "\n")
            append_log(cfg, {"at": fetched_at, "key": item.key, "action": "same_content", "sha256": sha})
            append_check(cfg, {"at": fetched_at, "key": item.key, "result": "same_content", "method": "content_hash", "sha256": sha, "etag": h.etag})
            return Outcome(item.key, "same_content", sha256=sha, bytes=size)
        prev_sha = (local or {}).get("sha256") or sha256_file(dest)
        old = supersede(cfg, item, dest)
        meta.update({"fetch_kind": "refresh", "previous_sha256": prev_sha})
        tmp.replace(dest)
        sidecar_path(dest).write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
        if on_refresh:
            on_refresh(item, old, dest, fetched_at)
        replaced = True
    else:
        tmp.replace(dest)
        sidecar_path(dest).write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
        replaced = False
    append_log(cfg, {"at": fetched_at, "key": item.key, "action": "downloaded", "fetch_kind": meta["fetch_kind"],
                     "sha256": sha, "bytes": size, "previous_sha256": meta["previous_sha256"]})
    append_check(cfg, {"at": fetched_at, "key": item.key, "result": "downloaded", "method": "download", "sha256": sha, "etag": h.etag})
    return Outcome(item.key, "downloaded", fetch_kind=meta["fetch_kind"], sha256=sha, bytes=size, replaced=replaced)


# ---------------------------------------------------------------- many items
def update_all(cfg: DataCfg, items: list[Item], *, force: bool = False, on_refresh=None, progress=None) -> Report:
    """HEAD + download in a small thread pool. Ledger callbacks run in the calling thread, one at a time."""
    report = Report()
    pending_refresh: list[tuple] = []

    def collect(item, old, new, at):
        pending_refresh.append((item, old, new, at))

    def work(item: Item) -> Outcome:
        return update_item(cfg, item, force=force, on_refresh=collect if on_refresh else None)

    with ThreadPoolExecutor(max_workers=cfg.section("download")["workers"]) as ex:
        for out in ex.map(work, items):
            report.outcomes.append(out)
            if progress:
                progress(out)
    for item, old, new, at in pending_refresh:  # sequential: ledger files are append-only, single writer
        on_refresh(item, old, new, at)
    return report


# ---------------------------------------------------------------- explicit pruning of superseded versions
def list_superseded(cfg: DataCfg) -> dict[str, list[Path]]:
    out: dict[str, list[Path]] = {}
    base = cfg.superseded_dir
    if not base.exists():
        return out
    for p in sorted(base.rglob("*")):
        if p.is_file() and not p.name.endswith(".meta.json"):
            base_name = p.name.rsplit(".", 2)[0]
            out.setdefault(f"{p.parent.name}/{base_name}", []).append(p)
    return out


def prune_superseded(cfg: DataCfg, keep: int, yes: bool = False) -> list[tuple[Path, int]]:
    """Delete all but the newest `keep` superseded versions of each file. Dry run unless yes=True."""
    if keep < 0:
        raise ValueError("keep must be >= 0")
    doomed: list[tuple[Path, int]] = []
    for _, versions in list_superseded(cfg).items():
        versions = sorted(versions, key=lambda p: p.name.rsplit(".", 2)[1])  # fetched-at stamp, oldest first
        for p in versions[: max(0, len(versions) - keep)]:
            doomed.append((p, p.stat().st_size))
    if yes:
        for p, _ in doomed:
            p.unlink()
            sidecar_path(p).unlink(missing_ok=True)
    append_log(cfg, {"at": utc_now_iso(), "action": "prune_superseded" if yes else "prune_dry_run",
                     "keep": keep, "files": [str(p.name) for p, _ in doomed]})
    return doomed
