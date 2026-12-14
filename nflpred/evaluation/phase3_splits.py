"""Phase 3 window authorisation (docs/PHASE3_PLAN.md sections 6.3, 8.7, 10 and 14). Modelled on `phase2_splits`; the Phase 0 and Phase 2 guards are untouched.

What this adds on top of Phase 2:
  * a CONTEMPORANEOUS WINDOW-USE LOG (`experiments/phase3/window_use.jsonl`, append-only, HASH-CHAINED: every line carries the sha256 of the previous line). An
    `authorised` line is written, flushed and fsynced BEFORE a scoring token is returned; if it cannot be written the authorisation is refused. The log is read under
    an exclusive file lock, its chain is verified, and when the file is tracked by git it must be a byte-for-byte extension of the committed version, so truncating or
    editing a line (which would re-open a used window) is refused. The first write creates the file with the three `backfilled` register entries (W1-W3, section 8.1).
    The path is fixed by the configuration; there is no way to authorise against a different log.
  * GATES read from the committed `config/phase3.toml` ON DISK (never from a caller-supplied object):
        confirm      needs `g3_cleared = true` (the owner reviewed the tune report), a committed and unmodified gate file, a declared K3 comparison, and is used ONCE per comparison;
        validation   needs a registered candidate list of at most three, each candidate scored once, at most three distinct candidates in the whole life of the log;
        contaminated is the descriptive purpose only (D6): needs `contaminated_descriptive = true`, once, logged in the lockbox log as `pristine: false`, never selects anything.
  * a TOKEN BOUND TO ITS USE: `authorize` returns a `Phase3Scored` (a `ScoredSeasons` that also carries its window and, for confirm and validation, its comparison and
    candidates, minted only through a module-private capability). The Phase 3 consumers (`ResidualTable.scored_rows`, the market reader) accept nothing else, and a
    confirm or validation token works for the one comparison it was issued for. (A caller that forges Phase 0's token by hand is outside what Python can prevent; the
    AST tests in tests/test_phase3_architecture.py list every module allowed to mint one.)
  * the RESIDUAL-POOL purpose (section 6.3): warm-up seasons 2003..tune_start-1 may produce out-of-sample residuals that enter pools, and nothing else (`PoolSeasons`,
    a different type from `ScoredSeasons`, logged).
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from ..features.config import Phase2Cfg
from ..models.joint import ResidualPool
from ..phase3_config import Phase3Cfg, load_phase3_config
from ..provenance import git_info
from ..tracking import log_lockbox_access
from .phase2_splits import Phase2ScopeError, authorize_window as authorize_phase2
from .splits import _TOKEN, ScoredSeasons

WINDOW_USE_LOG = Path("experiments") / "phase3" / "window_use.jsonl"
GATE_FILE = "config/phase3.toml"

_BACKFILLED = (
    {"id": "W1", "window": "confirm", "purpose": "rating-level confirmation check (three frozen rating specifications vs Elo)", "involves_f1": True,
     "reference": "commit f2ef9db; experiments/phase2/rating_confirm.md; no run id exists", "result_inspected": True},
    {"id": "W2", "window": "confirm", "purpose": "starter-model calibration gate", "involves_f1": False,
     "reference": "experiments/phase2/qb_calibration.md; docs/PHASE2_PLAN.md section 15a", "result_inspected": True},
    {"id": "W3", "window": "tune+confirm", "purpose": "Phase 0 official_dev runs of the v0 models pooled over 2009-2021 (3,481 games)", "involves_f1": False,
     "reference": "experiments/runs/20261209T182005Z_*official_dev*, 20261209T182006Z_*official_dev*", "result_inspected": True},
)


class Phase3ScopeError(PermissionError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


# ------------------------------------------------------------------ the chained, locked, git-checked log
def _git_bytes(root: Path, *args: str) -> bytes | None:
    try:
        out = subprocess.run(["git", *args], cwd=root, capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


def _is_git_repo(root: Path) -> bool:
    return _git_bytes(root, "rev-parse", "--git-dir") is not None


def _line_hash(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()


def _parse_chain(text: str, path: Path) -> list[dict]:
    """Parse and verify a chained log. Every line must be valid JSON whose `prev` is the sha256 of the previous raw line (empty for the first)."""
    entries, prev = [], ""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    elif lines:
        raise Phase3ScopeError(f"{path}: the last line is not newline-terminated (a truncated write); refusing to authorise")
    for k, raw in enumerate(lines, 1):
        try:
            e = json.loads(raw)
        except json.JSONDecodeError as err:
            raise Phase3ScopeError(f"{path}: line {k} is not valid JSON ({err}); the window-use log is corrupt") from err
        if not isinstance(e, dict) or e.get("prev") != prev:
            raise Phase3ScopeError(f"{path}: line {k} breaks the hash chain; the window-use log was edited or truncated")
        entries.append(e)
        prev = _line_hash(raw)
    return entries


def read_log(path: Path) -> list[dict]:
    """The verified entries of a window-use log (empty if the file does not exist or is empty)."""
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return []
    return _parse_chain(p.read_text(), p)


class WindowLog:
    """The window-use log opened under an exclusive lock. `entries` are verified on open; `append` writes, flushes and fsyncs one chained line."""

    def __init__(self, cfg: Config):
        self.root = Path(cfg.paths.root)
        self.path = self.root / WINDOW_USE_LOG
        self._f = None
        self.entries: list[dict] = []
        self._prev = ""

    def __enter__(self) -> "WindowLog":
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._f = open(self.path, "a+")
            fcntl.flock(self._f, fcntl.LOCK_EX)
        except OSError as e:
            raise Phase3ScopeError(f"cannot open the window-use log {self.path}: {e}; scoring is refused without its authorisation line") from e
        try:
            self._f.seek(0)
            text = self._f.read()
            self._check_against_head(text)
            self.entries = _parse_chain(text, self.path) if text else []
            self._prev = _line_hash(text.split("\n")[-2]) if text else ""
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def _check_against_head(self, text: str) -> None:
        """A tracked log must extend the committed version byte for byte; an empty or missing log is refused if a non-empty one is committed."""
        if not _is_git_repo(self.root):
            return
        rel = WINDOW_USE_LOG.as_posix()
        if _git_bytes(self.root, "ls-files", "--error-unmatch", rel) is None:
            return                                                           # not tracked yet (the very first run): nothing to compare with
        head = _git_bytes(self.root, "show", f"HEAD:{rel}")
        if head and not text.encode().startswith(head):
            raise Phase3ScopeError(f"{self.path} is not an extension of its committed version: the window-use log was truncated or edited; refusing to authorise")

    def ensure_backfilled(self) -> None:
        if not self.entries:
            for b in _BACKFILLED:
                self.append({"event": "backfilled", "ts": _now(), **b})

    def append(self, entry: dict) -> None:
        raw = json.dumps({**entry, "prev": self._prev}, sort_keys=True, separators=(",", ":"))
        try:
            self._f.write(raw + "\n")
            self._f.flush()
            os.fsync(self._f.fileno())
        except OSError as e:
            raise Phase3ScopeError(f"cannot write the window-use log {self.path}: {e}; scoring is refused without its authorisation line") from e
        self.entries.append(json.loads(raw))
        self._prev = _line_hash(raw)

    def __exit__(self, *exc) -> None:
        if self._f is not None:
            try:
                fcntl.flock(self._f, fcntl.LOCK_UN)
            finally:
                self._f.close()
                self._f = None


# ------------------------------------------------------------------ gates, from the committed file
def _gate_config(cfg: Config, p3: Phase3Cfg) -> Phase3Cfg:
    """The configuration ON DISK; the one supplied must be identical, so an in-memory edit of the gates cannot open anything."""
    disk = load_phase3_config(Path(cfg.paths.root) / GATE_FILE)
    if disk.hash() != p3.hash():
        raise Phase3ScopeError(f"the Phase 3 configuration supplied differs from {GATE_FILE} on disk; gates are read from the file, never from a modified object")
    return disk


def _require_committed(cfg: Config, rel: str = GATE_FILE) -> None:
    """For the confirm and validation windows: the gate file must be tracked and identical to its committed version, so opening a window is an auditable commit."""
    root = Path(cfg.paths.root)
    if not _is_git_repo(root):
        raise Phase3ScopeError("cannot verify that the gate configuration is committed (not a git repository): the confirm and validation windows stay closed")
    if _git_bytes(root, "ls-files", "--error-unmatch", rel) is None:
        raise Phase3ScopeError(f"{rel} is not tracked by git: the gate configuration must be committed before a protected window is opened")
    status = _git_bytes(root, "status", "--porcelain", "--", rel)
    if status is None or status.strip():
        raise Phase3ScopeError(f"{rel} has uncommitted changes: commit the gate change (the owner's G3 record) before a protected window is opened")


def _require_declared(p3: Phase3Cfg, comparison: str | None) -> None:
    if comparison is None or comparison not in p3.family:
        raise Phase3ScopeError(f"{comparison!r} is not a declared K3 comparison {list(p3.family)}; a comparison must be declared in config/phase3.toml BEFORE it is run")


# ------------------------------------------------------------------ the token
_CAP = object()


@dataclass(frozen=True)
class Phase3Scored(ScoredSeasons):
    """A `ScoredSeasons` that is bound to its window and use. Minted only by `authorize` / `authorize_descriptive`."""
    window: str = ""
    comparison: str | None = None
    candidates: tuple[str, ...] = ()
    _cap: object = None


def require_phase3(tok, *, windows: tuple[str, ...] | None = None, comparison: str | None = None) -> Phase3Scored:
    """Consumers call this first. Refuses a Phase 0 / Phase 2 token, a forged one, the wrong window, and, for confirm and validation, any comparison but the issued one."""
    if not isinstance(tok, Phase3Scored) or tok._cap is not _CAP or tok._token is not _TOKEN:
        raise TypeError("this needs a Phase 3 scoring token from phase3_splits.authorize; a Phase 0 or Phase 2 token is not accepted")
    if windows is not None and tok.window not in windows:
        raise Phase3ScopeError(f"this analysis is not allowed on the {tok.window!r} window (allowed: {list(windows)})")
    if tok.window in ("confirm", "validation") and comparison != tok.comparison:
        raise Phase3ScopeError(f"the {tok.window} token was issued for the comparison {tok.comparison!r}, not {comparison!r}")
    return tok


def _mint(t: ScoredSeasons, window: str, comparison: str | None, candidates: tuple[str, ...]) -> Phase3Scored:
    return Phase3Scored(seasons=t.seasons, purpose=t.purpose, reason=t.reason, touches_lockbox=t.touches_lockbox, _token=t._token,
                        window=window, comparison=comparison, candidates=candidates, _cap=_CAP)


def authorize(cfg: Config, p2: Phase2Cfg, p3: Phase3Cfg, window: str, *, reason: str, comparison: str | None = None,
              candidates: tuple[tuple[str, str], ...] = (), live_through: int | None = None) -> Phase3Scored:
    """Authorise scoring of one window, log it first, and return the bound token. `comparison` must be a K3 comparison id for the confirm and validation windows;
    `candidates` is a tuple of (model_id, params_hash) pairs for validation."""
    if not reason:
        raise Phase3ScopeError("a reason is required to authorise scoring")
    if window == "contaminated":
        raise Phase3ScopeError("the contaminated seasons (2024-2025) have the descriptive purpose only, through `authorize_descriptive`; they never drive a scoring run here")
    disk = _gate_config(cfg, p3)
    gates = disk.raw.get("gates", {})
    cand_ids = tuple(f"{m}:{h}" for m, h in candidates)
    with WindowLog(cfg) as log:
        prior = log.entries
        if window == "tune":
            pass
        elif window == "confirm":
            if gates.get("g3_cleared") is not True:
                raise Phase3ScopeError("the confirm window is closed: the owner has not recorded G3 (the tune report review) in config/phase3.toml [gates] g3_cleared")
            _require_declared(disk, comparison)
            _require_committed(cfg)
            if any(e.get("event") == "authorised" and e.get("window") == "confirm" and e.get("comparison") == comparison for e in prior):
                raise Phase3ScopeError(f"the confirm window has already been authorised for the comparison {comparison!r}: it is used once per declared comparison")
        elif window == "validation":
            registered = list(gates.get("validation_candidates", []))
            if not registered or len(registered) > p2.max_validation_candidates:
                raise Phase3ScopeError(f"validation needs a registered frozen candidate list of 1 to {p2.max_validation_candidates} entries in config/phase3.toml [gates]")
            _require_declared(disk, comparison)
            _require_committed(cfg)
            if not cand_ids or any(i not in registered for i in cand_ids):
                raise Phase3ScopeError("every validation candidate must be on the registered list (model_id:params_hash)")
            used = {c for e in prior if e.get("event") == "authorised" and e.get("window") == "validation" for c in e.get("candidates", [])}
            for i in cand_ids:
                if i in used:
                    raise Phase3ScopeError(f"candidate {i} has already been scored on the validation window: once each")
            if len(used | set(cand_ids)) > p2.max_validation_candidates:
                raise Phase3ScopeError(f"at most {p2.max_validation_candidates} distinct candidates may ever be scored on the validation window (lifetime cap, whatever the registered list says)")
        elif window == "live":
            pass
        else:
            raise Phase3ScopeError(f"unknown window {window!r}")
        try:
            raw_token = authorize_phase2(cfg, p2, window, reason, live_through=live_through)
        except Phase2ScopeError as e:
            raise Phase3ScopeError(str(e)) from e
        g = git_info(cfg.paths.root)
        log.ensure_backfilled()
        log.append({"event": "authorised", "ts": _now(), "window": window, "purpose": raw_token.purpose, "seasons": list(raw_token.seasons), "reason": reason,
                    "comparison": comparison, "candidates": list(cand_ids), "family_version": disk.raw["family"]["version"],
                    "git_commit": g["commit"], "git_dirty": g["dirty"], "config_hash": disk.hash()})
        return _mint(raw_token, window, comparison, cand_ids)


def record_completed(cfg: Config, p3: Phase3Cfg, *, window: str, comparison: str | None, run_id: str) -> None:
    with WindowLog(cfg) as log:
        log.append({"event": "completed", "ts": _now(), "window": window, "comparison": comparison, "run_id": run_id, "config_hash": p3.hash()})


def authorize_descriptive(cfg: Config, p2: Phase2Cfg, p3: Phase3Cfg, *, reason: str) -> Phase3Scored:
    """D6: ONE descriptive report on 2024-2025 after the freeze. Closed unless the owner has opened it; logged as `pristine: false`; never used for selection."""
    if not reason:
        raise Phase3ScopeError("a reason is required")
    disk = _gate_config(cfg, p3)
    if disk.raw.get("gates", {}).get("contaminated_descriptive") is not True:
        raise Phase3ScopeError("the contaminated descriptive report is closed: config/phase3.toml [gates] contaminated_descriptive is not true")
    _require_committed(cfg)
    from .splits import Splits
    seasons = p2.seasons("contaminated")
    with WindowLog(cfg) as log:
        if any(e.get("event") == "authorised" and e.get("window") == "contaminated" for e in log.entries):
            raise Phase3ScopeError("the contaminated descriptive report has already been produced (D6: one report)")
        token = Splits(cfg.splits).authorize(seasons, "lockbox", reason)
        log_lockbox_access(cfg.paths.lockbox_log, {"lockbox_seasons": seasons, "pristine": False, "purpose": "contaminated_descriptive", "reason": reason, "ts": _now()})
        log.ensure_backfilled()
        log.append({"event": "authorised", "ts": _now(), "window": "contaminated", "purpose": "contaminated_descriptive", "seasons": list(seasons),
                    "reason": reason, "pristine": False, "config_hash": disk.hash()})
        return _mint(token, "contaminated", None, ())


# ------------------------------------------------------------------ residual-pool authorisation
@dataclass(frozen=True)
class PoolSeasons:
    """Proof that these warm-up seasons may produce out-of-sample residuals for the pool. NOT a ScoredSeasons: no scoring routine accepts it."""
    seasons: tuple[int, ...]
    reason: str
    _token: object

    def __iter__(self):
        return iter(self.seasons)


_POOL_TOKEN = object()


def authorize_pool(cfg: Config, p2: Phase2Cfg, p3: Phase3Cfg, *, reason: str) -> PoolSeasons:
    """Warm-up seasons start_season .. tune_start - 1 (2003-2008): residual-pool members only; never scored, never reported (section 6.3). Always logged."""
    start = int(p3.raw["residual_pool"]["start_season"])
    first_scored = min(p2.window("tune")[0], p2.window("confirm")[0])
    if not reason:
        raise Phase3ScopeError("a reason is required")
    seasons = tuple(range(start, first_scored))
    if not seasons:
        raise Phase3ScopeError("no warm-up seasons lie between the pool start and the first scored window")
    disk = _gate_config(cfg, p3)
    with WindowLog(cfg) as log:
        log.ensure_backfilled()
        log.append({"event": "authorised", "ts": _now(), "window": "warmup_pool", "purpose": "residual_pool", "seasons": list(seasons), "reason": reason, "config_hash": disk.hash()})
    return PoolSeasons(seasons, reason, _POOL_TOKEN)


# ------------------------------------------------------------------ the residual table
POOL, SCORED = "pool", "scored"


@dataclass
class ResidualTable:
    """Out-of-sample residuals of walk-forward point forecasts, one row per game.

    Columns: game_id, season, week, mu_m, mu_t, m, t (the realised margin and total), `train_max_known_ns` (the latest availability time, in ns UTC, of ANY result used to
    produce the forecast, MEASURED from the data each head was fitted on), `cutoff_ns` (the game's cutoff) and `origin` (`pool` for warm-up seasons, `scored` for an
    authorised scoring window). A residual is in-sample unless every result behind its forecast was available strictly before its cutoff."""
    df: pd.DataFrame

    REQUIRED = ("game_id", "season", "week", "mu_m", "mu_t", "m", "t", "train_max_known_ns", "cutoff_ns", "origin")

    def __post_init__(self):
        miss = [c for c in self.REQUIRED if c not in self.df.columns]
        if miss:
            raise ValueError(f"residual table is missing {miss}")
        d = self.df
        if d["game_id"].duplicated().any():
            raise Phase3ScopeError(f"duplicate game_id in the residual table (first: {d.loc[d['game_id'].duplicated(), 'game_id'].iloc[0]}): a game would count twice in a pool")
        for c in ("m", "t", "mu_m", "mu_t", "train_max_known_ns", "cutoff_ns", "season"):
            col = pd.to_numeric(d[c], errors="coerce")
            if col.isna().any() or not np.isfinite(col.to_numpy(dtype=float)).all():
                raise Phase3ScopeError(f"the residual table has a missing or non-finite {c!r}: an unmeasured or unscorable residual is refused, never dropped silently")
        if not d["origin"].isin([POOL, SCORED]).all():
            raise Phase3ScopeError(f"origin must be {POOL!r} or {SCORED!r}")
        bad = d[d["train_max_known_ns"].astype("int64") >= d["cutoff_ns"].astype("int64")]
        if len(bad):
            raise Phase3ScopeError(f"{len(bad)} residual(s) are in-sample: a result used to produce the forecast was not available strictly before the game's cutoff "
                                   f"(first: {bad['game_id'].iloc[0]})")

    @classmethod
    def build(cls, df: pd.DataFrame, pool: PoolSeasons, scored: Phase3Scored) -> "ResidualTable":
        """Assign `origin` from the two authorisation tokens: every season must be in exactly one of them (warm-up seasons are pool members, authorised seasons are scored)."""
        require_phase3(scored, windows=("tune", "confirm", "validation"), comparison=getattr(scored, "comparison", None))
        if not isinstance(pool, PoolSeasons) or pool._token is not _POOL_TOKEN:
            raise TypeError("the warm-up pool needs a PoolSeasons token from authorize_pool")
        seasons = set(int(s) for s in df["season"].unique())
        in_pool, in_scored = set(pool.seasons), set(scored.seasons)
        if in_pool & in_scored:
            raise Phase3ScopeError("a season cannot be both a warm-up pool season and a scored season")
        unknown = seasons - in_pool - in_scored
        if unknown:
            raise Phase3ScopeError(f"seasons {sorted(unknown)} are in the residual table but neither authorised as warm-up pool nor as scored")
        out = df.copy()
        out["origin"] = np.where(out["season"].astype(int).isin(in_scored), SCORED, POOL)
        return cls(out)

    @property
    def r_m(self) -> np.ndarray:
        return (self.df["m"] - self.df["mu_m"]).to_numpy(dtype=float)

    @property
    def r_t(self) -> np.ndarray:
        return (self.df["t"] - self.df["mu_t"]).to_numpy(dtype=float)

    def pool_for(self, target_season: int, start_season: int, through_season: int | None = None) -> ResidualPool:
        """The expanding out-of-sample pool for scoring `target_season`: every residual of seasons start_season .. min(target_season - 1, through_season). A residual of the
        target season or a later one can never enter. `through_season` caps the pool (validation candidates use pools through 2021 only, section 6.3)."""
        last = target_season - 1 if through_season is None else min(target_season - 1, int(through_season))
        d = self.df
        sub = d[(d["season"] >= start_season) & (d["season"] <= last)]
        if sub.empty:
            raise Phase3ScopeError(f"no out-of-sample residuals for the pool of season {target_season}")
        have = set(int(s) for s in sub["season"].unique())
        want = set(range(start_season, last + 1))
        if have != want:
            raise Phase3ScopeError(f"the pool for season {target_season} is missing seasons {sorted(want - have)}")
        return ResidualPool((sub["m"] - sub["mu_m"]).to_numpy(), (sub["t"] - sub["mu_t"]).to_numpy())

    def scored_rows(self, scored: Phase3Scored, comparison: str | None = None) -> pd.DataFrame:
        """The rows of an authorised scoring window. Warm-up pool rows are never returned, whatever seasons the token names, and a token season marked as pool is an error."""
        tok = require_phase3(scored, comparison=comparison if getattr(scored, "window", "") in ("confirm", "validation") else None)
        d = self.df
        inside = d[d["season"].isin(list(tok.seasons))]
        if (inside["origin"] != SCORED).any():
            raise Phase3ScopeError("a season of the authorised window is marked as warm-up pool in the residual table")
        return inside.copy()


def concat_tables(*tables: ResidualTable) -> ResidualTable:
    return ResidualTable(pd.concat([t.df for t in tables], ignore_index=True))
