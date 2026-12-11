"""Append-only, hash-chained prediction ledgers (docs/PHASE3_PLAN.md section 9, amended for S2).

One file per ROLE: `primary.jsonl` (the official baseline B0) and `shadow.jsonl` (frozen shadow models). The two chains share nothing: separate
files, separate genesis, separate model registrations, and a model id may be registered in only one of them. Nothing a shadow does can reach
a B0 entry, and `nflpred predict show` never opens the shadow file.

Entry kinds
  registration  a fitted artifact is registered by id, parameter hash and the SHA-256 of its file BEFORE any prediction may use it.
                One model per role per target season (the model is fixed all season).
  prediction    an `OfficialPrediction` (official `off-` or provisional `prv-`), the full input extract it was built from, the provenance
                summary, and the real time it was written.
  window_closed a game has kicked off and this role has NO official entry for it (decision D13). Written only by the real clock, only at or after
                kickoff, never carries a prediction, and once it exists nothing more can be recorded for that game and kickoff. It is the persistent
                record of a missed (or deliberately held) window; it cannot be turned into, or replaced by, an official prediction.

Rules enforced when an entry is appended (and re-checked by `audit`):
  * the time written is the REAL clock: the ledger takes its clock from `SystemClock`, the command line has no clock option, and a substituted
    clock cannot write to the repository's ledger directory (tests use their own temporary directory);
  * `issued_at` is within `write_tolerance_seconds` of the real time written, and nothing is written at or after kickoff;
  * the prediction is rebuilt from the extract and the registered artifact and must be identical (same `prediction_id`), so its status,
    cutoff, probabilities and feature hash are re-derived, never trusted;
  * `official` needs `official_enabled` (the G2 switch), a witnessed schedule, a registered model, a version 2 input extract, and is written at most
    once per game and role; nothing is written for a game whose window has been closed;
  * each entry carries `prev_hash`; `entry_hash` covers the whole entry. Editing, deleting or re-ordering any line breaks every later hash.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ..predictions.artifact import ModelArtifact
from ..predictions.engine import IssueContext, build_prediction, legacy_extract, provenance_summary
from ..predictions.types import ROLES, OfficialPrediction, canonical_json, iso, utc
from ..config import REPO_ROOT
from . import horizon

LEDGER_VERSION = 1
NOT_RELEASED = {"total": None, "home_score": None, "away_score": None, "intervals": None}
NOT_RELEASED_REASON = "joint score/total distribution is not yet approved (Phase 3 step S3)"
REAL_LEDGER_ROOT = (REPO_ROOT / "experiments" / "ledger").resolve()


class LedgerError(RuntimeError):
    """An entry was refused, or a ledger file fails verification."""


class _AlreadyClosed(Exception):
    """Internal: the window is already recorded as closed (closing is idempotent)."""


def pd_minutes(m: int):
    from datetime import timedelta
    return timedelta(minutes=int(m))


class SystemClock:
    """The only clock that may write to the repository's ledgers."""

    def now(self) -> datetime:
        return datetime.now(timezone.utc)


def genesis_hash(role: str) -> str:
    return hashlib.sha256(f"nflpred-ledger-genesis:v{LEDGER_VERSION}:{role}".encode()).hexdigest()


def entry_hash(entry: dict) -> str:
    return hashlib.sha256(canonical_json({k: v for k, v in entry.items() if k != "entry_hash"}).encode()).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class LedgerPolicy:
    role: str
    allowed_model_names: tuple[str, ...]         # from config/serving.toml: the only model names that may be registered under this role
    official_enabled: bool
    write_tolerance_seconds: int
    final_minutes_before_kickoff: int

    def __post_init__(self):
        if self.role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}")


def recompute(artifact: ModelArtifact, extract: dict, pred: OfficialPrediction, final_minutes_before_kickoff: int, *,
              horizon_basis: str = horizon.BASIS_LATEST_FETCH):
    """Rebuild a prediction from its extract, the artifact and the issue metadata stored on it. Returns the engine's Outcome.
    `horizon_basis` is what the entry recorded about its snapshot's data horizon; an entry that does not say is read as the weaker `latest_fetch`."""
    issue = IssueContext(issued_at=pred.issued_at, data_snapshot_id=pred.data_snapshot_id, snapshot_created_at=pred.snapshot_created_at,
                         data_horizon=pred.data_horizon, witness_snapshot_id=pred.witness_snapshot_id,
                         final_minutes_before_kickoff=final_minutes_before_kickoff, code_commit=pred.code_commit, role=pred.role,
                         evidence_tier=pred.evidence_tier, horizon_verified=horizon_basis == horizon.BASIS_ALL_VERIFIED)
    return build_prediction(artifact, extract, issue)


def read_entries(path: Path, role: str) -> list[dict]:
    """Parse a ledger file and verify its chain. Raises LedgerError naming the first broken line. A missing file is an empty ledger."""
    path = Path(path)
    if not path.exists():
        return []
    text = path.read_text()
    if text and not text.endswith("\n"):
        raise LedgerError(f"{path.name}: the last line is incomplete (truncated write?)")
    prev, out = genesis_hash(role), []
    for i, line in enumerate(text.split("\n")[:-1] if text else []):
        if not line:
            raise LedgerError(f"{path.name}: blank line {i + 1}")
        try:
            e = json.loads(line)
        except json.JSONDecodeError as ex:
            raise LedgerError(f"{path.name}: line {i + 1} is not valid JSON ({ex})") from ex
        if line != canonical_json(e):
            raise LedgerError(f"{path.name}: line {i + 1} is not in canonical form (edited by hand?)")
        if e.get("seq") != len(out):
            raise LedgerError(f"{path.name}: line {i + 1} has seq {e.get('seq')}, expected {len(out)} (entry removed or reordered)")
        if e.get("role") != role:
            raise LedgerError(f"{path.name}: line {i + 1} belongs to role {e.get('role')!r}, not {role!r}")
        if e.get("prev_hash") != prev:
            raise LedgerError(f"{path.name}: line {i + 1} does not follow line {i} (prev_hash mismatch)")
        if e.get("entry_hash") != entry_hash(e):
            raise LedgerError(f"{path.name}: line {i + 1} fails its own hash (content altered)")
        prev = e["entry_hash"]
        out.append(e)
    return out


class Ledger:
    def __init__(self, path: Path, policy: LedgerPolicy, clock=None):
        self.path, self.policy = Path(path), policy
        self.clock = clock or SystemClock()
        if not isinstance(self.clock, SystemClock) and self.path.resolve().is_relative_to(REAL_LEDGER_ROOT):
            raise LedgerError("only the real system clock may write to the repository's ledger directory")

    # -------------------------------------------------------------- reading
    @property
    def role(self) -> str:
        return self.policy.role

    def entries(self) -> list[dict]:
        return read_entries(self.path, self.role)

    def registrations(self) -> list[dict]:
        return [e for e in self.entries() if e["kind"] == "registration"]

    def active_registration(self) -> dict | None:
        r = self.registrations()
        return r[-1] if r else None

    def predictions(self) -> list[dict]:
        return [e for e in self.entries() if e["kind"] == "prediction"]

    def window_closures(self) -> list[dict]:
        return [e for e in self.entries() if e["kind"] == "window_closed"]

    def closure_for(self, game_id: str, kickoff_utc) -> dict | None:
        k = iso(utc(kickoff_utc))
        return next((e for e in self.window_closures() if e["game_id"] == game_id and e["kickoff_utc"] == k), None)

    # -------------------------------------------------------------- writing
    def _append(self, body: dict, check=None) -> dict:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a+") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                entries = read_entries(self.path, self.role)         # the chain is verified before every append
                extra = (check(entries) if check is not None else None) or {}      # evaluated INSIDE the lock, on the entries that are really there
                body = {**body, **extra, "seq": len(entries), "role": self.role,
                        "prev_hash": entries[-1]["entry_hash"] if entries else genesis_hash(self.role)}
                body["entry_hash"] = entry_hash(body)
                fh.seek(0, 2)
                fh.write(canonical_json(body) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)
        return body

    def register(self, artifact: ModelArtifact, artifact_sha256: str, *, other_ledger_model_ids=frozenset()) -> dict:
        """Register a fitted artifact for this role. Idempotent for an identical registration; refuses everything else that would blur roles."""
        if not artifact.verify():
            raise LedgerError("the artifact fails its content-hash check")
        if artifact.model_name not in self.policy.allowed_model_names:
            raise LedgerError(f"model {artifact.model_name!r} is not configured for the {self.role} role "
                              f"(config/serving.toml allows {list(self.policy.allowed_model_names)})")
        if artifact.model_id in set(other_ledger_model_ids):
            raise LedgerError(f"{artifact.model_id} is registered under the other role: a model never holds two roles")
        now = utc(self.clock.now())
        if utc(artifact.created_at) > now:
            raise LedgerError("the artifact's creation time is in the future")
        existing = self.registrations()
        for r in existing:
            if r["model_id"] == artifact.model_id:
                if r["artifact_sha256"] != artifact_sha256:
                    raise LedgerError(f"{artifact.model_id} is already registered with a different file hash")
                return r
            if r["target_season"] == artifact.train["target_season"]:
                raise LedgerError(f"{r['model_id']} is already registered for target season {r['target_season']}: the model is fixed all season")
        return self._append({"kind": "registration", "ledger_version": LEDGER_VERSION, "model_id": artifact.model_id,
                             "model_name": artifact.model_name, "model_version": artifact.model_version, "params_hash": artifact.params_hash(),
                             "artifact_sha256": artifact_sha256, "target_season": int(artifact.train["target_season"]),
                             "train_first_season": int(artifact.train["first_season"]), "train_last_season": int(artifact.train["last_season"]),
                             "train_max_known_at": artifact.train["max_known_at"], "artifact_created_at": iso(artifact.created_at),
                             "code_commit": artifact.code_commit, "registered_at": iso(now)})

    def append_prediction(self, pred: OfficialPrediction, extract: dict, artifact: ModelArtifact, *, horizon_basis: str) -> dict:
        p = self.policy
        now = utc(self.clock.now())
        if pred.role != self.role:
            raise LedgerError(f"a {pred.role} prediction cannot be written to the {self.role} ledger")
        if not pred.verify():
            raise LedgerError("the prediction fails its content-hash check")
        if pred.model_id != artifact.model_id or artifact.model_name != pred.model_name:
            raise LedgerError("the prediction was not made by the artifact supplied")
        reg = {r["model_id"]: r for r in self.registrations()}
        if pred.model_id not in reg:
            raise LedgerError(f"{pred.model_id} is not registered in the {self.role} ledger; register the artifact before its first prediction")
        if reg[pred.model_id]["params_hash"] != artifact.params_hash():
            raise LedgerError("the artifact's parameters differ from the registered ones")
        if abs((now - pred.issued_at).total_seconds()) > p.write_tolerance_seconds:
            raise LedgerError(f"issued_at {iso(pred.issued_at)} is not within {p.write_tolerance_seconds}s of the real time {iso(now)}: "
                              "an entry is written when it is issued, never backdated or forward-dated")
        if now >= pred.kickoff_utc:
            raise LedgerError(f"it is {iso(now)}, at or after kickoff {iso(pred.kickoff_utc)}: nothing may be recorded for a started game")
        if pred.status == "official" and not p.official_enabled:
            raise LedgerError("official issuance is not enabled (config/serving.toml [issuance] official_enabled = false: the G2 hold)")
        if pred.status == "official" and legacy_extract(extract):
            raise LedgerError("an official entry needs a version 2 input extract: version 1 carries no upper bounds for estimated availability (decision D12)")
        if horizon_basis not in (horizon.BASIS_ALL_VERIFIED, horizon.BASIS_LATEST_FETCH):
            raise LedgerError(f"unknown data-horizon basis {horizon_basis!r}")
        again = recompute(artifact, extract, pred, p.final_minutes_before_kickoff, horizon_basis=horizon_basis)
        if again.prediction is None or again.prediction.prediction_id != pred.prediction_id:
            raise LedgerError("the prediction does not follow from its input extract and the registered artifact")
        if extract["game_id"] != pred.game_id or utc(extract["kickoff_utc"]) != pred.kickoff_utc:
            raise LedgerError("the extract describes a different game")
        prior = self.predictions()
        if any(e["prediction"]["prediction_id"] == pred.prediction_id for e in prior):
            raise LedgerError(f"{pred.prediction_id} is already recorded")
        closed = self.closure_for(pred.game_id, pred.kickoff_utc)
        if closed is not None:
            raise LedgerError(f"the window for {pred.game_id} (kickoff {closed['kickoff_utc']}) was closed at {closed['recorded_at']} with no official entry: "
                              "nothing more may be recorded for it, and a missed window is never filled in afterwards")
        mine = [e["prediction"] for e in prior if e["game_id"] == pred.game_id]
        if pred.status == "official" and any(m["status"] == "official" for m in mine):
            raise LedgerError(f"an official {self.role} prediction for {pred.game_id} already exists; at most one per game")
        if pred.status == "provisional" and any(m["status"] == "official" for m in mine):
            raise LedgerError(f"{pred.game_id} already has an official {self.role} prediction")
        return self._append({
            "kind": "prediction", "ledger_version": LEDGER_VERSION, "game_id": pred.game_id, "season": int(extract["schedule"]["season"]),
            "week": int(extract["schedule"]["week"]), "written_at": iso(now), "data_horizon_basis": horizon_basis, "prediction": pred.to_dict(),
            "outputs": {"p_home_win": pred.p_home_win, "margin_mean": pred.margin_mean, "margin_sd": pred.margin_sd, **NOT_RELEASED,
                        "not_released_reason": NOT_RELEASED_REASON},
            "input_extract": extract, "provenance_summary": provenance_summary(extract),
            "serving_policy": {"official_enabled": p.official_enabled, "write_tolerance_seconds": p.write_tolerance_seconds,
                               "final_minutes_before_kickoff": p.final_minutes_before_kickoff}})

    def close_window(self, game_id: str, kickoff_utc, *, season: int, week: int, schedule_snapshot_id: str) -> tuple[dict, bool]:
        """Record, permanently, that `game_id` has kicked off with no official entry in this ledger (decision D13). Returns (entry, newly_written).

        Everything that matters is decided HERE, not by the caller: the time is the real clock (there is no time argument), the game must already have
        kicked off, it must not have an official entry, and it must have kicked off after this ledger began (before that it never had a window here).
        Closing is idempotent. The entry is not a prediction: it has no probabilities, no status and no extract, so it can never be scored or shown as one."""
        now = utc(self.clock.now())
        kickoff = utc(kickoff_utc)
        if now < kickoff:
            raise LedgerError(f"it is {iso(now)}, before kickoff {iso(kickoff)}: the window of {game_id} is still open and cannot be closed early")
        regs = self.registrations()
        if not regs:
            raise LedgerError("no model is registered in this ledger: it has no windows yet")
        began = utc(regs[0]["registered_at"])
        if kickoff <= began:
            raise LedgerError(f"{game_id} kicked off at {iso(kickoff)}, before this ledger began ({iso(began)}): it never had a window here")
        cutoff = kickoff - pd_minutes(self.policy.final_minutes_before_kickoff)

        existing: list[dict] = []

        def check(entries: list[dict]) -> dict:
            if any(e["kind"] == "prediction" and e["game_id"] == game_id and e["prediction"]["status"] == "official"
                   and e["prediction"]["kickoff_utc"] == iso(kickoff) for e in entries):
                raise LedgerError(f"{game_id} has an official {self.role} entry for this kickoff: there is no missed window to record")
            hit = [e for e in entries if e["kind"] == "window_closed" and e["game_id"] == game_id and e["kickoff_utc"] == iso(kickoff)]
            if hit:
                existing.append(hit[0])
                raise _AlreadyClosed()
            mine = [e for e in entries if e["kind"] == "prediction" and e["game_id"] == game_id]
            return {"n_entries_for_game": len(mine), "n_entries_in_window": sum(utc(e["prediction"]["issued_at"]) >= cutoff for e in mine),
                    "last_entry_seq": mine[-1]["seq"] if mine else None,
                    "last_entry_issued_at": mine[-1]["prediction"]["issued_at"] if mine else None}

        body = {"kind": "window_closed", "ledger_version": LEDGER_VERSION, "game_id": game_id, "season": int(season), "week": int(week),
                "kickoff_utc": iso(kickoff), "final_cutoff_utc": iso(cutoff), "recorded_at": iso(now), "outcome": "no_official_entry",
                "reason": "official_issuance_held" if not self.policy.official_enabled else "no_official_entry_issued",
                "official_enabled": bool(self.policy.official_enabled),
                "schedule_snapshot_id": schedule_snapshot_id, "closed_by": "nflpred predict close-windows"}
        try:
            return self._append(body, check=check), True
        except _AlreadyClosed:
            return existing[0], False
