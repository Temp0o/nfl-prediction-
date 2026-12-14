"""Append-only, hash-chained prediction ledgers (docs/PHASE3_PLAN.md section 9, amended for S2).

One file per ROLE: `primary.jsonl` (the official baseline B0) and `shadow.jsonl` (frozen shadow models). The two chains share nothing: separate
files, separate genesis, separate model registrations, and a model id may be registered in only one of them. Nothing a shadow does can reach
a B0 entry, and `nflpred predict show` never opens the shadow file.

Entry kinds
  registration  a fitted artifact is registered by id, parameter hash and the SHA-256 of its file BEFORE any prediction may use it.
                One model per role per target season (the model is fixed all season).
  prediction    an `OfficialPrediction` (official `off-` or provisional `prv-`), the full input extract it was built from, the provenance
                summary, and the real time it was written.
  window_closed an EXPECTED production window has ended (the game kicked off) with NO official entry for it (decisions D13 and D15). Written only by
                the real clock, only at or after kickoff, never carries a prediction, and once it exists nothing more can be recorded for that game and
                kickoff. A window held by the owner's hold (D10), one that opened before official issuance became active, and one that was never armed
                are HELD windows: they are never recorded as missed, and the ledger refuses to try (D15).
  rollout_started  the moment official issuance actually became active (decision D15): written once, by the real clock, only while `official_enabled`
                is true, with the sha256 of the committed config and the code commit. A window whose final cutoff is at or before it is a historical held
                window for ever.
  slate_armed   the owner's explicit declaration, strictly before a slate's earliest final cutoff, of the (game, kickoff) pairs the system is expected to
                issue official entries for during the supervised rollout (action `arm`), or no longer is (`disarm`). Arming a window that has opened is refused.

Rules enforced when an entry is appended (and re-checked by `audit`):
  * the time written is the REAL clock: the ledger takes its clock from `SystemClock`, the command line has no clock option, and a substituted
    clock cannot write to the repository's ledger directory (tests use their own temporary directory);
  * `issued_at` is within `write_tolerance_seconds` of the real time written, and nothing is written at or after kickoff;
  * the prediction is rebuilt from the extract and the registered artifact and must be identical (same `prediction_id`), so its status,
    cutoff, probabilities and feature hash are re-derived, never trusted;
  * `official` needs `official_enabled` (the G2 switch), an active rollout marker and an armed (game, kickoff) (D15), a witnessed schedule, a registered
    model, a version 2 input extract, and is written at most once per game and role; nothing is written for a game whose window has been closed;
  * a window is closed only while `official_enabled` is true and only if it is an EXPECTED window (D15, `serving/rollout.py`);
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
from . import horizon, rollout

LEDGER_VERSION = 1
NOT_RELEASED = {"total": None, "home_score": None, "away_score": None, "intervals": None}
NOT_RELEASED_REASON = "joint score/total distribution is not yet approved (Phase 3 step S3)"
REAL_LEDGER_ROOT = (REPO_ROOT / "experiments" / "ledger").resolve()


class LedgerError(RuntimeError):
    """An entry was refused, or a ledger file fails verification."""


class _AlreadyDone(Exception):
    """Internal: the entry being written already exists (closing, starting the rollout and arming are idempotent)."""

    def __init__(self, entry: dict):
        super().__init__("already recorded")
        self.entry = entry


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
        mine = [e["prediction"] for e in prior if e["game_id"] == pred.game_id]
        if pred.status == "official" and any(m["status"] == "official" for m in mine):
            raise LedgerError(f"an official {self.role} prediction for {pred.game_id} already exists; at most one per game")
        if pred.status == "provisional" and any(m["status"] == "official" for m in mine):
            raise LedgerError(f"{pred.game_id} already has an official {self.role} prediction")
        window_cutoff = pred.kickoff_utc - pd_minutes(p.final_minutes_before_kickoff)

        def window_check(entries: list[dict]) -> None:               # decided on the entries that are really there, inside the file lock
            closed = next((e for e in entries if e["kind"] == "window_closed" and e["game_id"] == pred.game_id and e["kickoff_utc"] == iso(pred.kickoff_utc)), None)
            if closed is not None:
                raise LedgerError(f"the window for {pred.game_id} (kickoff {closed['kickoff_utc']}) was closed at {closed['recorded_at']} with no official entry: "
                                  "nothing more may be recorded for it, and a missed window is never filled in afterwards")
            if pred.status == "official":
                cls = rollout.classify(entries, pred.game_id, iso(pred.kickoff_utc), window_cutoff)
                if cls != rollout.EXPECTED:
                    raise LedgerError(f"an official entry for {pred.game_id} is refused: its window is a held window ({rollout.EXPLAIN[cls]}) (decision D15)")

        return self._append({
            "kind": "prediction", "ledger_version": LEDGER_VERSION, "game_id": pred.game_id, "season": int(extract["schedule"]["season"]),
            "week": int(extract["schedule"]["week"]), "written_at": iso(now), "data_horizon_basis": horizon_basis, "prediction": pred.to_dict(),
            "outputs": {"p_home_win": pred.p_home_win, "margin_mean": pred.margin_mean, "margin_sd": pred.margin_sd, **NOT_RELEASED,
                        "not_released_reason": NOT_RELEASED_REASON},
            "input_extract": extract, "provenance_summary": provenance_summary(extract),
            "serving_policy": {"official_enabled": p.official_enabled, "write_tolerance_seconds": p.write_tolerance_seconds,
                               "final_minutes_before_kickoff": p.final_minutes_before_kickoff}}, check=window_check)

    def start_rollout(self, *, code_commit: str, serving_config_sha256: str) -> tuple[dict, bool]:
        """Record, permanently, the moment official issuance actually becomes active in this ledger (decision D15). Returns (entry, newly_written).

        The time is the real clock (there is no time argument), so a marker cannot claim earlier games: every window whose final cutoff is at or before
        it stays a held window for ever. Refused while `official_enabled` is false, and with no registered model. Idempotent: a ledger has one marker."""
        now = utc(self.clock.now())
        if not self.policy.official_enabled:
            raise LedgerError("official issuance is held (config/serving.toml official_enabled = false): the rollout cannot be started; "
                              "every window that passes under the hold is a held window and is never recorded as missed")
        if not self.registrations():
            raise LedgerError("no model is registered in this ledger: official issuance cannot become active here")
        if not code_commit or not serving_config_sha256:
            raise LedgerError("the marker must name the code commit and the sha256 of the committed config/serving.toml it was started under")

        def check(entries: list[dict]) -> dict:
            first = next((e for e in entries if e["kind"] == rollout.KIND_MARKER), None)
            if first is not None:
                raise _AlreadyDone(first)
            return {}

        body = {"kind": rollout.KIND_MARKER, "ledger_version": LEDGER_VERSION, "mode": rollout.MODE_SUPERVISED, "activated_at": iso(now),
                "official_enabled": True, "serving_config_sha256": str(serving_config_sha256), "code_commit": str(code_commit),
                "started_by": "nflpred predict start-rollout"}
        try:
            return self._append(body, check=check), True
        except _AlreadyDone as d:
            return d.entry, False

    def arm_slate(self, games, *, season: int, week: int, slate: str, schedule_snapshot_id: str, action: str = "arm") -> tuple[dict, bool]:
        """Declare (action `arm`) or withdraw (`disarm`) the owner's expectation that official entries are issued for these (game_id, kickoff) pairs
        during the supervised rollout (decision D15). Returns (entry, newly_written).

        ARMING is refused while `official_enabled` is false: an expectation is never created under a hold. DISARMING is allowed while it is false (owner
        decision 2026-12-14): withdrawing an expectation can only make fewer windows expected, and it is the one remedy the owner has after pausing issuance.
        Both are refused before the rollout marker and at or after the slate's EARLIEST final cutoff: a window that has opened can be neither armed nor
        disarmed, so an expectation can never be created or removed after the fact (a pause does not erase an expectation whose cutoff has passed). Armed
        and unarmed are fixed before the cutoff and judged from the ledger alone."""
        if action not in rollout.ACTIONS:
            raise ValueError(f"action must be one of {rollout.ACTIONS}")
        now = utc(self.clock.now())
        if action == "arm" and not self.policy.official_enabled:
            raise LedgerError("official issuance is held (config/serving.toml official_enabled = false): nothing can be armed (a slate can still be disarmed "
                              "before its first final cutoff)")
        pairs = sorted({(str(g), iso(utc(k))) for g, k in games})
        if not pairs:
            raise LedgerError("no games to arm")
        if len({g for g, _ in pairs}) != len(pairs):
            raise LedgerError("a game appears with two different kickoffs")
        mins = pd_minutes(self.policy.final_minutes_before_kickoff)
        rows = [{"game_id": g, "kickoff_utc": k, "final_cutoff_utc": iso(utc(k) - mins)} for g, k in pairs]
        earliest = min(utc(r["final_cutoff_utc"]) for r in rows)
        if now >= earliest:
            raise LedgerError(f"it is {iso(now)}, at or after the slate's earliest final cutoff {iso(earliest)}: its first window has already opened, so it can "
                              "be neither armed nor disarmed (an expectation is never created or removed after the fact)")

        def check(entries: list[dict]) -> dict:
            if rollout.marker(entries) is None:
                raise LedgerError("official issuance has not been activated in this ledger (no valid rollout_started entry): nothing can be armed")
            cur = [rollout.armed_by(entries, r["game_id"], r["kickoff_utc"], utc(r["final_cutoff_utc"])) for r in rows]
            if action == "arm":
                if all(c is not None for c in cur):
                    raise _AlreadyDone(cur[0])
                if any(c is not None for c in cur):
                    raise LedgerError("some of these games are already armed and some are not: disarm the slate first, then arm it as a whole")
            else:
                if any(c is None for c in cur):
                    raise LedgerError("not every one of these games is armed: there is nothing (or not everything) to disarm")
            return {}

        body = {"kind": rollout.KIND_ARMED, "ledger_version": LEDGER_VERSION, "action": action, "season": int(season), "week": int(week), "slate": str(slate),
                "games": rows, "earliest_cutoff_utc": iso(earliest), "recorded_at": iso(now), "schedule_snapshot_id": schedule_snapshot_id,
                "written_by": "nflpred predict arm-slate"}
        try:
            return self._append(body, check=check), True
        except _AlreadyDone as d:
            return d.entry, False

    def close_window(self, game_id: str, kickoff_utc, *, season: int, week: int, schedule_snapshot_id: str) -> tuple[dict, bool]:
        """Record, permanently, that an EXPECTED production window ended with no official entry in this ledger (decisions D13 and D15).
        Returns (entry, newly_written).

        Everything that matters is decided HERE, not by the caller: the time is the real clock (there is no time argument), official issuance must be
        enabled, the game must already have kicked off, it must not have an official entry, it must have kicked off after this ledger began, and its window
        must be EXPECTED: the rollout was active before the window's cutoff and the slate was armed before it. A window that was held (no rollout, opened
        before the rollout, or never armed) is refused: it is the owner's decision, not a production failure. Closing is idempotent. The entry is not a
        prediction: it has no probabilities, no status and no extract, so it can never be scored or shown as one."""
        now = utc(self.clock.now())
        kickoff = utc(kickoff_utc)
        if not self.policy.official_enabled:
            raise LedgerError(f"official issuance is held (config/serving.toml official_enabled = false): the window of {game_id} is a held window, "
                              "not a missed one, and is not recorded (decision D15)")
        if now < kickoff:
            raise LedgerError(f"it is {iso(now)}, before kickoff {iso(kickoff)}: the window of {game_id} is still open and cannot be closed early")
        regs = self.registrations()
        if not regs:
            raise LedgerError("no model is registered in this ledger: it has no windows yet")
        began = utc(regs[0]["registered_at"])
        if kickoff <= began:
            raise LedgerError(f"{game_id} kicked off at {iso(kickoff)}, before this ledger began ({iso(began)}): it never had a window here")
        cutoff = kickoff - pd_minutes(self.policy.final_minutes_before_kickoff)

        def check(entries: list[dict]) -> dict:
            if any(e["kind"] == "prediction" and e["game_id"] == game_id and e["prediction"]["status"] == "official"
                   and e["prediction"]["kickoff_utc"] == iso(kickoff) for e in entries):
                raise LedgerError(f"{game_id} has an official {self.role} entry for this kickoff: there is no missed window to record")
            hit = [e for e in entries if e["kind"] == "window_closed" and e["game_id"] == game_id and e["kickoff_utc"] == iso(kickoff)]
            if hit:
                raise _AlreadyDone(hit[0])
            cls = rollout.classify(entries, game_id, iso(kickoff), cutoff)
            if cls != rollout.EXPECTED:
                raise LedgerError(f"{game_id} is a held window ({rollout.EXPLAIN[cls]}): it is not recorded as missed (decision D15)")
            mine = [e for e in entries if e["kind"] == "prediction" and e["game_id"] == game_id]
            return {"n_entries_for_game": len(mine), "n_entries_in_window": sum(utc(e["prediction"]["issued_at"]) >= cutoff for e in mine),
                    "last_entry_seq": mine[-1]["seq"] if mine else None,
                    "last_entry_issued_at": mine[-1]["prediction"]["issued_at"] if mine else None,
                    "expected_window": {"rollout_seq": rollout.marker(entries)["seq"],
                                        "armed_seq": rollout.armed_by(entries, game_id, iso(kickoff), cutoff)["seq"]}}

        body = {"kind": "window_closed", "ledger_version": LEDGER_VERSION, "game_id": game_id, "season": int(season), "week": int(week),
                "kickoff_utc": iso(kickoff), "final_cutoff_utc": iso(cutoff), "recorded_at": iso(now), "outcome": "no_official_entry",
                "reason": "no_official_entry_issued", "official_enabled": True,
                "schedule_snapshot_id": schedule_snapshot_id, "closed_by": "nflpred predict close-windows"}
        try:
            return self._append(body, check=check), True
        except _AlreadyDone as d:
            return d.entry, False
