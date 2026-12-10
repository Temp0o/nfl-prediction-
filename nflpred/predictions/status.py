"""Which status may a prediction carry? Pure rules, no I/O (docs/PHASE3_PLAN.md section 9.1).

A prediction is `official` only if EVERY condition below holds; otherwise it is `provisional` (it may still be published, labelled as
provisional, and is never scored as official). Some combinations are impossible rather than merely provisional, and raise:

  * `as_of` after `issued_at`: the prediction would claim to know the future of the moment it was written;
  * `snapshot_created_at` after `issued_at`: the data did not exist yet;
  * `data_horizon` after `snapshot_created_at`: the snapshot claims data that was fetched after it was built;
  * issued at or after kickoff: nothing may be recorded for a game that has started;
  * the model was trained on a result that only became available at or after `as_of`.

`data_horizon` (the latest fetch time inside the snapshot) bounds what the data can contain. It is never evidence that any record was
available earlier than that, and it is not used to date a record.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

from ..data.asof import LeakageError
from .types import iso, utc


@dataclass(frozen=True)
class StatusInputs:
    issued_at: datetime
    as_of: datetime                      # the information time the feature extract was actually built at
    snapshot_created_at: datetime
    data_horizon: datetime
    kickoff_utc: datetime
    final_minutes_before_kickoff: int
    games_ahead_home: int
    games_ahead_away: int
    schedule_witnessed: bool
    provenance_ok: bool                  # every record used has an allowed basis and max_input_known_at < as_of
    guard_ok: bool                       # no required input missing, no unseen team
    artifact_created_at: datetime
    artifact_max_train_known_at: datetime


@dataclass(frozen=True)
class StatusDecision:
    status: str                          # "official" | "provisional"
    as_of: datetime
    final_cutoff_utc: datetime
    reasons: tuple[str, ...]             # why it is not official (empty when official)


def final_cutoff(kickoff_utc: datetime, minutes_before_kickoff: int) -> datetime:
    return utc(kickoff_utc) - timedelta(minutes=int(minutes_before_kickoff))


def choose_as_of(issued_at: datetime, data_horizon: datetime, kickoff_utc: datetime, final_minutes_before_kickoff: int) -> datetime:
    """The as_of at which a prediction should be built: the game's final cutoff when it can be official (issued at or after it, with data
    that reaches it), otherwise the data horizon (a provisional, as-of-now prediction). Never later than issued_at."""
    cutoff, issued, horizon = final_cutoff(kickoff_utc, final_minutes_before_kickoff), utc(issued_at), utc(data_horizon)
    if issued >= cutoff and horizon >= cutoff:
        return cutoff
    return min(horizon, issued)


def decide_status(x: StatusInputs) -> StatusDecision:
    issued, created, horizon, kickoff = utc(x.issued_at), utc(x.snapshot_created_at), utc(x.data_horizon), utc(x.kickoff_utc)
    cutoff = final_cutoff(kickoff, x.final_minutes_before_kickoff)
    as_of = utc(x.as_of)
    if issued >= kickoff:
        raise LeakageError(f"issued at {iso(issued)}, at or after kickoff {iso(kickoff)}: a started game cannot receive a prediction")
    if created > issued:
        raise LeakageError(f"the snapshot was created at {iso(created)}, after the prediction was issued at {iso(issued)}")
    if horizon > created:
        raise LeakageError(f"the snapshot's data horizon {iso(horizon)} is after its own creation time {iso(created)}")
    if as_of > issued:
        raise LeakageError(f"as_of {iso(as_of)} is after issued_at {iso(issued)}")
    if as_of > horizon:
        raise LeakageError(f"as_of {iso(as_of)} is after the snapshot's data horizon {iso(horizon)}: the data cannot contain what was known by then")
    reasons: list[str] = []
    if as_of != cutoff:
        reasons.append("as_of_is_not_the_final_cutoff")
    if issued < cutoff:
        reasons.append("issued_before_final_cutoff")
    if horizon < cutoff:
        reasons.append("data_horizon_before_final_cutoff")
    if x.games_ahead_home > 0 or x.games_ahead_away > 0:
        reasons.append("projection_games_ahead")
    if not x.schedule_witnessed:
        reasons.append("schedule_not_witnessed")
    if not x.provenance_ok:
        reasons.append("provenance_not_established")
    if not x.guard_ok:
        reasons.append("input_guard_failed")
    if utc(x.artifact_created_at) > issued:
        reasons.append("model_artifact_created_after_issue")
    if utc(x.artifact_max_train_known_at) >= as_of:
        raise LeakageError(f"the model was trained on a result known at {iso(x.artifact_max_train_known_at)}, "
                           f"not strictly before this prediction's as_of {iso(as_of)}")
    return StatusDecision("official" if not reasons else "provisional", as_of, cutoff, tuple(reasons))
