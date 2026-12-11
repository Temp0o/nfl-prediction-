"""Input guard: a prediction is never made from an input the model cannot account for (docs/PHASE3_PLAN.md section 9.1, P5).

The fitted B0 pipeline imputes a missing value with the training median. That is only honest for a feature whose absence the model has
SEEN: the classifier adds a missingness indicator for exactly those features that had missing values in the training rows. A feature that
was never missing in training but is missing now would be silently replaced by a median with no signal that anything is wrong, so the
guard refuses it. Records whose availability could not be established arrive here as missing (never imputed from later data) and are
therefore refused or, where the model has an indicator, listed in `degraded`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping


class MissingInputError(ValueError):
    """A required input is missing and the model was not trained to handle its absence."""


class UnseenTeamError(MissingInputError):
    """A team has no earlier game available at as_of, so its rating would be a made-up default."""


class EstimatedAvailabilityError(MissingInputError):
    """A record that rests on an ESTIMATED availability time has no conservative upper bound strictly before as_of (decision D12): withheld."""


@dataclass(frozen=True)
class InputGuard:
    features: tuple[str, ...]
    modelled_missing: tuple[str, ...]        # features that had missing values in the training rows (the classifier has an indicator for each)

    def check(self, values: Mapping[str, float | None]) -> tuple[str, ...]:
        """Return the `degraded` notes for modelled-missing inputs, or raise MissingInputError for an unmodelled gap."""
        extra = sorted(set(values) - set(self.features))
        absent = [f for f in self.features if f not in values]
        if extra or absent:
            raise MissingInputError(f"input extract has features {sorted(values)}; the model needs {list(self.features)}")
        notes, bad = [], []
        for f in self.features:
            v = values[f]
            ok = v is not None and isinstance(v, (int, float)) and math.isfinite(v)
            if ok:
                continue
            if f in self.modelled_missing:
                notes.append(f"{f} unavailable at as_of: handled by the model's missing-value indicator")
            else:
                bad.append(f)
        if bad:
            raise MissingInputError(f"required input(s) {bad} unavailable at as_of and the model was never trained with them missing; "
                                    "refusing to impute")
        return tuple(notes)

    @staticmethod
    def check_teams(home_src_game: str | None, away_src_game: str | None) -> None:
        missing = [side for side, g in (("home", home_src_game), ("away", away_src_game)) if not g]
        if missing:
            raise UnseenTeamError(f"no earlier game was available at as_of for the {' and '.join(missing)} team: its rating would be a default")
