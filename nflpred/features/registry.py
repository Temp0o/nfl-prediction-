"""Feature-group catalogue: what each group is, why it might help, which availability tier governs it.

Groups register themselves when their module is imported (`load_all`). `build_frame` resolves names here, so a
frame can only contain registered, documented, versioned columns.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Callable

import pandas as pd

TIERS = ("score", "stats", "schedule", "mixed")
_MODULES = ("elo", "context", "ratings", "qb", "injury_burden")  # imported lazily by load_all(); later steps append their modules here


@dataclass(frozen=True)
class GroupSpec:
    name: str
    version: str
    fn: Callable
    tier: str                     # which availability tier governs its inputs
    columns: tuple[str, ...]
    description: str
    why: str
    tags: tuple[str, ...] = ()    # e.g. "instrument_lookahead_possible": the group's source statistic was regenerated retroactively


_GROUPS: dict[str, GroupSpec] = {}


def register(*, name: str, version: str, fn: Callable, tier: str, columns: tuple[str, ...], description: str, why: str,
             tags: tuple[str, ...] = ()) -> None:
    if tier not in TIERS:
        raise ValueError(f"unknown tier {tier!r}")
    if name in _GROUPS and _GROUPS[name].version == version and _GROUPS[name].fn is not fn:
        raise ValueError(f"feature group {name!r} v{version} registered twice")
    _GROUPS[name] = GroupSpec(name, version, fn, tier, tuple(columns), description, why, tuple(tags))


def load_all() -> None:
    for m in _MODULES:
        importlib.import_module(f"{__package__}.{m}")


def get(name: str) -> GroupSpec:
    load_all()
    if name not in _GROUPS:
        raise KeyError(f"unknown feature group {name!r}; known: {sorted(_GROUPS)}")
    return _GROUPS[name]


def all_groups() -> dict[str, GroupSpec]:
    load_all()
    return dict(_GROUPS)


def catalog() -> pd.DataFrame:
    rows = [{"group": g.name, "version": g.version, "tier": g.tier, "columns": ", ".join(g.columns),
             "description": g.description, "why": g.why, "tags": ", ".join(g.tags)} for g in all_groups().values()]
    return pd.DataFrame(rows).set_index("group")
