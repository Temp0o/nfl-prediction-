"""How many games count toward the shadow comparison's pre-registered sample, from the ledgers alone. Never reads or scores an outcome."""
from __future__ import annotations

from ..evaluation import power


def official_games(entries: list[dict]) -> set[str]:
    return {e["game_id"] for e in entries if e["kind"] == "prediction" and e["prediction"]["status"] == "official"}


def shadow_status(primary: list[dict], shadow: list[dict], required: int, remaining_2026_regular: int | None = None) -> dict:
    """`paired` = games with an OFFICIAL entry in both ledgers (the only games the pre-registered comparison may use)."""
    p, s = official_games(primary), official_games(shadow)
    paired = p & s
    prov = lambda es: sum(e["kind"] == "prediction" and e["prediction"]["status"] == "provisional" for e in es)       # noqa: E731
    closed = lambda es: sum(e["kind"] == "window_closed" for e in es)                                                   # noqa: E731
    out = {"required": int(required), "paired_official_games": len(paired), "official_primary": len(p), "official_shadow": len(s),
           "windows_closed_without_official_primary": closed(primary), "windows_closed_without_official_shadow": closed(shadow),
           "provisional_primary": prov(primary), "provisional_shadow": prov(shadow), "remaining_to_target": max(0, required - len(paired)),
           "comparison_allowed": len(paired) >= required,
           "note": "no interim looks: the comparison is scored once, when paired official games reach the pre-registered number"}
    if remaining_2026_regular is not None:
        out["projection"] = {f"coverage_{int(c * 100)}": power.crossing(required, remaining_2026_regular, c) for c in (1.0, 0.9, 0.75)}
    return out
