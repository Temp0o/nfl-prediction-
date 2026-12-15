"""The prospective selector on the REAL ledger entries (read-only; review rev8 follow-up). The synthetic fixtures in test_prospective.py could drift
from the real entry shape, as the injury rows did in R2; this pins that the selector reads the fields the ledger actually writes. No outcome is read."""
from pathlib import Path

import pandas as pd
import pytest

from nflpred.config import load_config
from nflpred.evaluation import prospective as PR
from nflpred.serving.ledger import read_entries

LEDGER = load_config().paths.root / "experiments" / "ledger"
pytestmark = [pytest.mark.skipif(not (LEDGER / "primary.jsonl").exists(), reason="no ledger"), pytest.mark.data]


@pytest.mark.parametrize("role", ["primary", "shadow"])
def test_the_selector_reads_real_ledger_entries_and_finds_exactly_the_eligible_fallbacks(role):
    path: Path = LEDGER / f"{role}.jsonl"
    before = path.read_bytes()
    entries = read_entries(path, role)
    preds = [e for e in entries if e.get("kind") == "prediction"]
    assert preds and all(e["role"] == role and e["prediction"]["role"] == role for e in preds)
    kick = {}
    for e in preds:
        kick.setdefault(e["game_id"], e["prediction"]["kickoff_utc"])
    games = pd.DataFrame({"game_id": list(kick), "kickoff_utc": list(kick.values())})
    sel = PR.select_entries(entries, games, allow_provisional_fallback=True, role=role).set_index("game_id")
    eligible = {e["game_id"] for e in preds if e["prediction"]["status"] == "provisional" and e["prediction"]["games_ahead_home"] == 0
                and e["prediction"]["games_ahead_away"] == 0 and pd.Timestamp(e["prediction"]["issued_at"]) < pd.Timestamp(kick[e["game_id"]])}
    official = {e["game_id"] for e in preds if e["prediction"]["status"] == "official"}
    assert set(sel.index[sel["source"] == PR.FALLBACK]) == eligible - official
    assert set(sel.index[sel["source"] == PR.OFFICIAL]) <= official
    assert path.read_bytes() == before                                    # read-only
