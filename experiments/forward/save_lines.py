"""Save the betting lines listed now for the games of one saved forward file. A benchmark kept apart from the predictions, never a model input.

    PYTHONPATH=. python experiments/forward/save_lines.py experiments/forward/2026_w17_<stamp>.json
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from nflpred.config import load_config
from nflpred.data.settings import load_data_cfg

COLUMNS = ("spread_line", "home_moneyline", "away_moneyline", "total_line")


def main(path: Path) -> None:
    ids = [g["game_id"] for g in json.loads(path.read_text())["games"]]
    lines = pd.read_csv(load_data_cfg(load_config()).raw_dir / "games" / "games.csv", low_memory=False).set_index("game_id")
    games = [{"game_id": g, **{c: (None if pd.isna(lines.loc[g, c]) else float(lines.loc[g, c])) for c in COLUMNS}} for g in ids]
    body = {"captured_at_utc": datetime.now(timezone.utc).isoformat(), "note": "benchmark only; never a model input; lines as listed at capture time", "games": games}
    out = path.with_name(f"{path.stem}_market_benchmark.json")
    with open(out, "x") as fh:
        fh.write(json.dumps(body, indent=1) + "\n")
    print(out)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
