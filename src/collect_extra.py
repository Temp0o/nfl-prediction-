"""Download extra nflverse datasets: per-game team stats (1999+) and injury reports (2009+)."""
from datetime import date
from pathlib import Path
import urllib.error
import urllib.request

BASE = "https://github.com/nflverse/nflverse-data/releases/download"
RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
SETS = {"stats_team": ("stats_team_week", 1999), "injuries": ("injuries", 2009)}


def main():
    for folder, (stem, first) in SETS.items():
        out = RAW / folder
        out.mkdir(parents=True, exist_ok=True)
        for y in range(first, date.today().year + 1):
            url = f"{BASE}/{folder}/{stem}_{y}.csv"
            try:
                urllib.request.urlretrieve(url, out / f"{stem}_{y}.csv")
            except urllib.error.HTTPError as e:
                print(f"skip {folder} {y}: HTTP {e.code}")
        print(f"{folder}: {len(list(out.glob('*.csv')))} seasons")


if __name__ == "__main__":
    main()
