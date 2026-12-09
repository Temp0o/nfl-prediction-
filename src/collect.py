"""Download historical NFL game results (nflverse schedules/games dataset)."""
import sys
from pathlib import Path
import urllib.request

URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
OUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "games.csv"


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL}")
    urllib.request.urlretrieve(URL, OUT)
    print(f"Saved {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    sys.exit(main())
