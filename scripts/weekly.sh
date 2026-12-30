#!/usr/bin/env bash
# The weekly routine: refresh the free data, rebuild and check it, save the next week's forecasts before kickoff, save the betting lines as a benchmark, rebuild the page.
# Run it between the Monday and Thursday games, and again on Sunday morning after the final injury reports. It trains nothing, changes no old file and writes nothing to the ledgers.
set -euo pipefail
cd "$(dirname "$0")/.."
py="${PYTHON:-python3}"
"$py" -m nflpred data update >&2
"$py" -m nflpred data update >&2     # twice on purpose: a file that changed during the first pass is caught by the second
"$py" -m nflpred data build >&2
"$py" -m nflpred data validate >&2
saved="$("$py" -m nflpred ui capture | tail -n 1)"
[ -f "$saved" ] || { echo "nothing was saved: $saved" >&2; exit 1; }
PYTHONPATH=. "$py" experiments/forward/save_lines.py "$saved" >&2
"$py" -m nflpred ui build
echo "Commit and push experiments/forward and site before the first kickoff: the push time is the proof that the picks came first." >&2
