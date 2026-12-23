#!/usr/bin/env bash
# This week's picks: refresh the data, rebuild, validate, then print a read-only preview. Writes nothing to the ledgers.
# Run it at least once a week (see docs/OPERATOR_GUIDE.md). Extra arguments go to `predict preview`, e.g. --week 17 or --json.
set -euo pipefail
cd "$(dirname "$0")/.."
py="${PYTHON:-python3}"
"$py" -m nflpred data update >&2 || echo "data update failed: the preview below uses the data already on disk" >&2
"$py" -m nflpred data build >&2
"$py" -m nflpred data validate >&2 || echo "validation reported errors: the preview below says which" >&2
"$py" -m nflpred predict preview "$@"
