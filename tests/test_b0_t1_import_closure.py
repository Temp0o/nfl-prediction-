"""The B0 and T1 paths never touch the legacy `src/` package, which reads market columns (provenance audit 2026-12-15, M7: the architecture tests are static
scans and cannot see an importlib load from a file path). A fresh interpreter installs an audit hook that records every file opened and every module
imported, imports the B0/T1 modules and RUNS the B0 margin walk on a small synthetic league; nothing under src/ may be opened or imported."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PROBE = r"""
import json, sys
from pathlib import Path
src = (Path(sys.argv[1]) / "src").resolve()
seen = []
def hook(event, args):
    if not args:
        return
    if event == "open" and isinstance(args[0], (str, bytes, Path)):
        name = args[0] if not isinstance(args[0], bytes) else args[0].decode()
    elif event == "exec":
        name = getattr(args[0], "co_filename", "")              # a module body run from a file, whether its source or its cached .pyc was read
    else:
        return
    try:
        p = Path(name).resolve()
    except Exception:
        return
    if p.is_relative_to(src):
        seen.append(str(p))
sys.addaudithook(hook)
import numpy as np, pandas as pd
import nflpred.models.game_model as G, nflpred.models.joint, nflpred.features.elo, nflpred.features.team_points, nflpred.features.points_baselines
import nflpred.evaluation.phase3_suite as P, nflpred.evaluation.straight_up, nflpred.evaluation.walkforward
EXTRA
rng = np.random.default_rng(0)
n = 3 * 60
fr = pd.DataFrame({"game_id": [f"g{i}" for i in range(n)], "season": np.repeat([2001, 2002, 2003], 60), "week": np.tile(np.arange(60) // 4 + 1, 3)})
for c in G.B0_FEATURES:
    fr[c] = rng.normal(size=n) if c in ("elo_diff", "rest_diff", "indoor_prior") else rng.integers(0, 2, n)
fr["home_score"] = rng.integers(10, 35, n) + (fr["elo_diff"] > 0) * 3
fr["away_score"] = rng.integers(10, 35, n)
fr["margin"] = fr["home_score"] - fr["away_score"]
fr["total"] = fr["home_score"] + fr["away_score"]
w = P.b0_margin_walk(fr, [2002, 2003])
assert len(w) == 120
print(json.dumps(sorted(set(seen))))
"""


def _run(extra: str = "") -> list:
    r = subprocess.run([sys.executable, "-c", PROBE.replace("EXTRA", extra), str(ROOT)], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_the_b0_and_t1_paths_open_nothing_from_the_legacy_src_package():
    assert _run() == []


def test_the_probe_does_see_a_legacy_load_by_file_path():
    """The legacy v0 loader uses importlib.util.spec_from_file_location, which never registers in sys.modules; the audit hook must still see it."""
    seen = _run("import nflpred.models.v0_honest as V\nV.legacy_features()")
    assert any(p.endswith("/src/features.py") for p in seen)                                  # the exec event names the source file even when the .pyc is read
