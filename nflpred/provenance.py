"""Hashing and run provenance: what code, data and environment produced a result."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _json_default(o: Any):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def canonical_json(obj: Any) -> str:
    """Deterministic JSON: sorted keys, no whitespace."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_json_default)


def stable_hash(obj: Any, length: int | None = None) -> str:
    digest = sha256_bytes(canonical_json(obj).encode())
    return digest[:length] if length else digest


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git(root: Path, *args: str, strip: bool = True) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() if strip else out.stdout


# Paths whose changes do not alter model code, so they must not mark a run as "dirty".
_NON_CODE = ("experiments", "data")


def git_info(root: str | Path) -> dict:
    """Commit, branch and whether the code differs from that commit."""
    root = Path(root)
    commit = _git(root, "rev-parse", "HEAD")
    if commit is None:
        return {"commit": None, "branch": None, "dirty": None, "dirty_files": []}
    status = _git(root, "status", "--porcelain", "--untracked-files=all", "--", ".",
                  *[f":(exclude){p}" for p in _NON_CODE], strip=False) or ""
    files = [line[3:] for line in status.splitlines() if line.strip()]  # "XY path": status code is 2 chars + space
    return {"commit": commit, "branch": _git(root, "rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(files), "dirty_files": files[:20]}


def environment_info() -> dict:
    import pandas as pd
    import sklearn

    from . import __version__

    return {"nflpred": __version__, "python": sys.version.split()[0], "platform": platform.platform(),
            "pandas": pd.__version__, "numpy": np.__version__, "scikit_learn": sklearn.__version__}
