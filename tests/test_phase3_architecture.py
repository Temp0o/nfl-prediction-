"""Architecture guards for the Phase 3 modules (AST scans, no data needed)."""
import ast
from pathlib import Path

import pytest

from test_phase2_architecture import imports, names

ROOT = Path(__file__).resolve().parent.parent / "nflpred"
PURE = ["status.py", "guard.py", "artifact.py", "engine.py", "types.py"]
SERVING = sorted((ROOT / "serving").glob("*.py"))
LIBRARY = [ROOT / "predictions" / n for n in PURE] + SERVING + [ROOT / "features" / "provenance.py", ROOT / "models" / "live_b0.py", ROOT / "phase3_config.py"]
SCORING = ("splits", "phase2_splits", "walkforward", "runner", "bootstrap", "promotion", "authorize")


def test_the_pure_prediction_modules_are_in_the_phase2_io_free_scan():
    """tests/test_phase2_contracts.py forbids file/network/db access in every nflpred/predictions/*.py; make sure these modules are inside that scan."""
    scanned = {p.name for p in (ROOT / "predictions").glob("*.py")}
    assert set(PURE) <= scanned


def test_pure_modules_do_no_io_and_need_no_scikit_learn():
    for n in PURE:
        p = ROOT / "predictions" / n
        imp = imports(p)
        assert not any(i.split(".")[0] in ("sklearn", "pandas", "sqlite3", "pathlib", "os", "shutil", "tempfile", "pickle", "requests", "urllib") for i in imp), (n, imp)
        calls = {c.func.id for c in ast.walk(ast.parse(p.read_text())) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)}
        assert not calls & {"open", "exec", "eval", "__import__", "print"}, (n, calls)


def test_library_code_is_not_coupled_to_the_cli_and_never_prints():
    for p in LIBRARY:
        imp = imports(p)
        assert not any("cli" in i.split(".")[-1] or i == "argparse" for i in imp), f"{p.name} imports the CLI machinery"
        tree = ast.parse(p.read_text())
        assert "print" not in {c.func.id for c in ast.walk(tree) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)}, f"{p.name} prints"
        assert not any(isinstance(n, ast.Attribute) and n.attr == "exit" for n in ast.walk(tree)), f"{p.name} exits"


def test_serving_and_fitting_code_cannot_reach_scoring_windows_or_market_data():
    """S1 fits and reports; it must not be able to authorise a reserved window, run a walk-forward, bootstrap, or read market tables."""
    for p in SERVING + [ROOT / "models" / "live_b0.py", ROOT / "predictions" / "engine.py"]:
        imp = imports(p)
        bad = [i for i in imp if i.split(".")[-1] in SCORING or ".splits" in i or "walkforward" in i or "promotion" in i or "lockbox" in i]
        assert not bad, f"{p.name} imports {bad}"
        n = names(p)
        assert not n & {"authorize", "authorize_window", "Splits", "walk_forward", "walk_forward_regression", "research_table"}, p.name
        src = p.read_text().lower()
        assert "market_game_lines" not in src and "spread_line" not in src and "moneyline" not in src, f"{p.name} touches market data"


def test_only_the_serving_package_touches_files_and_none_of_it_writes_a_ledger():
    for p in SERVING:                                              # code, not docstrings: no name, attribute or import mentions a ledger
        assert not [x for x in names(p) | imports(p) if "ledger" in x.lower()], p.name
    assert not (ROOT / "serving" / "ledger.py").exists() and not (ROOT / "predictions" / "ledger.py").exists()   # S2 only, after owner approval of D7/D8


def test_the_artifact_never_imports_the_fitting_code():
    imp = imports(ROOT / "predictions" / "artifact.py")
    assert not any("models" in i or "evaluation" in i for i in imp)


def test_features_provenance_respects_the_feature_rules():
    n = names(ROOT / "features" / "provenance.py")
    assert "research_table" not in n and "attach_labels" not in n and "oracle_starters" not in n
