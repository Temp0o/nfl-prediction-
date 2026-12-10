"""Architecture guards for the Phase 2 library code (AST scans, no data needed)."""
import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent / "nflpred"
FEATURE_MODULES = sorted((ROOT / "features").glob("*.py"))
PHASE2_LIBRARY = [p for d in ("features", "predictions", "observations") if (ROOT / d).exists() for p in sorted((ROOT / d).glob("*.py"))]
PHASE2_LIBRARY += [ROOT / "evaluation" / n for n in ("regression.py", "calibration.py", "multiplicity.py", "phase2_suite.py", "qb_study.py")
                   if (ROOT / "evaluation" / n).exists()]
PHASE2_LIBRARY += [ROOT / "models" / n for n in ("game_model.py", "v0_honest.py") if (ROOT / "models" / n).exists()]


def imports(path: Path) -> set[str]:
    out = set()
    for n in ast.walk(ast.parse(path.read_text())):
        if isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            base = ("." * n.level) + (n.module or "")
            out.add(base)
            out |= {f"{base}.{a.name}" if base and not base.endswith(".") else f"{base}{a.name}" for a in n.names}
    return out


def names(path: Path) -> set[str]:
    return {n.attr for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, ast.Attribute)} | \
           {n.id for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, ast.Name)}


def test_feature_code_never_imports_labels_or_actual_starters():
    """R3: actual starters and outcomes are labels only; the feature builder and QB model cannot reach them."""
    for p in FEATURE_MODULES:
        if p.name == "labels.py":
            continue
        bad = [i for i in imports(p) if i.endswith("labels") or i.endswith("labels.attach_labels") or "oracle_starters" in i]
        assert not bad, f"{p.name} imports {bad}"
        assert "oracle_starters" not in names(p), p.name


def test_feature_code_reads_no_research_or_market_tables():
    for p in FEATURE_MODULES:
        if p.name in ("pit_check.py",):
            continue
        n = names(p)
        assert "research_table" not in n, f"{p.name} uses research_table"
        src = p.read_text().lower()
        assert "market_game_lines" not in src and "spread_line" not in src and "moneyline" not in src, f"{p.name} touches market data"


def test_library_code_is_not_coupled_to_the_cli():
    for p in PHASE2_LIBRARY:
        imp = imports(p)
        assert not any("cli" in i.split(".")[-1] or i == "argparse" for i in imp), f"{p.name} imports the CLI machinery: {imp}"
        tree = ast.parse(p.read_text())
        calls = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        assert "print" not in calls, f"{p.name} prints"
        assert not any(isinstance(n, ast.Attribute) and n.attr == "exit" and isinstance(n.value, ast.Name) and n.value.id == "sys"
                       for n in ast.walk(tree)), f"{p.name} calls sys.exit"


def test_cli_wrapper_is_the_only_phase2_module_that_prints():
    src = (ROOT / "cli_phase2.py").read_text()
    assert "print(" in src
    assert not any("cli_phase2" in i for p in PHASE2_LIBRARY for i in imports(p))


# ------------------------------------------------------------------ negative controls: the guards must be able to fail
def _write(tmp_path, src):
    p = tmp_path / "m.py"
    p.write_text(src)
    return p


@pytest.mark.parametrize("src", ["from .labels import attach_labels\n", "from . import labels\n", "import nflpred.features.labels\n"])
def test_guard_detects_a_labels_import(tmp_path, src):
    imp = imports(_write(tmp_path, src))
    assert any(i.endswith("labels") or i.endswith("labels.attach_labels") for i in imp), imp


def test_guard_detects_research_table_cli_print_and_exit(tmp_path):
    p = _write(tmp_path, "import sys, argparse\nfrom nflpred import cli\n\ndef f(pg):\n    pg.research_table('x')\n    print(1)\n    sys.exit(1)\n")
    assert "research_table" in names(p)
    assert any("cli" in i.split(".")[-1] or i == "argparse" for i in imports(p))
    tree = ast.parse(p.read_text())
    assert "print" in {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert any(isinstance(n, ast.Attribute) and n.attr == "exit" for n in ast.walk(tree))
