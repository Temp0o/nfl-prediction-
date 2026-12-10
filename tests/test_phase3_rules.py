"""The official-eligibility rule table is checked against the code, not trusted: every reason code is listed, every enforcement point and every proving
test exists."""
import ast
import re
from pathlib import Path

from nflpred.serving import rules

ROOT = Path(__file__).resolve().parents[1]


def _defined(path: Path) -> set[str]:
    names = set()
    for n in ast.walk(ast.parse(path.read_text())):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(n.name)
        elif isinstance(n, ast.Assign):
            names |= {t.id for t in n.targets if isinstance(t, ast.Name)}
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            names.add(n.target.id)
    return names


def test_every_reason_code_decide_status_can_emit_is_in_the_table_and_vice_versa():
    src = (ROOT / "nflpred/predictions/status.py").read_text()
    emitted = set(re.findall(r'reasons\.append\("([a-z_]+)"\)', src))
    listed = {r.reason for r in rules.RULES if r.reason}
    assert emitted == listed, f"emitted but not listed: {emitted - listed}; listed but never emitted: {listed - emitted}"


def test_every_enforcement_point_named_in_the_table_exists():
    for r in rules.RULES:
        assert r.enforced_in, r.id
        for ref in r.enforced_in:
            path, sym = ref.split("::")
            f = ROOT / path
            assert f.is_file(), f"{r.id}: {path} does not exist"
            assert sym.split(".")[-1] in _defined(f), f"{r.id}: {sym} is not defined in {path}"


def test_every_proving_test_named_in_the_table_exists():
    for r in rules.RULES:
        assert r.tests, r.id
        for ref in r.tests:
            path, name = ref.split("::")
            f = ROOT / path
            assert f.is_file(), f"{r.id}: {path} does not exist"
            assert name in _defined(f), f"{r.id}: {name} is not a test in {path}"


def test_ids_are_unique_and_every_unmet_outcome_is_a_known_one():
    ids = [r.id for r in rules.RULES]
    assert len(ids) == len(set(ids))
    assert {r.unmet for r in rules.RULES} <= {rules.PROVISIONAL, rules.WITHHELD, rules.IMPOSSIBLE, rules.REFUSED}
    assert {r.kind for r in rules.RULES} <= {"status", "write", "audit-only"}
    assert all(r.id in rules.render() for r in rules.RULES)
