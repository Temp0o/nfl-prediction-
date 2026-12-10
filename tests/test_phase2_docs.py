"""docs/FEATURES.md is generated from the registry and the recorded screening decision, so it cannot drift."""
from pathlib import Path

from nflpred.features import docs, registry

ROOT = Path(__file__).resolve().parents[1]


def test_committed_feature_catalogue_is_current():
    committed = (ROOT / "docs" / "FEATURES.md").read_text(encoding="utf-8")
    assert committed == docs.render(ROOT), "docs/FEATURES.md is stale; run: python -m nflpred phase2 features-doc"


def test_catalogue_lists_every_registered_group_and_every_family_member_with_a_verdict():
    text = docs.render(ROOT)
    for name, g in registry.all_groups().items():
        if g.version != "test":
            assert f"### `{name}`" in text
    for fid in ("F1_score_ridge", "F9_qb_expected_value", "F10_qb_uncertainty"):
        assert fid in text
    assert "instrument_lookahead_possible" in text and "not demonstrated" in text


def test_throwaway_test_groups_never_reach_the_catalogue():
    registry.register(name="zz_throwaway", version="test", fn=lambda ctx: None, tier="schedule", columns=("a",), description="d", why="w")
    assert "zz_throwaway" not in docs.render(ROOT)
