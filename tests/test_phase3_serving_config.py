"""config/serving.toml: roles are disjoint, official issuance is held until the owner flips it, and the file validates strictly."""
import pytest

from nflpred.config import ConfigError
from nflpred.serving_config import load_serving_config

GOOD = """
[roles]
primary_model = "B0"
shadow_models = ["B0+F1_score_ridge"]
[issuance]
official_enabled = false
write_tolerance_seconds = 120
[ledger]
dir = "experiments/ledger"
"""


def write(tmp_path, text):
    p = tmp_path / "serving.toml"
    p.write_text(text)
    return p


def test_the_committed_serving_config_holds_official_issuance_until_g2():
    c = load_serving_config()
    assert c.primary_model == "B0" and c.shadow_models == ("B0+F1_score_ridge",)
    assert c.official_enabled is False                       # G2: flipped only in a commit the owner approves
    assert c.ledger_file("primary") != c.ledger_file("shadow")
    assert c.role_of("B0") == "primary" and c.role_of("B0+F1_score_ridge") == "shadow" and c.role_of("anything-else") is None


def test_a_model_cannot_hold_two_roles(tmp_path):
    with pytest.raises(ConfigError, match="two roles"):
        load_serving_config(write(tmp_path, GOOD.replace('["B0+F1_score_ridge"]', '["B0"]')))


@pytest.mark.parametrize("bad,match", [
    ("official_enabled = false", "official_enabled = 0"),
    ("write_tolerance_seconds = 120", "write_tolerance_seconds = 0"),
    ("write_tolerance_seconds = 120", "write_tolerance_seconds = 100000"),
    ('dir = "experiments/ledger"', 'dir = "/etc/ledger"'),
    ('dir = "experiments/ledger"', 'dir = "../elsewhere"'),
])
def test_invalid_values_are_refused(tmp_path, bad, match):
    with pytest.raises(ConfigError):
        load_serving_config(write(tmp_path, GOOD.replace(bad, match)))


def test_a_missing_section_is_refused(tmp_path):
    with pytest.raises(ConfigError, match="missing"):
        load_serving_config(write(tmp_path, '[roles]\nprimary_model = "B0"\nshadow_models = []\n'))


def test_the_config_hash_changes_when_the_switch_flips(tmp_path):
    a = load_serving_config(write(tmp_path, GOOD))
    b = load_serving_config(write(tmp_path, GOOD.replace("official_enabled = false", "official_enabled = true")))
    assert a.hash() != b.hash() and b.official_enabled is True
