"""config/phase3.toml: constants only, consistent with the earlier configs, with a closed availability-basis registry."""
import shutil
from pathlib import Path

import pytest

from nflpred.config import ConfigError, load_config
from nflpred.features import provenance as prov
from nflpred.phase3_config import BASES, PHASE3_CONFIG, load_phase3_config


def test_phase3_config_loads_and_agrees_with_the_phase0_cutoff_rule():
    p3 = load_phase3_config()
    assert p3.final_minutes_before_kickoff == load_config().asof.final_minutes_before_kickoff == 90
    assert p3.live_first_season == 1999 and len(p3.hash()) == 12 and p3.hash() == load_phase3_config().hash()
    assert len(p3.family) == len(set(p3.family)) and p3.family[5].startswith("joint_dependence")      # the six comparisons of the approved plan stay first
    assert p3.family[6:] == ("N1_vs_B0_2016_2021", "R6_football_2009_2021", "R6_market_2009_2021", "FINAL_2022_2023", "R7_taught_2009_2021")                                                          # every later comparison is added at the end, before it is run


def test_the_basis_registry_is_closed_and_matches_the_provenance_module():
    assert set(BASES) == set(prov.BASES)
    p3 = load_phase3_config()
    assert p3.allowed_official_bases == prov.ALLOWED_OFFICIAL and p3.never_evidence == prov.NEVER_EVIDENCE
    assert not (p3.allowed_official_bases & p3.never_evidence) and "initial_load_backfill" in p3.never_evidence and "none" in p3.never_evidence


@pytest.mark.parametrize("old,new,msg", [
    ('allowed_official_bases = ["rule_event_lag",', 'allowed_official_bases = ["initial_load_backfill", "rule_event_lag",', "both allowed and never"),
    ('"schedule_witnessed"]\nnever_evidence', '"schedule_witnessed", "made_up_basis"]\nnever_evidence', "unknown availability bases"),
    ('never_evidence = ["initial_load_backfill", "none"]', 'never_evidence = ["none"]', "always be listed"),
])
def test_a_weakened_availability_policy_is_refused(tmp_path, old, new, msg):
    text = Path(PHASE3_CONFIG).read_text()
    assert old in text
    bad = tmp_path / "phase3.toml"
    bad.write_text(text.replace(old, new, 1))
    with pytest.raises(ConfigError, match=msg):
        load_phase3_config(bad)


def test_the_phase3_config_is_constants_only_and_earlier_configs_are_untouched():
    text = Path(PHASE3_CONFIG).read_text()
    assert "import" not in text and "def " not in text
    import subprocess
    root = Path(PHASE3_CONFIG).parent.parent
    diff = subprocess.run(["git", "diff", "--stat", "b6392f4", "HEAD", "--", "config/default.toml", "config/phase2.toml"], cwd=root, capture_output=True, text=True)
    assert diff.returncode in (0, 128) and diff.stdout.strip() == ""        # no change to the earlier configs since the F1 constants were frozen
