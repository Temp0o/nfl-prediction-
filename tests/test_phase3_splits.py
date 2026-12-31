"""The Phase 3 window authoriser (evaluation/phase3_splits.py): chained, locked, git-checked window-use log; gates read from the committed file on disk; tokens bound to
their comparison; the residual table's measured out-of-sample guard. Synthetic and temporary-directory only: no real window is scored and the real log is never written."""
import json
import re
import shutil
import subprocess
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nflpred.config import load_config
from nflpred.evaluation import market
from nflpred.evaluation import phase3_splits as S
from nflpred.evaluation.phase2_splits import authorize_window as authorize_phase2
from nflpred.evaluation.splits import ScoredSeasons, SplitError, Splits
from nflpred.features.config import load_phase2_config
from nflpred.phase3_config import load_phase3_config

REAL = Path(__file__).resolve().parent.parent


def _git(root, *args):
    return subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.com", *args], cwd=root, check=True, capture_output=True, text=True).stdout


class Env:
    """A throwaway project root with the real gate file (optionally a git repository) and a configuration pointing at it."""

    def __init__(self, tmp: Path, git: bool):
        self.root = tmp
        (tmp / "config").mkdir()
        text = (REAL / "config" / "phase3.toml").read_text()                                      # the real file, with every gate shut again whatever the project's own state is
        for gate, shut in (("g3_cleared", "false"), ("validation_candidates", "[]"), ("contaminated_descriptive", "false")):
            text, n = re.subn(rf"^{gate} = (\[[^\]]*\]|\S+)", f"{gate} = {shut}", text, flags=re.M)
            assert n == 1, gate
        (tmp / "config" / "phase3.toml").write_text(text)
        shutil.copy(REAL / "config" / "phase2.toml", tmp / "config" / "phase2.toml")             # the window definitions are read from the root too
        if git:
            _git(tmp, "init", "-q")
            self.commit("gate file")
        self.git = git
        self.p2 = load_phase2_config()
        self.cfg = load_config(root=tmp)
        self.reload()

    def reload(self):
        self.p3 = load_phase3_config(self.root / "config" / "phase3.toml")

    @property
    def gate_path(self) -> Path:
        return self.root / "config" / "phase3.toml"

    @property
    def log_path(self) -> Path:
        return self.root / S.WINDOW_USE_LOG

    def commit(self, msg="change"):
        _git(self.root, "add", "-A")
        _git(self.root, "commit", "-q", "--allow-empty", "-m", msg)

    def edit_gate(self, old: str, new: str, commit: bool = True):
        text = self.gate_path.read_text()
        assert old in text
        self.gate_path.write_text(text.replace(old, new))
        if commit:
            self.commit("gate edit")
        self.reload()

    def seed_log(self):
        """A protected window needs a window-use log that exists and is committed (in the real project the tune study wrote and committed it long before G3)."""
        if self.git and not self.log_path.exists():
            self.auth("tune", reason="seed the log")
            self.commit("window-use log")

    def open_confirm(self, commit=True):
        self.seed_log()
        self.edit_gate("g3_cleared = false", "g3_cleared = true", commit)

    def register(self, ids: list[str], commit=True):
        self.seed_log()
        self.edit_gate("validation_candidates = []", "validation_candidates = " + json.dumps(ids), commit)

    def auth(self, window="tune", **kw):
        return S.authorize(self.cfg, self.p2, self.p3, window, reason=kw.pop("reason", "unit test"), **kw)


@pytest.fixture()
def env(tmp_path, monkeypatch):
    e = Env(tmp_path, git=False)
    monkeypatch.setattr(S, "_REPO_ROOT", e.root.resolve())                         # the throwaway root stands in for the package's own repository
    return e


@pytest.fixture()
def genv(tmp_path, monkeypatch):
    e = Env(tmp_path, git=True)
    monkeypatch.setattr(S, "_REPO_ROOT", e.root.resolve())
    return e


# ------------------------------------------------------------------ the tune window and the log
def test_the_tune_window_is_authorised_and_the_chained_log_line_exists_before_the_token_is_returned(env):
    tok = env.auth("tune")
    assert tok.seasons == tuple(range(2009, 2016)) and tok.purpose == "dev" and tok.window == "tune"
    lines = S.read_log(env.log_path)
    assert [e["event"] for e in lines] == ["backfilled", "backfilled", "backfilled", "authorised"]
    assert [e["id"] for e in lines[:3]] == ["W1", "W2", "W3"] and lines[3]["window"] == "tune" and lines[3]["seasons"] == list(range(2009, 2016))
    assert lines[0]["prev"] == "" and all(lines[k]["prev"] != lines[k - 1]["prev"] for k in range(1, 4))
    S.record_completed(env.cfg, env.p3, window="tune", comparison=None, run_id="r1")
    assert S.read_log(env.log_path)[-1]["event"] == "completed"


def test_scoring_is_refused_when_the_log_line_cannot_be_written(env):
    (env.root / "experiments").write_text("a file where the log directory must be")
    with pytest.raises(S.Phase3ScopeError, match="cannot open the window-use log"):
        env.auth("tune")


def test_a_log_whose_write_fails_returns_no_token(env, monkeypatch):
    def boom(self, entry):
        raise S.Phase3ScopeError("disk full")
    monkeypatch.setattr(S.WindowLog, "append", boom)
    with pytest.raises(S.Phase3ScopeError, match="disk full"):
        env.auth("tune")


def test_no_log_path_can_be_supplied_and_the_log_location_is_fixed_by_the_configuration(env):
    with pytest.raises(TypeError):
        S.authorize(env.cfg, env.p2, env.p3, "tune", reason="x", log_path=env.root / "elsewhere.jsonl")
    env.auth("tune")
    assert env.log_path.exists() and env.log_path == env.root / "experiments" / "phase3" / "window_use.jsonl"


# ------------------------------------------------------------------ the log is tamper-evident
def _lines(env):
    return env.log_path.read_text().split("\n")[:-1]


def test_editing_a_line_breaks_the_chain(env):
    env.auth("tune")
    env.auth("tune")
    ls = _lines(env)
    e = json.loads(ls[3])
    e["seasons"] = [2009]
    ls[3] = json.dumps(e, sort_keys=True, separators=(",", ":"))
    env.log_path.write_text("\n".join(ls) + "\n")
    with pytest.raises(S.Phase3ScopeError, match="breaks the hash chain"):
        env.auth("tune")


def test_deleting_a_middle_line_or_the_first_breaks_the_chain(env):
    env.auth("tune")
    env.auth("tune")
    ls = _lines(env)
    for drop in (0, 2):
        env.log_path.write_text("\n".join(ls[:drop] + ls[drop + 1:]) + "\n")
        with pytest.raises(S.Phase3ScopeError, match="breaks the hash chain"):
            env.auth("tune")


def test_a_truncated_write_or_corrupt_line_is_refused(env):
    env.auth("tune")
    text = env.log_path.read_text()
    env.log_path.write_text(text[:-5])                                                 # the last line lost its newline and its tail
    with pytest.raises(S.Phase3ScopeError, match="not newline-terminated"):
        env.auth("tune")
    env.log_path.write_text(text + "not json\n")
    with pytest.raises(S.Phase3ScopeError, match="not valid JSON"):
        env.auth("tune")


def test_truncating_a_tracked_log_back_to_a_valid_prefix_is_refused_against_the_committed_version(genv):
    genv.auth("tune")
    genv.auth("tune")
    genv.commit("log")
    ls = _lines(genv)
    genv.log_path.write_text("\n".join(ls[:-1]) + "\n")                                # a perfectly chain-valid prefix: only git can tell it lost a line
    assert len(S.read_log(genv.log_path)) == len(ls) - 1
    with pytest.raises(S.Phase3ScopeError, match="not an extension of its committed version"):
        genv.auth("tune")
    genv.log_path.write_text("")                                                       # emptying it is the same attack
    with pytest.raises(S.Phase3ScopeError, match="not an extension of its committed version"):
        genv.auth("tune")
    genv.log_path.unlink()                                                             # and so is deleting it
    with pytest.raises(S.Phase3ScopeError, match="not an extension of its committed version"):
        genv.auth("tune")


def test_a_tracked_log_that_grows_is_accepted_and_the_chain_stays_valid(genv):
    genv.auth("tune")
    genv.commit("log")
    genv.auth("tune")
    assert len(S.read_log(genv.log_path)) == 3 + 1 + 1


def test_concurrent_authorisations_serialise_under_the_file_lock_and_keep_one_valid_chain(env):
    errors = []

    def go():
        try:
            env.auth("tune")
        except BaseException as e:                                                     # noqa: BLE001
            errors.append(e)
    threads = [threading.Thread(target=go) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors
    entries = S.read_log(env.log_path)                                                 # verifies the whole chain
    assert sum(e["event"] == "authorised" for e in entries) == 8 and sum(e["event"] == "backfilled" for e in entries) == 3


# ------------------------------------------------------------------ the gates are read from the file on disk
def test_the_committed_gates_match_the_season_policy():
    """2016-2021 was opened by the owner's mission of 2026-12-31 (docs/research/SEASON_POLICY_2026-12-31.md); 2022-2023 is open to one frozen model per track; the contaminated seasons are shut."""
    g = load_phase3_config().raw["gates"]
    assert g["g3_cleared"] is True and g["validation_candidates"] == ["N1h:3175e13b0be2", "market-1:bf7e8988b922"] and g["contaminated_descriptive"] is False
    assert "Written and committed **before** any model was scored" in (REAL / "docs" / "research" / "SEASON_POLICY_2026-12-31.md").read_text()


def test_the_confirm_window_is_closed_until_g3_is_recorded_in_the_committed_file(genv):
    comp = genv.p3.family[0]
    with pytest.raises(S.Phase3ScopeError, match="g3_cleared"):
        genv.auth("confirm", comparison=comp)
    assert S.read_log(genv.log_path) == []                                             # a refusal leaves no authorisation line


def test_an_in_memory_edit_of_the_gates_cannot_open_a_window(genv):
    from nflpred.phase3_config import Phase3Cfg
    raw = json.loads(json.dumps(genv.p3.raw))
    raw["gates"]["g3_cleared"] = True
    forged = Phase3Cfg(raw)
    with pytest.raises(S.Phase3ScopeError, match="differs from config/phase3.toml on disk"):
        S.authorize(genv.cfg, genv.p2, forged, "confirm", reason="x", comparison=genv.p3.family[0])
    with pytest.raises(S.Phase3ScopeError, match="differs from config/phase3.toml on disk"):
        S.authorize(genv.cfg, genv.p2, forged, "tune", reason="x")                      # the tune window too: no authorisation from a modified object


def test_an_uncommitted_gate_edit_does_not_open_the_confirm_window_and_a_committed_one_does(genv):
    comp = genv.p3.family[0]
    genv.open_confirm(commit=False)                                                    # edited on disk, not committed
    with pytest.raises(S.Phase3ScopeError, match="uncommitted changes"):
        genv.auth("confirm", comparison=comp)
    genv.commit("g3 recorded")
    tok = genv.auth("confirm", comparison=comp)
    assert tok.seasons == tuple(range(2016, 2022)) and tok.comparison == comp and tok.window == "confirm"


def test_the_confirm_window_needs_a_git_repository_and_a_tracked_gate_file(env, tmp_path, monkeypatch):
    env.open_confirm(commit=False)                                                     # not a git repository at all
    with pytest.raises(S.Phase3ScopeError, match="not a git repository"):
        env.auth("confirm", comparison=env.p3.family[0])
    second = tmp_path / "second"
    second.mkdir()
    other = Env(second, git=False)
    monkeypatch.setattr(S, "_REPO_ROOT", second.resolve())
    _git(second, "init", "-q")                                                         # a repository whose gate file was never added
    other.open_confirm(commit=False)
    with pytest.raises(S.Phase3ScopeError, match="not tracked by git"):
        other.auth("confirm", comparison=other.p3.family[0])


def test_the_confirm_window_is_used_once_per_declared_comparison_and_an_undeclared_one_is_refused(genv):
    genv.open_confirm()
    comp = genv.p3.family[0]
    with pytest.raises(S.Phase3ScopeError, match="not a declared K3 comparison"):
        genv.auth("confirm", comparison="some_new_comparison")
    with pytest.raises(S.Phase3ScopeError, match="not a declared K3 comparison"):
        genv.auth("confirm", comparison=None)
    genv.auth("confirm", comparison=comp)
    genv.commit("use of the first comparison")                                          # every use of a protected window is a commit before the next
    with pytest.raises(S.Phase3ScopeError, match="once per declared comparison"):
        genv.auth("confirm", comparison=comp, reason="again")
    genv.auth("confirm", comparison=genv.p3.family[1])                                   # a different declared comparison is a different use


def test_a_run_that_crashed_after_authorisation_has_still_used_its_window(genv):
    """The `authorised` line is the use: there is no way to un-use a window by failing to record `completed`."""
    genv.open_confirm()
    comp = genv.p3.family[0]
    genv.auth("confirm", comparison=comp)
    assert [e["event"] for e in S.read_log(genv.log_path)][-1] == "authorised"          # no `completed` line was ever written
    genv.commit("use")
    with pytest.raises(S.Phase3ScopeError, match="once per declared comparison"):
        genv.auth("confirm", comparison=comp)


def test_validation_needs_a_registered_committed_candidate_list_each_scored_once_and_a_lifetime_cap(genv):
    comp = genv.p3.family[0]
    with pytest.raises(S.Phase3ScopeError, match="registered frozen candidate list"):
        genv.auth("validation", comparison=comp, candidates=(("mdl-a", "h1"),))
    genv.register(["a:1", "b:2", "c:3", "d:4"])
    with pytest.raises(S.Phase3ScopeError, match="registered frozen candidate list"):
        genv.auth("validation", comparison=comp, candidates=(("a", "1"),))              # more than the allowed number registered
    genv.edit_gate('validation_candidates = ["a:1", "b:2", "c:3", "d:4"]', 'validation_candidates = ["a:1", "b:2", "c:3"]')
    with pytest.raises(S.Phase3ScopeError, match="registered list"):
        genv.auth("validation", comparison=comp, candidates=(("z", "9"),))
    with pytest.raises(S.Phase3ScopeError, match="registered list"):
        genv.auth("validation", comparison=comp, candidates=())
    tok = genv.auth("validation", comparison=comp, candidates=(("a", "1"),))
    assert tok.purpose == "validation" and tok.seasons == (2022, 2023) and tok.candidates == ("a:1",)
    genv.commit("use")
    with pytest.raises(S.Phase3ScopeError, match="once each"):
        genv.auth("validation", comparison=comp, candidates=(("a", "1"),))
    genv.auth("validation", comparison=comp, candidates=(("b", "2"), ("c", "3")))


def test_the_lifetime_validation_cap_holds_even_if_the_registered_list_is_swapped(genv):
    comp = genv.p3.family[0]
    genv.register(["a:1", "b:2", "c:3"])
    genv.auth("validation", comparison=comp, candidates=(("a", "1"), ("b", "2"), ("c", "3")))
    genv.commit("use")
    genv.edit_gate('["a:1", "b:2", "c:3"]', '["d:4", "e:5", "f:6"]')                     # a fresh list of three: allowed by the list rule, refused by the lifetime cap
    with pytest.raises(S.Phase3ScopeError, match="lifetime cap"):
        genv.auth("validation", comparison=comp, candidates=(("d", "4"),))


def test_the_contaminated_seasons_have_no_scoring_path_and_the_descriptive_purpose_is_closed_by_default(genv):
    with pytest.raises(S.Phase3ScopeError, match="descriptive purpose only"):
        genv.auth("contaminated")
    with pytest.raises(S.Phase3ScopeError, match="closed"):
        S.authorize_descriptive(genv.cfg, genv.p2, genv.p3, reason="x")
    assert S.read_log(genv.log_path) == []


def test_the_descriptive_report_is_one_report_logged_as_not_pristine_in_both_logs(genv):
    genv.seed_log()
    genv.edit_gate("contaminated_descriptive = false", "contaminated_descriptive = true")
    tok = S.authorize_descriptive(genv.cfg, genv.p2, genv.p3, reason="one descriptive report")
    assert tok.window == "contaminated" and tok.seasons == (2024, 2025)
    last = S.read_log(genv.log_path)[-1]
    assert last["window"] == "contaminated" and last["pristine"] is False
    lock = [json.loads(x) for x in genv.cfg.paths.lockbox_log.read_text().splitlines()]
    assert lock[-1]["pristine"] is False and lock[-1]["purpose"] == "contaminated_descriptive"
    genv.commit("use")
    with pytest.raises(S.Phase3ScopeError, match="already been produced"):
        S.authorize_descriptive(genv.cfg, genv.p2, genv.p3, reason="a second one")


def test_the_warmup_pool_authorisation_is_always_logged_and_is_not_a_scoring_token(env):
    pool = S.authorize_pool(env.cfg, env.p2, env.p3, reason="unit test")
    assert pool.seasons == tuple(range(2003, 2009)) and not isinstance(pool, ScoredSeasons)
    last = S.read_log(env.log_path)[-1]
    assert last["window"] == "warmup_pool" and last["purpose"] == "residual_pool" and last["seasons"] == list(range(2003, 2009))
    with pytest.raises(SplitError):
        Splits(env.cfg.splits).authorize(pool.seasons, "dev", "x")                     # Phase 0 refuses the warm-up seasons for scoring


# ------------------------------------------------------------------ the token is bound to its use
def test_a_confirm_token_works_for_its_comparison_only_and_phase0_and_phase2_tokens_are_not_accepted(genv):
    genv.open_confirm()
    comp = genv.p3.family[0]
    tok = genv.auth("confirm", comparison=comp)
    assert S.require_phase3(tok, windows=("confirm",), comparison=comp) is tok
    with pytest.raises(S.Phase3ScopeError, match="issued for the comparison"):
        S.require_phase3(tok, comparison=genv.p3.family[1])
    with pytest.raises(S.Phase3ScopeError, match="not allowed on the 'confirm' window"):
        S.require_phase3(tok, windows=("tune",), comparison=comp)
    raw = authorize_phase2(genv.cfg, genv.p2, "confirm", "a Phase 2 door")              # Phase 2's own door still mints a token for the confirm seasons ...
    with pytest.raises(TypeError, match="Phase 3 scoring token"):
        S.require_phase3(raw)                                                           # ... which no Phase 3 consumer accepts
    with pytest.raises(TypeError, match="Phase 3 scoring token"):
        market.load_market(genv.cfg, raw)
    forged = S.Phase3Scored(seasons=raw.seasons, purpose=raw.purpose, reason="forged", touches_lockbox=False, _token=raw._token, window="confirm", comparison=comp, candidates=(),
                            _entry="x", _seal="y")
    with pytest.raises(TypeError, match="not issued by"):
        S.require_phase3(forged, comparison=comp)                                       # without the process secret a hand-built token has no valid seal


def test_the_market_reader_returns_only_authorised_seasons_and_needs_a_phase3_token(env):
    with pytest.raises(TypeError):
        market.load_market(env.cfg, (2009, 2010))
    real = load_config()
    if not (real.paths.data / "v1" / "processed" / "market" / "market_game_lines.csv.gz").exists():
        pytest.skip("needs the Phase 1 market table")
    (env.root / "data").symlink_to(real.paths.root / "data")                            # the Phase 1 tables, read only
    tok = env.auth("tune")                                                            # the log is the temporary one; the real log is never written by a test
    m = market.load_market(env.cfg, tok)
    assert set(m["season"]) <= set(tok.seasons) and len(m) > 1000
    f = market.market_forecasts(m)
    assert np.allclose(f["mu_h"] - f["mu_a"], f["mu_m"]) and np.allclose(f["mu_h"] + f["mu_a"], f["mu_t"])


# ------------------------------------------------------------------ the residual table
def _table(seasons, known=None, origin=None, n=30, **over):
    rows = []
    rng = np.random.default_rng(18)
    for s in seasons:
        for i in range(n):
            cutoff = pd.Timestamp(f"{s}-09-01", tz="UTC").value + i * 86_400_000_000_000
            rows.append({"game_id": f"{s}_{i}", "season": s, "week": 1 + i % 17, "mu_m": 0.0, "mu_t": 45.0, "m": float(rng.normal(0, 13)), "t": float(45 + rng.normal(0, 13)),
                         "train_max_known_ns": (cutoff - 3_600_000_000_000) if known is None else known(s, cutoff), "cutoff_ns": cutoff, "origin": origin(s) if origin else S.POOL})
    df = pd.DataFrame(rows)
    for k, v in over.items():
        df[k] = v
    return df


def test_a_pool_contains_only_earlier_out_of_sample_seasons_from_the_declared_start_and_honours_through_season():
    t = S.ResidualTable(_table(range(2003, 2012), origin=lambda s: S.POOL if s < 2009 else S.SCORED))
    pool = t.pool_for(2010, 2003)
    assert pool.n == 7 * 30                                                            # seasons 2003..2009 only
    assert t.pool_for(2009, 2003).n == 6 * 30 and t.pool_for(2010, 2005).n == 5 * 30    # start_season is honoured
    assert t.pool_for(2011, 2003, through_season=2008).n == 6 * 30                      # a validation-style cap
    r = t.df[t.df["season"].between(2003, 2009)]
    assert np.array_equal(np.sort(pool.r_m), np.sort((r["m"] - r["mu_m"]).to_numpy()))
    with pytest.raises(S.Phase3ScopeError, match="missing seasons"):
        S.ResidualTable(_table([2003, 2004, 2006, 2007])).pool_for(2008, 2003)         # a gap is refused, never silently skipped


def test_an_in_sample_residual_cannot_be_built_into_the_table_or_a_pool():
    with pytest.raises(S.Phase3ScopeError, match="in-sample"):
        S.ResidualTable(_table(range(2003, 2008), known=lambda s, cut: cut))             # a result available AT the cutoff was used (strictness)
    with pytest.raises(S.Phase3ScopeError, match="in-sample"):
        S.ResidualTable(_table(range(2003, 2008), known=lambda s, cut: cut + 1))
    df = _table(range(2003, 2008))
    df.loc[df["game_id"] == "2005_3", "train_max_known_ns"] = df.loc[df["game_id"] == "2005_3", "cutoff_ns"] + 5
    with pytest.raises(S.Phase3ScopeError, match="1 residual"):
        S.ResidualTable(df)                                                             # one leaking game is enough
    t = S.ResidualTable(_table(range(2003, 2010)))                                      # control: a clean table builds, the target season's own residuals never enter its pool
    p = t.pool_for(2007, 2003)
    own = t.df[t.df["season"] == 2007]
    assert p.n == 4 * 30 and not np.isin((own["m"] - own["mu_m"]).to_numpy(), p.r_m).any()


@pytest.mark.parametrize("column", ["m", "t", "mu_m", "mu_t", "train_max_known_ns", "cutoff_ns", "season"])
def test_a_missing_or_non_finite_value_is_refused_not_dropped(column):
    df = _table(range(2003, 2005))
    df[column] = df[column].astype(float)
    df.loc[3, column] = np.nan
    with pytest.raises(S.Phase3ScopeError, match="missing or non-finite"):
        S.ResidualTable(df)
    df.loc[3, column] = np.inf
    with pytest.raises(S.Phase3ScopeError, match="missing or non-finite"):
        S.ResidualTable(df)


def test_duplicate_games_bad_origins_and_missing_columns_are_refused():
    df = _table(range(2003, 2005))
    with pytest.raises(S.Phase3ScopeError, match="duplicate game_id"):
        S.ResidualTable(pd.concat([df, df.iloc[:1]], ignore_index=True))
    with pytest.raises(S.Phase3ScopeError, match="origin must be"):
        S.ResidualTable(_table(range(2003, 2005), origin=lambda s: "maybe"))
    with pytest.raises(ValueError, match="missing"):
        S.ResidualTable(df.drop(columns=["cutoff_ns"]))
    with pytest.raises(ValueError, match="missing"):
        S.ResidualTable(df.rename(columns={"train_max_known_ns": "train_max_season"}))   # the old, unmeasured column is not accepted


def test_build_assigns_origin_from_the_two_tokens_and_refuses_unauthorised_or_overlapping_seasons(env):
    pool = S.authorize_pool(env.cfg, env.p2, env.p3, reason="x")
    tune = env.auth("tune")
    df = _table(range(2003, 2016)).drop(columns=["origin"])
    t = S.ResidualTable.build(df, pool, tune)
    assert set(t.df.loc[t.df["origin"] == S.POOL, "season"]) == set(range(2003, 2009)) and set(t.df.loc[t.df["origin"] == S.SCORED, "season"]) == set(range(2009, 2016))
    with pytest.raises(S.Phase3ScopeError, match="neither authorised"):
        S.ResidualTable.build(_table(range(2003, 2017)).drop(columns=["origin"]), pool, tune)           # 2016 is in neither token: confirm rows cannot ride in
    with pytest.raises(TypeError):
        S.ResidualTable.build(df, tune, tune)                                                              # a scoring token is not a pool token
    with pytest.raises(TypeError):
        S.ResidualTable.build(df, pool, pool)


def test_scored_rows_need_a_phase3_token_return_only_scored_rows_and_never_pool_rows(env):
    pool = S.authorize_pool(env.cfg, env.p2, env.p3, reason="x")
    tune = env.auth("tune")
    t = S.ResidualTable.build(_table(range(2003, 2012)).drop(columns=["origin"]), pool, tune)
    rows = t.scored_rows(tune)
    assert set(rows["season"]) == set(range(2009, 2012)) and (rows["origin"] == S.SCORED).all()
    with pytest.raises(TypeError):
        t.scored_rows(pool)                                                              # a pool token cannot select rows to report
    raw = authorize_phase2(env.cfg, env.p2, "tune", "a Phase 2 door")
    with pytest.raises(TypeError, match="Phase 3 scoring token"):
        t.scored_rows(raw)                                                                # a Phase 0/2 token is not accepted either
    warm = S.ResidualTable(_table(range(2003, 2009), origin=lambda s: S.POOL))
    assert warm.scored_rows(tune).empty                                                   # even a scoring token that names warm-up seasons cannot return pool rows
    clash = _table(range(2009, 2012), origin=lambda s: S.POOL)
    with pytest.raises(S.Phase3ScopeError, match="marked as warm-up pool"):
        S.ResidualTable(clash).scored_rows(tune)


def test_concat_tables_revalidates(env):
    a, b = _table(range(2003, 2005)), _table(range(2005, 2007))
    assert len(S.concat_tables(S.ResidualTable(a), S.ResidualTable(b)).df) == 4 * 30
    with pytest.raises(S.Phase3ScopeError, match="duplicate"):
        S.concat_tables(S.ResidualTable(a), S.ResidualTable(a))


# ------------------------------------------------------------------ authoriser v2: the S4 re-review's attacks, each of which must now refuse
def test_a_sealed_token_cannot_be_altered_into_another_window_or_comparison(genv):
    """`dataclasses.replace`, `copy` plus `object.__setattr__` and direct construction all used to turn a tune token into a confirm one."""
    import copy
    import dataclasses
    genv.open_confirm()
    tune = genv.auth("tune")
    genv.commit("tune use")
    comp = genv.p3.family[0]
    real = genv.auth("confirm", comparison=comp)
    assert S.require_phase3(real, windows=("confirm",), comparison=comp) is real
    forged_replace = dataclasses.replace(tune, window="confirm", comparison=comp, seasons=tuple(range(2016, 2022)))
    with pytest.raises(TypeError, match="not issued by|altered"):
        S.require_phase3(forged_replace, comparison=comp)
    forged_copy = copy.copy(tune)
    object.__setattr__(forged_copy, "window", "confirm")
    object.__setattr__(forged_copy, "seasons", tuple(range(2016, 2022)))
    with pytest.raises(TypeError, match="not issued by|altered"):
        S.require_phase3(forged_copy, comparison=None)
    other_comp = dataclasses.replace(real, comparison=genv.p3.family[1])                 # a token for one comparison relabelled as another
    with pytest.raises(TypeError, match="not issued by|altered"):
        S.require_phase3(other_comp, comparison=genv.p3.family[1])
    wider = dataclasses.replace(real, seasons=tuple(range(2016, 2026)))                  # widened seasons
    with pytest.raises(TypeError, match="not issued by|altered"):
        S.require_phase3(wider, comparison=comp)
    assert S.require_phase3(copy.copy(real), comparison=comp).seasons == real.seasons     # an untouched copy of a real token is still just that token


def test_a_token_from_another_process_secret_is_refused(genv, monkeypatch):
    tok = genv.auth("tune")
    monkeypatch.setattr(S, "_KEY", b"a different process")
    with pytest.raises(TypeError, match="not issued by"):
        S.require_phase3(tok)


def test_the_consumer_names_the_comparison_and_the_token_is_checked_against_it_never_against_itself(genv):
    genv.open_confirm()
    comp = genv.p3.family[0]
    tok = genv.auth("confirm", comparison=comp)
    with pytest.raises(S.Phase3ScopeError, match="issued for the comparison"):
        S.require_phase3(tok)                                                            # silence is not consent: a consumer that forgets to name it is refused
    tune = genv.auth("tune")
    with pytest.raises(S.Phase3ScopeError, match="issued for the comparison"):
        S.require_phase3(tune, comparison="total_T1_vs_best_baseline")                   # nor can a tune token be used 'for' a comparison
    assert S.require_phase3(tune) is tune
    df = _table(range(2003, 2009)).drop(columns=["origin"])
    pool = S.authorize_pool(genv.cfg, genv.p2, genv.p3, reason="unit test")
    with pytest.raises(S.Phase3ScopeError, match="issued for the comparison"):
        S.ResidualTable.build(pd.concat([df, _table(range(2016, 2017)).drop(columns=["origin"])]), pool, tok)               # build must be told the comparison too
    S.ResidualTable.build(pd.concat([df, _table(range(2016, 2017)).drop(columns=["origin"])]), pool, tok, comparison=comp)
    with pytest.raises(S.Phase3ScopeError, match="issued for the comparison"):
        market.load_market(genv.cfg, tok)


def test_a_validation_token_must_be_used_for_one_of_its_candidates(genv):
    genv.register(["a:1", "b:2"])
    comp = genv.p3.family[0]
    tok = genv.auth("validation", comparison=comp, candidates=(("a", "1"),))
    assert S.require_phase3(tok, comparison=comp, candidate="a:1") is tok
    with pytest.raises(S.Phase3ScopeError, match="candidates"):
        S.require_phase3(tok, comparison=comp, candidate="b:2")
    with pytest.raises(S.Phase3ScopeError, match="candidates"):
        S.require_phase3(tok, comparison=comp)
    tune = genv.auth("tune")
    with pytest.raises(S.Phase3ScopeError, match="only on the validation window"):
        S.require_phase3(tune, candidate="a:1")


def test_a_throwaway_root_with_its_own_git_repository_is_not_the_projects_record(tmp_path):
    other = Env(tmp_path, git=True)                                                      # no _REPO_ROOT patch: this root is not the package's repository
    other.seed_log()
    other.edit_gate("g3_cleared = false", "g3_cleared = true")
    with pytest.raises(S.Phase3ScopeError, match="package's own repository"):
        other.auth("confirm", comparison=other.p3.family[0])
    other.edit_gate("contaminated_descriptive = false", "contaminated_descriptive = true")
    with pytest.raises(S.Phase3ScopeError, match="package's own repository"):
        S.authorize_descriptive(other.cfg, other.p2, other.p3, reason="x")
    assert S.read_log(other.log_path)[-1]["window"] == "tune"                           # and the refusals left no authorisation line


def test_deleting_resetting_or_unindexing_the_log_cannot_re_open_a_used_protected_window(genv):
    genv.open_confirm()
    comp = genv.p3.family[0]
    genv.auth("confirm", comparison=comp)
    assert genv.log_path.exists()
    # (a) a use that was never committed blocks the next protected use outright
    with pytest.raises(S.Phase3ScopeError, match="uncommitted lines"):
        genv.auth("confirm", comparison=genv.p3.family[1])
    genv.commit("use of the first comparison")
    # (b) removing the log from the index and committing, then deleting the file, is refused: it was committed once
    _git(genv.root, "rm", "--cached", "-q", "experiments/phase3/window_use.jsonl")
    _git(genv.root, "commit", "-q", "-m", "untrack the log")
    genv.log_path.unlink()
    with pytest.raises(S.Phase3ScopeError, match="no longer tracked"):
        genv.auth("confirm", comparison=comp)
    with pytest.raises(S.Phase3ScopeError, match="no longer tracked"):
        genv.auth("tune")                                                                # even an unprotected window refuses once the log has left the repository


def test_a_tracked_log_that_cannot_be_read_from_head_refuses_instead_of_passing(genv):
    """The log is staged but HEAD does not hold it, so `git show HEAD:<log>` fails: the old check treated that as 'nothing to compare with' and passed."""
    genv.auth("tune")
    _git(genv.root, "add", "-f", "experiments/phase3/window_use.jsonl")                    # tracked in the index, never committed
    with pytest.raises(S.Phase3ScopeError, match="cannot be read from HEAD"):
        genv.auth("tune")


def test_an_assume_unchanged_edit_of_the_gate_file_is_still_seen(genv):
    genv.open_confirm(commit=False)                                                       # edited on disk
    _git(genv.root, "update-index", "--assume-unchanged", "config/phase3.toml")           # git status now says clean
    assert _git(genv.root, "status", "--porcelain", "--", "config/phase3.toml").strip() == ""
    with pytest.raises(S.Phase3ScopeError, match="uncommitted changes"):
        genv.auth("confirm", comparison=genv.p3.family[0])
    _git(genv.root, "update-index", "--skip-worktree", "config/phase3.toml")
    with pytest.raises(S.Phase3ScopeError, match="uncommitted changes"):
        genv.auth("confirm", comparison=genv.p3.family[0])


def test_git_environment_variables_cannot_redirect_the_checks(genv, monkeypatch, tmp_path):
    genv.open_confirm(commit=False)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    _git(elsewhere, "init", "-q")
    monkeypatch.setenv("GIT_DIR", str(elsewhere / ".git"))                                # would make `git status`, `ls-files` and `show` look at another repository
    monkeypatch.setenv("GIT_WORK_TREE", str(elsewhere))
    with pytest.raises(S.Phase3ScopeError, match="uncommitted changes"):
        genv.auth("confirm", comparison=genv.p3.family[0])


def test_a_tune_authorisation_in_a_repository_whose_log_is_committed_may_extend_it_without_a_commit(genv):
    genv.auth("tune")
    genv.commit("log")
    genv.auth("tune")                                                                     # unprotected windows do not need the commit
    genv.auth("tune")
    assert len(S.read_log(genv.log_path)) == 3 + 3


# ------------------------------------------------------------------ review rev4: rollbacks, window definitions, the live window, the engines
def test_a_rollback_to_an_older_commit_cannot_reopen_a_used_confirm_window(genv):
    """'Used once' holds for the project, not for whatever commit is checked out: a detached HEAD, a throwaway branch on an older commit and a second worktree all refuse."""
    genv.open_confirm()
    comp = genv.p3.family[0]
    before = _git(genv.root, "rev-parse", "HEAD").strip()
    genv.auth("confirm", comparison=comp)
    genv.commit("use of the first comparison")
    main = _git(genv.root, "rev-parse", "--abbrev-ref", "HEAD").strip()
    _git(genv.root, "checkout", "-q", "--detach", before)                                # before the use: the log there has no confirm line
    with pytest.raises(S.Phase3ScopeError, match="HEAD is detached"):
        genv.auth("confirm", comparison=comp)
    _git(genv.root, "checkout", "-q", "-b", "throwaway", before)                         # a named branch on the older commit: another branch records a longer history
    with pytest.raises(S.Phase3ScopeError, match="not a prefix of this one"):
        genv.auth("confirm", comparison=comp)
    _git(genv.root, "checkout", "-q", main)
    with pytest.raises(S.Phase3ScopeError, match="once per declared comparison"):        # and the real branch still refuses a second use, as before
        genv.auth("confirm", comparison=comp)
    genv.auth("confirm", comparison=genv.p3.family[1])                                   # while the normal path (a named branch that extends every ref) still works


def test_a_remote_tracking_branch_that_records_a_longer_log_blocks_a_protected_window(genv):
    genv.open_confirm()
    comp = genv.p3.family[0]
    genv.auth("confirm", comparison=comp)
    genv.commit("use")
    ahead = _git(genv.root, "rev-parse", "HEAD").strip()
    _git(genv.root, "reset", "-q", "--hard", "HEAD~1")                                   # this checkout forgot the use; the remote still remembers it
    _git(genv.root, "update-ref", "refs/remotes/origin/main", ahead)
    with pytest.raises(S.Phase3ScopeError, match="not a prefix of this one"):
        genv.auth("confirm", comparison=comp)


def test_a_modified_phase2_configuration_cannot_relabel_a_window(genv):
    """The window definitions live in config/phase2.toml: a caller-supplied copy that calls 2016-2021 'tune' mints nothing."""
    import copy
    forged = copy.deepcopy(genv.p2)
    forged.raw["windows"]["tune"] = [2016, 2021]
    for call in (lambda: S.authorize(genv.cfg, forged, genv.p3, "tune", reason="x"), lambda: S.authorize_pool(genv.cfg, forged, genv.p3, reason="x"),
                 lambda: S.authorize_descriptive(genv.cfg, forged, genv.p3, reason="x")):
        with pytest.raises(S.Phase3ScopeError, match="differs from config/phase2.toml on disk"):
            call()
    assert S.read_log(genv.log_path) == []


def test_the_window_definitions_must_be_committed_before_a_protected_window_is_opened(genv):
    genv.open_confirm()
    path = genv.root / "config" / "phase2.toml"
    path.write_text(path.read_text() + "\n# an uncommitted edit\n")
    with pytest.raises(S.Phase3ScopeError, match="config/phase2.toml has uncommitted changes"):
        genv.auth("confirm", comparison=genv.p3.family[0])
    genv.commit("window definitions")
    genv.auth("confirm", comparison=genv.p3.family[0])


def test_the_live_window_is_not_scored_through_this_authoriser(genv):
    with pytest.raises(S.Phase3ScopeError, match="live seasons are never scored"):
        genv.auth("live")
    with pytest.raises(TypeError):
        genv.auth("live", live_through=2026)                                             # the parameter that used to mint it is gone
    assert S.read_log(genv.log_path) == []


def test_the_seal_is_rechecked_at_every_read_so_the_scoring_engines_refuse_an_altered_token(env):
    """`walk_forward` and `walk_forward_regression` accept any ScoredSeasons carrying the Phase 0 token and then read `.seasons`; a Phase 3 token altered after it was
    issued must fail there too, not only in `require_phase3`."""
    import copy
    import dataclasses

    from nflpred.evaluation.regression import walk_forward_regression
    from nflpred.evaluation.walkforward import walk_forward
    from nflpred.models import game_model as G
    tok = env.auth("tune")
    assert tok.seasons == tuple(range(2009, 2016)) and tok.window == "tune"                 # an untouched token reads normally
    df = pd.DataFrame({c: np.ones(6) for c in list(G.B0_FEATURES) + ["margin", "home_win", "tie"]}).assign(season=[2008, 2008, 2009, 2009, 2010, 2010])
    widened = dataclasses.replace(tok, seasons=(2016, 2017))
    renamed = copy.copy(tok)
    object.__setattr__(renamed, "window", "confirm")
    for bad in (widened, renamed):
        with pytest.raises(TypeError, match="altered"):
            bad.seasons
        with pytest.raises(TypeError, match="altered"):
            walk_forward_regression(df, G.b0().regression(), bad)
        with pytest.raises(TypeError, match="altered"):
            walk_forward(df, G.b0().classifier(), bad)
        with pytest.raises(TypeError):
            S.require_phase3(bad, windows=("tune",))
