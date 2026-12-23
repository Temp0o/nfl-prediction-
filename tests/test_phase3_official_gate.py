"""Gate tests for official issuance (G2b), on synthetic data: every official condition has a negative control that blocks it, records without a defensible
availability time cannot enter an official prediction (through the engine, the ledger and the audit), the refresh -> snapshot -> issue timeline is exactly
the ordered one the plan requires, and a missed window stays missing. Nothing here enables official issuance anywhere real."""
import dataclasses
import itertools
import json

import pandas as pd
import pytest

from nflpred.data.asof import LeakageError
from nflpred.features import provenance as prov
from nflpred.predictions import engine as E
from nflpred.predictions import status as S
from nflpred.serving import audit as au
from nflpred.serving import horizon as H
from nflpred.serving import ledger as lg
from nflpred.serving import rules
from test_phase3_artifact import fit, synth
from test_phase3_engine import CUT, FEATS, K, MIN, availability, issue
from test_phase3_ledger import VERIFIED, extract, make, policy, pred_for


@pytest.fixture(scope="module")
def art():
    return fit(synth(), target=2026)                          # serves the season of the games in these tests


def _late_artifact(art):
    late = dataclasses.replace(art, created_at=(CUT + 30 * MIN).to_pydatetime())
    return dataclasses.replace(late, model_id=late.expected_id())


def _trained_too_late(art):
    bad = dataclasses.replace(art, train=dict(art.train, max_known_at=E.iso(CUT.to_pydatetime())))
    return dataclasses.replace(bad, model_id=bad.expected_id())


_LATE_K = K + 510 * MIN                   # 02:30 UTC = 21:30 US Eastern on the same Sunday
_LATE_CUT = _LATE_K - 90 * MIN


def _london(ex):
    ex["schedule"] = {**ex["schedule"], "stadium_id": "LON00"}
    return ex

# One violation per rule, each built from the all-satisfied baseline (`extract()` / `issue()`) by changing exactly what that rule is about.
# `run` returns an Outcome, or raises LeakageError for an impossible combination.
CONTROLS = {
    "O1": lambda a: E.build_prediction(a, extract(CUT - 30 * MIN), issue(horizon=CUT + MIN)),
    "O2": lambda a: E.build_prediction(a, extract(CUT - 10 * MIN), issue(issued=CUT - 5 * MIN, created=CUT - 6 * MIN, horizon=CUT - 10 * MIN)),
    "O3": lambda a: E.build_prediction(a, extract(), issue(issued=K)),
    "O4": lambda a: E.build_prediction(a, extract(CUT - MIN), issue(issued=CUT + 5 * MIN, created=CUT + 2 * MIN, horizon=CUT - MIN)),
    "O5": lambda a: E.build_prediction(a, extract(), dataclasses.replace(issue(), horizon_verified=False)),
    "O6": lambda a: E.build_prediction(a, extract(), issue(issued=CUT + 5 * MIN, created=CUT + 6 * MIN)),
    "O7": lambda a: E.build_prediction(a, extract(allowed=False), issue()),
    "O8": lambda a: E.build_prediction(a, extract(witnessed=False), issue()),
    "O9": lambda a: E.build_prediction(a, extract(ahead=(0, 2)), issue()),
    "O10": lambda a: E.build_prediction(a, extract(features={**FEATS, "elo_diff": None}), issue()),
    "O11": lambda a: E.build_prediction(_late_artifact(a), extract(), issue(issued=CUT + 5 * MIN)),
    "O12": lambda a: E.build_prediction(_trained_too_late(a), extract(), issue()),
    "O13": lambda a: E.build_prediction(a, extract(n_est=2, avail=availability(2, max_ub=E.iso((CUT + MIN).to_pydatetime()))), issue()),
    "O14": lambda a: E.build_prediction(a, _london(extract(_LATE_CUT, kickoff=_LATE_K)),                                 # 21:30 ET in London
                                        issue(issued=_LATE_CUT + 5 * MIN, created=_LATE_CUT + 2 * MIN, horizon=_LATE_CUT + MIN)),
    "O15": lambda a: E.build_prediction(fit(synth(), target=2025), extract(), issue()),
}
STATUS_RULES = [r for r in rules.RULES if r.kind == "status"]


def test_every_status_rule_has_a_negative_control_that_blocks_official(art):
    assert E.build_prediction(art, extract(), issue()).status == "official"                       # the baseline satisfies every rule
    assert set(CONTROLS) == {r.id for r in STATUS_RULES}, "every status rule in the table needs a negative control, and vice versa"
    for r in STATUS_RULES:
        if r.unmet == rules.IMPOSSIBLE:
            with pytest.raises(LeakageError):
                CONTROLS[r.id](art)
            continue
        o = CONTROLS[r.id](art)
        assert o.status != "official" and o.prediction is None if r.unmet == rules.WITHHELD else o.status == "provisional", r.id
        if r.reason and r.unmet == rules.PROVISIONAL:
            assert r.reason in o.reasons, (r.id, o.reasons)
            assert o.prediction.prediction_id.startswith("prv-") and not o.prediction.is_official


# ------------------------------------------------------------------ item 3: records without a defensible availability time
def _with_basis(basis, side="home"):
    ex = extract()
    ex["elo"][side]["basis"] = basis
    return ex


@pytest.mark.parametrize("basis", ["initial_load_backfill", "none", "weird_basis", "", None])
@pytest.mark.parametrize("side", ["home", "away"])
def test_records_without_a_defensible_availability_basis_cannot_be_official(art, basis, side):
    """The summary flag still says `bases_allowed`; the engine re-checks the record itself, so a stale or forged flag cannot make it official."""
    assert S.OFFICIAL_BASES == prov.ALLOWED_OFFICIAL and not ({"initial_load_backfill", "none"} & S.OFFICIAL_BASES)
    ex = _with_basis(basis, side)
    assert ex["bases_allowed"] is True
    o = E.build_prediction(art, ex, issue())
    assert o.status == "provisional" and "provenance_not_established" in o.reasons
    flagged = extract(allowed=False)
    flagged["elo"][side]["basis"] = basis
    assert E.build_prediction(art, flagged, issue()).status == "provisional"                    # and the honest flag agrees
    for ok in sorted(prov.ALLOWED_OFFICIAL - {"schedule_witnessed"}):                           # negative control: every allowed Elo basis stays official
        assert E.build_prediction(art, _with_basis(ok, side), issue()).status == "official", ok


def test_a_record_without_a_known_at_cannot_reach_a_prediction(art):
    ex = extract()
    ex["elo"]["home"]["known_at"] = None                                                         # an Elo source whose availability time is missing
    assert E.build_prediction(art, ex, issue()).status == "provisional"
    none_at_all = extract()
    none_at_all["max_input_known_at"] = None                                                     # no record with a known time reached the model
    o = E.build_prediction(art, none_at_all, issue())
    assert o.status == "withheld" and o.prediction is None
    late = extract(known=CUT)                                                                    # a record known AT as_of (not strictly before): impossible
    with pytest.raises(LeakageError):
        E.build_prediction(art, late, issue())
    at = extract()
    at["elo"]["away"]["known_at"] = E.iso(CUT.to_pydatetime())                                  # the same, recorded on a source record
    assert E.build_prediction(art, at, issue()).status == "provisional"


def test_an_indoor_history_or_rating_record_with_a_disallowed_basis_cannot_be_official(art):
    roof = extract()
    roof["indoor"]["n_disallowed_basis"] = 1
    assert E.build_prediction(art, roof, issue()).status == "provisional"
    rated = extract()
    rated["ratings"] = {"provenance": {"bases_allowed": False}}
    assert E.build_prediction(art, rated, issue()).status == "provisional"
    fine = extract()
    fine["ratings"] = {"provenance": {"bases_allowed": True}}
    assert E.build_prediction(art, fine, issue()).status == "official"                           # negative control


def test_the_ledger_refuses_an_official_entry_built_on_an_indefensible_input(tmp_path, art):
    """The prediction claims official status, but the extract it is written with has an Elo record with a backfill basis (and the flag left True): the ledger
    rebuilds the prediction from that extract, gets a provisional one and refuses."""
    led, clock = make(tmp_path, art)
    ok_extract = extract()
    official = pred_for(art, ok_extract, clock.now())
    assert official.status == "official"
    for basis in ("initial_load_backfill", "none"):
        forged = _with_basis(basis)
        with pytest.raises(lg.LedgerError, match="does not follow"):
            led.append_prediction(official, forged, art, horizon_basis=VERIFIED)
    assert led.predictions() == []
    led.append_prediction(official, ok_extract, art, horizon_basis=VERIFIED)                     # negative control: the honest extract is written
    assert [e["prediction"]["status"] for e in led.predictions()] == ["official"]


def _rechain(path, edit, role="primary"):
    entries = [json.loads(x) for x in path.read_text().split("\n")[:-1]]
    prev, out = lg.genesis_hash(role), []
    for i, e in enumerate(entries):
        edit(i, e)
        e["prev_hash"] = prev
        e["entry_hash"] = lg.entry_hash(e)
        prev = e["entry_hash"]
        out.append(e)
    path.write_text("".join(lg.canonical_json(e) + "\n" for e in out))


def _audit(path, art, tmp_path, enabled=True):
    from nflpred.data.snapshot import SnapshotStore
    from nflpred.serving import registry
    models = tmp_path / "models"
    models.mkdir(exist_ok=True)
    (models / f"{art.model_id}.json").write_text(art.to_json() if hasattr(art, "to_json") else json.dumps(art.to_dict()))
    store = SnapshotStore(tmp_path / "store", tmp_path / "manifests")
    findings, _ = au.audit_role(policy("primary", enabled), path, models, tmp_path / "horizons", store, tmp_path)
    return [f.message for f in findings if f.level == "error"]


def test_the_audit_flags_an_official_entry_built_on_an_indefensible_input(tmp_path, art):
    """An official entry whose stored extract has a record with a backfill basis is an audit error even when the hash chain was repaired after the edit."""
    led, clock = make(tmp_path, art)
    led.append_prediction(pred_for(art, extract(), clock.now()), extract(), art, horizon_basis=VERIFIED)

    def forge(i, e):
        if e["kind"] == "prediction":
            e["input_extract"]["elo"]["home"]["basis"] = "initial_load_backfill"
    _rechain(led.path, forge)
    msgs = _audit(led.path, art, tmp_path)
    assert any("do not meet the official rule" in m for m in msgs), msgs


# ------------------------------------------------------------------ item 5: the timeline is exactly the ordered one
OFFS = (-40, -10, -1, 0, 1, 5, 20, 80, 89, 90, 100)               # minutes relative to the final cutoff
GRID = [(s, c, i) for s, c, i in itertools.product(OFFS, OFFS, OFFS)]


def _timeline(art, s, c, i, verified=True):
    """sweep verified at CUT+s, snapshot created at CUT+c, issued at CUT+i. as_of is chosen as the real code would choose it."""
    sweep, created, issued = CUT + s * MIN, CUT + c * MIN, CUT + i * MIN
    as_of = S.choose_as_of(issued.to_pydatetime(), sweep.to_pydatetime(), K.to_pydatetime(), 90)
    ex = extract(pd.Timestamp(as_of))
    return E.build_prediction(art, ex, dataclasses.replace(issue(issued=issued, created=created, horizon=sweep), horizon_verified=verified))


def test_official_status_is_exactly_the_ordered_timeline(art):
    """Over every ordering of (sweep verified, snapshot created, issued) around the final cutoff and kickoff: an entry is official if and only if
    cutoff <= sweep <= snapshot <= issue < kickoff; the physically impossible orders raise; everything else is provisional."""
    n_off = n_raise = 0
    for s, c, i in GRID:
        impossible = s > c or c > i or i >= 90
        if impossible:
            with pytest.raises(LeakageError):
                _timeline(art, s, c, i)
            n_raise += 1
            continue
        o = _timeline(art, s, c, i)
        want = 0 <= s <= c <= i < 90
        assert (o.status == "official") == want, (s, c, i, o.status, o.reasons)
        n_off += want
    assert n_off > 0 and n_raise > 0
    assert _timeline(art, 1, 3, 5).status == "official" and _timeline(art, 1, 3, 5, verified=False).status == "provisional"


def test_a_snapshot_completed_before_the_final_cutoff_is_never_official(art):
    """Its data horizon cannot exceed its creation time, so it cannot reach the cutoff, however late the entry is issued."""
    for issued in (5, 30, 89):
        o = _timeline(art, -2, -1, issued)
        assert o.status == "provisional" and "data_horizon_before_final_cutoff" in o.reasons and "as_of_is_not_the_final_cutoff" in o.reasons
    with pytest.raises(LeakageError, match="after its own creation"):
        _timeline(art, 3, 2, 5)                                                                  # a snapshot claiming data fetched after it was built


def test_issuing_before_the_snapshot_exists_is_impossible(art):
    with pytest.raises(LeakageError, match="after the prediction was issued"):
        _timeline(art, 1, 6, 5)
    p = E.build_prediction(art, extract(), issue()).prediction
    with pytest.raises(LeakageError):                                                            # and a record cannot even be constructed that says so
        dataclasses.replace(p, snapshot_created_at=p.issued_at + MIN.to_pytimedelta())


# ------------------------------------------------------------------ item 6: a missed window stays missing
def test_a_missed_window_stays_missing(tmp_path, art):
    """The game kicks off with no official entry. Nothing can be written for it afterwards, whatever the timestamps claim, and a late official is impossible
    to build. A provisional entry is not a substitute: it stays provisional."""
    led, clock = make(tmp_path, art, now=CUT - 30 * MIN)                                          # an earlier, provisional pass is recorded
    prov_ex = extract(CUT - 35 * MIN)
    early = pred_for(art, prov_ex, CUT - 30 * MIN, created=CUT - 32 * MIN, horizon=CUT - 34 * MIN)
    assert early.status == "provisional"
    led.append_prediction(early, prov_ex, art, horizon_basis=VERIFIED)
    for t in (K, K + MIN, K + 3 * 60 * MIN):                                                       # the window closed at kickoff; the run is late
        clock.t = t
        ex = extract()
        late_claims = [pred_for(art, ex, CUT + 5 * MIN, created=CUT + 4 * MIN, horizon=CUT + 3 * MIN),      # claims a time inside the window
                       pred_for(art, ex, K - MIN, created=K - 2 * MIN, horizon=K - 3 * MIN)]                 # claims the last minute before kickoff
        for p in late_claims:
            with pytest.raises(lg.LedgerError):
                led.append_prediction(p, ex, art, horizon_basis=VERIFIED)
        with pytest.raises(LeakageError):
            pred_for(art, ex, t, created=t - MIN, horizon=t - 2 * MIN)                              # an honest late run cannot even build a prediction
    assert [e["prediction"]["status"] for e in led.predictions()] == ["provisional"]               # the missed game has no official entry, ever
    # the audit also catches a hand-edited late entry (chain repaired): written at or after kickoff
    led2, clock2 = make(tmp_path, art, name="late.jsonl")
    led2.append_prediction(pred_for(art, extract(), clock2.now()), extract(), art, horizon_basis=VERIFIED)

    def late(i, e):
        if e["kind"] == "prediction":
            e["written_at"] = E.iso((K + MIN).to_pydatetime())
    _rechain(led2.path, late)
    assert any("at or after kickoff" in m for m in _audit(led2.path, art, tmp_path)), "an entry written at or after kickoff is an audit error"


def test_the_table_lists_every_rule_the_gate_tests_exercise():
    assert {"O1", "O2", "O3", "O4", "O5", "O6", "O7", "O8", "O9", "O10", "O11", "O12"} <= set(rules.BY_ID)
    assert {"W1", "W2", "W3", "W4", "W5", "W6"} <= set(rules.BY_ID)
