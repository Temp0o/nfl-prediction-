"""G2b item 3, on the real data: which availability basis and known_at does every input record behind the upcoming games carry, and does a record without a
defensible basis really keep a game out of the official path?

Read-only: builds extracts in memory from one snapshot, prints counts. Writes nothing. Run:  python experiments/phase3/s2/g2b_input_evidence.py <snapshot id>
"""
import collections
import dataclasses
import sys

import pandas as pd

from nflpred.config import load_config
from nflpred.data.settings import load_data_cfg
from nflpred.data.snapshot import SnapshotStore
from nflpred.features import provenance as prov
from nflpred.phase3_config import load_phase3_config
from nflpred.predictions.engine import records_defensible
from nflpred.serving import eligibility as el
from nflpred.serving import registry, runner
from nflpred.serving.extract import build_extracts
from nflpred.serving.shadow_f1 import build_f1_extracts

SNAP = sys.argv[1]
cfg, p3 = load_config(), load_phase3_config()
store = SnapshotStore(cfg.paths.store, cfg.paths.manifests)
run = runner.load_run_inputs(cfg, store, SNAP, load_data_cfg(cfg).raw_dir)
b0 = registry.load_artifact(cfg.paths.experiments / "models", "mdl-af84bea4ab0af6973ade")
f1 = registry.load_artifact(cfg.paths.experiments / "models", "mdl-69cccb3665bc07eb5327")

print(f"snapshot {SNAP}: created {run.info.created_at:%Y-%m-%dT%H:%M:%SZ}, horizon {run.info.data_horizon:%Y-%m-%dT%H:%M:%SZ} ({run.info.horizon_basis})")
dg = run.dim_game
played = dg[dg["is_played"].fillna(False).astype(bool)]
print(f"\n[1] the whole played history in the snapshot: {len(played)} games")
print("    result_available_basis:", dict(played["result_available_basis"].value_counts()))
print("    mapped to the closed registry:", dict(prov.basis_of_result(played["result_available_basis"]).value_counts()))
print("    played games with no result_available_at:", int(played["result_available_at"].isna().sum()))

# as-of the snapshot's own horizon, every game that has not kicked off
prep = runner.prepare_asof(cfg, run, store, as_of=run.info.data_horizon)
for name, builder in (("B0 (primary)", build_extracts), ("B0+F1 (shadow)", build_f1_extracts)):
    ex = builder(prep.ctx, (b0 if "F1" not in name else f1).features, prep.witness)
    n = len(ex)
    elo = collections.Counter(e["elo"][s]["basis"] for e in ex.values() for s in ("home", "away"))
    no_known = sum(e["elo"][s]["known_at"] is None for e in ex.values() for s in ("home", "away"))
    late = sum(pd.Timestamp(e["max_input_known_at"]) >= pd.Timestamp(e["as_of"]) for e in ex.values())
    roof = sum(e["indoor"]["n_avail"] for e in ex.values())
    roof_bad = sum(e["indoor"]["n_disallowed_basis"] for e in ex.values())
    est = sum(e["n_estimated_inputs"] for e in ex.values())
    defensible = sum(records_defensible(e, pd.Timestamp(e["as_of"]).to_pydatetime()) for e in ex.values())
    print(f"\n[2] {name}: {n} upcoming games built as of {prep.as_of:%Y-%m-%dT%H:%M:%SZ}")
    print(f"    Elo source records: {sum(elo.values())} by basis {dict(elo)}; without a known_at: {no_known}; games whose latest input is not strictly before as_of: {late}")
    print(f"    roof-history records feeding indoor_prior: {roof} ({roof_bad} with a disallowed basis); inputs relying on an estimated availability time: {est}")
    if "F1" in name:
        rp = next(iter(ex.values()))["ratings"]["provenance"]
        print(f"    rating inputs (results the rating was fitted on): {rp['n_games']} games, bases {rp['bases']}, all allowed: {rp['bases_allowed']}")
    print(f"    games whose every stored record passes the record-level re-check: {defensible} of {n}; bases_allowed flag true: {sum(e['bases_allowed'] for e in ex.values())}")

# negative control on the real data: taint the basis of one real Elo source record and see that exactly the games that used it fall out of official
ex0 = build_extracts(prep.ctx, b0.features, prep.witness)
sunday = el.upcoming(run, run.info.created_at, slate="sunday")
gid = sunday["game_id"].iloc[0]
src = ex0[gid]["elo"]["home"]["src_game_id"]
print(f"\n[3] negative control: taint result_available_basis of {src} (the home Elo source of {gid}) to 'initial_load_backfill' in a COPY of the table")
for label, table in (("untouched", dg), ("tainted", dg.assign(result_available_basis=dg["result_available_basis"].where(dg["game_id"] != src, "initial_load_backfill")))):
    sim_run = dataclasses.replace(run, dim_game=table)
    sc = next(s for s in el.SCENARIOS if s.name == "on_time")
    ids = list(sunday["game_id"])
    res = el.simulate(cfg, p3, sim_run, store, b0, build_extracts, role="primary", scenario=sc, game_ids=ids, commit="a" * 40)
    out = collections.Counter(c.outcome for c in res)
    hit = [c.game_id for c in res if c.outcome != el.ELIGIBLE]
    why = sorted({r for c in res for r in c.reasons})
    print(f"    {label}: outcomes {dict(out)}; not eligible: {hit}; reasons {why}")
