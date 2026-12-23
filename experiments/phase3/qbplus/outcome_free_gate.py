"""The go/no-go check the round-3 memo fixed BEFORE any code existed: how far does the depth-chart override move predictions?

No outcome of a predicted game is fitted or compared: models are fitted on seasons 1999-2025 (exactly as a live artifact is), labels are attached to
those seasons only, and on 2026 games only probabilities are compared. As in live serving, results of EARLIER 2026 games do enter a later game's
pregame features (Elo, ratings) through the availability rule. The memo's rule: if sigma(QB+ vs C1) is below about 0.02,
drop the override and keep C1 plus the home-advantage intercept.

    PYTHONPATH=. python experiments/phase3/qbplus/outcome_free_gate.py
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from nflpred.config import load_config
from nflpred.data.pregame import PregameData
from nflpred.data.settings import load_data_cfg
from nflpred.provenance import sha256_file
from nflpred.features import labels, pit
from nflpred.features.availability import PHASE1_RULE
from nflpred.features.config import load_phase2_config
from nflpred.models import game_model as G
from nflpred.models import qb_plus

TARGET = 2026
THRESHOLD = 0.02


def main() -> None:
    cfg = load_config()
    p2 = load_phase2_config()
    pg = PregameData(cfg, load_data_cfg(cfg))
    dg, tg, qg = pg.table("dim_game"), pg.table("team_game"), pg.table("qb_game")
    injuries = pg.injuries_asof("final")
    depth = pg.depth_asof("final")[1]
    played_2026 = set(dg.loc[(dg["season"] == TARGET) & dg["is_played"].fillna(False).astype(bool), "game_id"])

    def context():
        return pit.make_context(dg, "final", p2, cfg.asof, PHASE1_RULE, team_game=tg, qb_game=qg, injuries=injuries)

    c1 = qb_plus.build_frame(context(), None).df
    from nflpred.features.qb_chart import apply_override
    ctx = context()
    counts = apply_override(ctx, depth)
    plus = qb_plus.build_frame(ctx, None).df
    st = ctx.scratch["starter_state"]

    def predict(frame: pd.DataFrame, spec: G.LadderSpec, *, offset: bool) -> pd.Series:
        train = labels.attach_labels(frame[frame["season"] < TARGET], dg[dg["season"] < TARGET])
        train = train[train["margin"].notna() & (train["tie"] == 0)]
        model = spec.classifier().build().fit(train[list(spec.features)], train["home_win"])
        b = qb_plus.recency_intercept(model.decision_function(train[list(spec.features)]), train["home_win"], train["season"], TARGET) if offset else 0.0
        new = frame[frame["game_id"].isin(played_2026)]
        p = 1.0 / (1.0 + np.exp(-(model.decision_function(new[list(spec.features)]) + b)))
        return pd.Series(p, index=new["game_id"].to_numpy()).sort_index()

    p_b0 = predict(c1, G.b0(), offset=False)
    p_c1 = predict(c1, qb_plus.spec(), offset=False)
    p_c1_off = predict(c1, qb_plus.spec(), offset=True)
    p_plus = predict(plus, qb_plus.spec(), offset=True)

    gid = sorted(played_2026)
    a = c1.set_index("game_id").loc[gid, "qb_exp_value_diff"]
    b = plus.set_index("game_id").loc[gid, "qb_exp_value_diff"]
    moved = ~np.isclose(a.to_numpy(), b.to_numpy(), equal_nan=True)
    orig = context()
    from nflpred.features import qb
    base_state = qb.starter_state(orig).set_index(["game_id", "side"])["c1"]
    new_state = st.set_index(["game_id", "side"])["c1"]
    sides = [(g, s) for g in gid for s in ("home", "away")]
    n_changed_sides = int(sum(str(base_state.loc[k]) != str(new_state.loc[k]) for k in sides))

    def flips(x, y):
        return int(((x > 0.5) != (y > 0.5)).sum())

    out = {
        "season": TARGET, "games": len(gid), "target_game_outcomes_fitted_or_compared": False,
        "code_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip(),
        "data_sha256": {n: sha256_file(load_data_cfg(cfg).core_dir / f"{n}.csv.gz")
                        for n in ("dim_game", "team_game", "qb_game", "depth_chart", "injury_report", "injury_coverage")},
        "override_counts_all_seasons": counts,
        "sides_where_the_chart_names_another_quarterback": n_changed_sides, "games_whose_qb_column_moved": int(moved.sum()),
        "sigma": {"override_alone (QB+ vs C1 with the same intercept)": qb_plus.disagreement(p_c1_off, p_plus),
                  "intercept_alone (C1 with vs without)": qb_plus.disagreement(p_c1, p_c1_off),
                  "QB+ vs C1 as registered in R1": qb_plus.disagreement(p_c1, p_plus),
                  "QB+ vs B0": qb_plus.disagreement(p_b0, p_plus),
                  "C1 vs B0": qb_plus.disagreement(p_b0, p_c1)},
        "picks_that_differ": {"QB+ vs B0": flips(p_b0, p_plus), "override_alone": flips(p_c1_off, p_plus), "C1 vs B0": flips(p_b0, p_c1)},
        "threshold": THRESHOLD,
    }
    out["override_passes_gate"] = bool(out["sigma"]["override_alone (QB+ vs C1 with the same intercept)"] >= THRESHOLD)
    path = Path(__file__).with_name("outcome_free_gate.json")
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(path.read_text())


if __name__ == "__main__":
    main()
