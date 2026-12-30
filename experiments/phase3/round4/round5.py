"""Round 5 (pre-registered in docs/research/PREREG_ROUND5_2026-12-30.md before this ran). Needs the frame saved by round4.py. Tune window only.

    PYTHONPATH=. python experiments/phase3/round4/round5.py [--shuffled]     # --shuffled: dry run on permuted results, records nothing
"""
from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round4 as E  # noqa: E402

from nflpred.features import qb  # noqa: E402

HERE, G, R4, P3S, S = E.HERE, E.G, E.R4, E.P3S, E.S
N1 = E.C1 + E.ADD["qb_change"]
FAMILY = ["qb_neutral", "n1_form10", "n1_margin_head", "n1_avg_heads", "n1_experience"]


def add_columns(df: pd.DataFrame, cfg, p2) -> pd.DataFrame:
    dg, tg = E.RS.load_inputs(cfg)
    qg, inj = E.QS.load_qb_inputs(cfg)
    dg = dg[dg["season"].astype("int64") <= E.LAST]
    keep = dg["game_id"]
    st, rows = inj["final"]
    ctx = E.pit.make_context(dg, "final", p2, cfg.asof, E.PHASE1_RULE, team_game=tg[tg["game_id"].isin(keep)], qb_game=qg[qg["game_id"].isin(keep)],
                             injuries=(st[st["game_id"].isin(keep)], rows[rows["game_id"].isin(keep)]))
    f = pd.concat([R4.qb_neutral_rating(ctx), R4.qb_experience(ctx)], axis=1)
    actual = R4._past_starter_values(ctx)                                   # DIAGNOSTIC: the realised starter of the game itself
    exp = [qb._by_side(ctx, "e_value")[i] for i in (0, 1)]
    f["oracle_shift"] = (actual["home"].reindex(f.index) - exp[0]) - (actual["away"].reindex(f.index) - exp[1])
    out = df.merge(f, left_on="game_id", right_index=True, how="left", validate="1:1")
    out["oracle_value_diff"] = out["qb_exp_value_diff"] + out["oracle_shift"].fillna(0.0)
    out["oracle_change_diff"] = out["qb_change_diff"] + out["oracle_shift"].fillna(0.0)
    return out


def main(shuffled: bool) -> None:
    cfg, p2, p3 = E.load_config(), E.load_phase2_config(), E.load_phase3_config()
    df = add_columns(pd.read_pickle(E.ROOT / "data" / "v1" / "round4_frame.pkl"), cfg, p2)
    if shuffled:
        df, tok = E.P2S.permute_labels(df, 1), SimpleNamespace(seasons=list(range(2009, 2016)))
    else:
        tok = S.authorize(cfg, p2, p3, "tune", reason="Round 5 (pre-registered 2026-12-30): K = 5 fixed variants against N1 = C1 + qb_change; tune 2009-2015 only, reused window")
    qbn = tuple("qb_neutral_edge" if c == "score_margin_edge" else c for c in E.C1)
    oracle = tuple({"qb_exp_value_diff": "oracle_value_diff", "qb_change_diff": "oracle_change_diff"}.get(c, c) for c in N1)
    runs = {"B0": E.logit_model(G.B0_FEATURES), "C1_round4": E.logit_model(E.C1), "C1": E.logit_model(N1),          # summarise() compares with "C1": here N1
            "qb_neutral": E.logit_model(qbn), "n1_form10": E.logit_model(N1 + E.ADD["form10"]), "n1_margin_head": E.margin_model(N1),
            "n1_experience": E.logit_model(N1 + ("qb_experience_diff",)), "DIAG oracle_starter": E.logit_model(oracle)}
    P = E.walk(df, tok, runs).sort_values("game_id").reset_index(drop=True)
    P["n1_avg_heads"] = E._expit((E._logit(P["C1"]) + E._logit(P["n1_margin_head"])) / 2)
    names = [c for c in P.columns if c not in ("game_id", "season", "week", "y")]
    res = E.summarise(P, names)
    if shuffled:
        print("shuffled: log loss", {k: round(m["logloss"], 4) for k, m in res.items()})
        print(df.loc[df.season >= 2009, ["qb_neutral_edge", "score_margin_edge", "qb_experience_diff", "oracle_shift"]].describe().round(3).to_string())
        return
    old = pd.read_csv(HERE / "round4_per_game.csv.gz").sort_values("game_id").reset_index(drop=True)
    repro = {k: float(np.abs(old[c] - P[k]).max()) for k, c in (("C1_round4", "C1"), ("C1", "qb_change"), ("B0", "B0"))}
    if not (old["game_id"] == P["game_id"]).all() or max(repro.values()) > 1e-7:
        raise SystemExit(f"VOID: round 4 is not reproduced {repro}")
    y, groups = P["y"].to_numpy(), P["season"].astype(str) + "-" + P["week"].astype(str)
    diffs = {k: E.logloss_per_game(y, P[k]) - E.logloss_per_game(y, P["C1"]) for k in FAMILY}
    fam = E.analyze_family(diffs, groups.to_numpy(), level=0.95, n_boot=E.N_BOOT, seed=E.SEED)
    for k, u, pf in zip(fam.names, fam.ci_simultaneous[:, 1], fam.p_maxt):
        m = res[k]
        m["simultaneous_upper"], m["family_adjusted_p"] = float(u), float(pf)
        m["survivor"] = bool(m["minus_C1"]["value"] < 0 and m["seasons_better_than_C1"] >= 5 and m["one_sided_p_vs_C1"] < 0.10)
        m["demonstrated"] = bool(u < 0)
    out = {"run_id": uuid.uuid4().hex[:12], "label": "development, reused window 2009-2015", "comparator": "N1 = C1 + qb_change (stored under the key C1)", "n_games": len(P), "K": len(FAMILY),
           "reproduction_max_abs_diff": repro, "survivors": [k for k in FAMILY if res[k]["survivor"]], "demonstrated": [k for k in FAMILY if res[k]["demonstrated"]],
           "season_forward": E.season_forward(P, FAMILY + ["C1"]), "models": res}
    before = P3S.total_variants(cfg)
    P3S.log_variants(cfg, {"kind": "round5", "stage": "round5", "n_variants": len(FAMILY), "cumulative_before": before, "windows": ["tune"],
                           "note": "Round 5 pre-registered family against N1 = C1 + qb_change; 1 oracle diagnostic", "run_id": out["run_id"]})
    out["variants_cumulative_after"] = before + len(FAMILY)
    (HERE / "round5.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    P.rename(columns={"C1": "N1", "C1_round4": "C1"}).to_csv(HERE / "round5_per_game.csv.gz", index=False, float_format="%.8f")
    S.record_completed(cfg, p3, window="tune", comparison=None, run_id=out["run_id"])
    E.show(out)


if __name__ == "__main__":
    main("--shuffled" in sys.argv)
