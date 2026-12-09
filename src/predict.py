"""Train on all completed games and predict the scheduled (upcoming) ones.

Primary model: logistic regression on Elo + QB rating + betting spread.
Fallback (no spread posted yet): same without the spread.
Writes data/processed/predictions.csv
"""
import warnings
from pathlib import Path
import pandas as pd
from backtest import BASE, QB, MARKET, lr

warnings.filterwarnings("ignore")
P = Path(__file__).resolve().parent.parent / "data" / "processed"


def main():
    d = pd.read_csv(P / "features.csv")
    u = pd.read_csv(P / "features_upcoming.csv")
    d = d[d.tie == 0]
    full, nomkt = BASE + QB + MARKET + ["neutral_site"], BASE + QB
    full = list(dict.fromkeys(full))
    m_full = lr().fit(d[full], d.home_win)
    m_nomkt = lr().fit(d[nomkt], d.home_win)
    has = u.spread_line.notna()
    u["home_win_prob"] = m_nomkt.predict_proba(u[nomkt])[:, 1]
    if has.any():
        u.loc[has, "home_win_prob"] = m_full.predict_proba(u.loc[has, full])[:, 1]
    u["model"] = has.map({True: "elo+qb+spread", False: "elo+qb"})
    u["pick"] = u.apply(lambda r: r.home_team if r.home_win_prob > 0.5 else r.away_team, axis=1)
    u["confidence"] = (u.home_win_prob - 0.5).abs() * 2
    out = u[["game_id", "gameday", "away_team", "home_team", "pick", "home_win_prob", "confidence", "model"]]
    out.round(3).to_csv(P / "predictions.csv", index=False)
    print(out.head(16).round(3).to_string(index=False))
    print(f"\n{len(out)} games written ({has.sum()} with spread)")


if __name__ == "__main__":
    main()
