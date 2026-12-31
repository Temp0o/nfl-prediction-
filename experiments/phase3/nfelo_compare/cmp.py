# Usage, from the project folder: python experiments/phase3/nfelo_compare/cmp.py <path to nfelo's output_data/nfelo_games.csv>
import sys
import numpy as np, pandas as pd
o = pd.read_csv('experiments/phase3/round6/round6_market_per_game.csv.gz')
n = pd.read_csv(sys.argv[1])
def canon(x):
    p = x.split('_'); t = {'STL':'LA','LAR':'LA','SD':'LAC','OAK':'LV'}; return '_'.join(p[:2] + [t.get(v, v) for v in p[2:]])
o = o.assign(game_id=o.game_id.map(canon)); n = n.assign(game_id=n.game_id.map(canon))
assert o.game_id.is_unique and n.game_id.is_unique
m = o.merge(n[['game_id','nfelo_home_probability_open','nfelo_home_probability_close']], on='game_id', how='left')
m = m[m.season <= 2021]                                                    # development seasons only
print('our games', len(o), 'matched', int(m.nfelo_home_probability_close.notna().sum()), 'seasons', m.season.min(), m.season.max())
print('unmatched examples', m[m.nfelo_home_probability_close.isna()].game_id.head(5).tolist())
m = m.dropna(subset=['nfelo_home_probability_open','nfelo_home_probability_close'])
def right(p): return np.where(m.y == .5, .5, ((m[p] > .5) == (m.y == 1)).astype(float))
def ll(p):
    q = m[p].clip(1e-6, 1-1e-6); return float(-(m.y*np.log(q) + (1-m.y)*np.log(1-q)).mean())
rng = np.random.default_rng(0); wk = (m.season*100 + m.week).to_numpy(); u, inv = np.unique(wk, return_inverse=True); cnt = np.bincount(inv)
draws = rng.integers(0, len(u), (4000, len(u)))
def ci(a, b):
    s = np.bincount(inv, weights=right(a) - right(b)); d = s[draws].sum(1) / cnt[draws].sum(1); return (round(100*(right(a)-right(b)).mean(), 2), [round(100*x, 2) for x in np.quantile(d, [.025, .975])])
for name, p in [('football (ours)','N1h'), ('betting line','market'), ('combined (ours)','blend_10'), ('nfelo, opening line','nfelo_home_probability_open'), ('nfelo, closing line','nfelo_home_probability_close')]:
    print(f'{name:22s} winners {right(p).sum():7.1f} of {len(m)}  {100*right(p).mean():.2f}%  logloss {ll(p):.4f}')
for a in ('nfelo_home_probability_open','nfelo_home_probability_close'):
    for b in ('market','blend_10','N1h'):
        print(a, 'minus', b, 'points', *ci(a, b), 'differ on', int(((m[a] > .5) != (m[b] > .5)).sum()))
