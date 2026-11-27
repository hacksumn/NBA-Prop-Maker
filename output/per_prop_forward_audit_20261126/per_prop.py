import sys, numpy as np, pandas as pd
d = pd.read_csv(sys.argv[1])
d = d[d.production_cal.notna() & d.nv_over.notna() & d.dec_over.notna() & d.dec_under.notna()]
d = d[(d.line*2) % 2 == 1]  # half-point lines only (no pushes)
rng = np.random.default_rng(118)
def ll(p, y):
    p = np.clip(p, 1e-6, 1-1e-6); return -(y*np.log(p)+(1-y)*np.log(1-p))
def boot(df, col, n=4000):
    g = df.groupby('game_date')[col].agg(['sum','count']).values
    if len(g) < 3: return (np.nan, np.nan)
    idx = rng.integers(0, len(g), (n, len(g)))
    s = g[idx,0].sum(1); c = g[idx,1].sum(1)
    return tuple(np.percentile(s/c, [2.5, 97.5]))
print(f"offers={len(d)} dates={d.game_date.nunique()} {d.game_date.min()}..{d.game_date.max()}")
rows = []
for prop, g in list(d.groupby('prop')) + [('ALL', d)]:
    y = g.over_hit.values
    g = g.assign(dll = ll(g.production_cal.values, y) - ll(g.nv_over.values, y))
    lo, hi = boot(g, 'dll')
    r = dict(prop=prop.upper(), n=len(g), over_rate=y.mean(), dLL_vs_mkt=g.dll.mean(), dLL_lo=lo, dLL_hi=hi)
    # always-under at price
    ru = np.where(y==0, g.dec_under-1, -1.0); r['always_under_roi'] = ru.mean()
    for side in ['OVER','UNDER']:
        p = g.production_cal if side=='OVER' else 1-g.production_cal
        dec = g.dec_over if side=='OVER' else g.dec_under
        win = (y==1) if side=='OVER' else (y==0)
        mk = g.nv_over if side=='OVER' else 1-g.nv_over
        sel = (p*dec - 1 >= 0.01) & (p - mk <= 0.10)
        ret = np.where(win, dec-1, -1.0)
        s = g[sel].assign(ret=ret[sel.values])
        r[f'{side}_n'] = int(sel.sum())
        r[f'{side}_hit'] = win[sel.values].mean() if sel.any() else np.nan
        r[f'{side}_roi'] = s.ret.mean() if sel.any() else np.nan
        lo, hi = boot(s, 'ret') if sel.sum() > 20 else (np.nan, np.nan)
        r[f'{side}_lo'], r[f'{side}_hi'] = lo, hi
    rows.append(r)
pd.set_option('display.width', 250)
print(pd.DataFrame(rows).round(4).to_string(index=False))
