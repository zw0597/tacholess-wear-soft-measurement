"""Archard-type cumulative-work features + multi-view ensemble; report inner-CV score and test score."""
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__))
import numpy as np, itertools, json
exec(open(_os.path.join(_HERE, 'exp_main.py')).read().split("HS = {")[0])
P = {c: np.concatenate([D[c]['rs'].astype('f8'), D[c]['stat'].astype('f8')], 1) for c in C}
# stat block layout: per channel 7 ch x [mean,std,rms,max,skew,kurt,p2p,crest] then 16 bands x 7 ch
def energy(c):
    st = D[c]['stat'].astype('f8'); rms = st[:, 14:21]            # rms of 7 channels
    L = D[c]['length'].astype('f8') / 5e4                           # cut duration [s]
    return (rms[:, :6] ** 2) * L[:, None]                           # proxy of work per cut, force & vibration
def featA(c, refs, mode):
    a = P[c]; base = np.concatenate([a - a[:r].mean(0) for r in refs], 1)
    E = energy(c); cum = np.cumsum(E, 0); k = np.arange(1, len(E) + 1)[:, None]
    extra = {'none': np.zeros((len(a), 0)), 'cum': np.c_[np.log(cum), np.sqrt(cum)],
             'cumk': np.c_[np.log(cum), np.sqrt(cum), np.log(k), np.sqrt(k)]}[mode]
    return np.c_[base, extra]
def pred(tr, te, refs, mode, h, tf):
    Xt = np.concatenate([featA(c, refs, mode) for c in tr]); yt = np.concatenate([y(c) for c in tr]); mu, sd = Xt.mean(0), Xt.std(0) + 1e-9
    g, gi = TF[tf]; z = g(yt); zm = z.mean()
    return ciso(gi(np.ravel(PLSRegression(n_components=h, scale=False).fit((Xt - mu) / sd, z - zm).predict((featA(te, refs, mode) - mu) / sd)) + zm))
G = [(r, h, tf) for r in [(5,), (10,), (20,), (5, 20)] for h in [2, 3, 4, 6, 8, 12] for tf in ['id', 'sqrt']]
out = {}
for mode in ['none', 'cum', 'cumk']:
    res = []
    for te in C:
        tr = [c for c in C if c != te]
        sc = [(np.mean([rm(pred([a], b, *g[:1], mode, g[1], g[2]), y(b)) for a, b in [(tr[0], tr[1]), (tr[1], tr[0])]]), g) for g in G]
        s, g = min(sc, key=lambda z: z[0]); p = pred(tr, te, g[0], mode, g[1], g[2]); res.append((s, rm(p, y(te)), float(np.abs(p - y(te)).mean()), str(g)))
        out[f'{mode}|{te}'] = dict(inner=s, rmse=res[-1][1], mae=res[-1][2], cfg=str(g), pred=p.tolist())
    r = np.array([x[:3] for x in res]); print(mode, 'inner %.2f' % r[:, 0].mean(), 'test', r[:, 1].round(2), 'mean %.2f' % r[:, 1].mean(), 'MAE %.2f' % r[:, 2].mean(), [x[3] for x in res], flush=True)
json.dump(out, open('../results/archard.json', 'w'))
