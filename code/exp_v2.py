import os
"""v2: selection-free multi-view ensemble (rs/ts x none/cum), each pipeline tuned by inner cross-tool CV.
Scenarios: training fraction of development-tool life, and sensor subsets."""
import numpy as np, json, sys
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from sklearn.isotonic import IsotonicRegression
C = ['c1', 'c4', 'c6']; D = {c: np.load(f'{c}_feat.npz') for c in C}; E = {c: np.load(f'{c}_feat2.npz') for c in C}
y = lambda c: D[c]['wear'].mean(1); rm = lambda p, t: float(np.sqrt(((p - t) ** 2).mean()))
def ciso(p): return np.array([IsotonicRegression().fit(np.arange(i + 1), p[:i + 1]).predict([i])[0] for i in range(len(p))])
CH = {'all': [0, 1, 2, 3, 4, 5, 6], 'force': [0, 1, 2], 'vib': [3, 4, 5, 6]}
def idx_rs(chs):                         # rs layout: 40 orders x 6 ch (order-major), 6 syn, 3x6 pk, 3x6 rm, 6 resid
    c6 = [c for c in chs if c < 6]; I = [o * 6 + c for o in range(40) for c in c6]; I += [240 + c for c in c6]
    I += [246 + s * 6 + c for s in range(3) for c in c6]; I += [264 + s * 6 + c for s in range(3) for c in c6]; I += [282 + c for c in c6]; return I
def idx_stat(chs): return [b * 7 + c for b in range(24) for c in chs]
def idx_p34(chs): return [c * 34 + j for c in chs for j in range(34)]
def energy(c, chs):
    st = D[c]['stat'].astype('f8'); L = D[c]['length'] / 5e4; cc = [x for x in chs if x < 6]
    return st[:, [14 + x for x in cc]] ** 2 * L[:, None]
def feat(c, view, refs, mode, chs, n=None):
    a = np.c_[D[c][view].astype('f8')[:, idx_rs(chs)], D[c]['stat'].astype('f8')[:, idx_stat(chs)]]
    b = np.concatenate([a - a[:r].mean(0) for r in refs], 1)
    if mode == 'cum':
        cum = np.cumsum(energy(c, chs), 0); b = np.c_[b, np.log(cum), np.sqrt(cum)]
        if os.environ.get('USAGE') == '1': k = np.arange(1, len(b) + 1, dtype='f8'); b = np.c_[b, np.log(k), np.sqrt(k)]
    return b
G = [(r, h, tf) for r in [(5,), (10,), (20,), (5, 20)] for h in [2, 3, 4, 6, 8, 12] for tf in ['id', 'sqrt']]
TF = {'id': (lambda v: v, lambda v: v), 'sqrt': (np.sqrt, np.square)}
def pls_pred(tr, te, view, mode, chs, g, frac):
    nt = int(round(315 * frac))
    Xt = np.concatenate([feat(c, view, g[0], mode, chs)[:nt] for c in tr]); yt = np.concatenate([y(c)[:nt] for c in tr])
    mu, sd = Xt.mean(0), Xt.std(0) + 1e-9; f, fi = TF[g[2]]; z = f(yt); zm = z.mean()
    return fi(np.ravel(PLSRegression(n_components=g[1], scale=False).fit((Xt - mu) / sd, z - zm).predict((feat(te, view, g[0], mode, chs) - mu) / sd)) + zm)
def inner_score(tr, fn, frac):
    # inner: train on first frac of one tool, evaluate on the full other tool (same scenario as the outer test)
    return np.mean([rm(ciso(fn([a], b)), y(b)) for a, b in [(tr[0], tr[1]), (tr[1], tr[0])]])
def ours(tr, te, chs, frac, views=('rs', 'ts')):
    preds = []
    for v in views:
        for m in ['none', 'cum']:
            sc = [(inner_score(tr, lambda A, B, g=g: pls_pred(A, B, v, m, chs, g, frac), frac), g) for g in G]
            g = min(sc, key=lambda z: z[0])[1]; preds.append(pls_pred(tr, te, v, m, chs, g, frac))
    return ciso(np.mean(preds, 0))
def baseline(tr, te, chs, frac, kind):
    nt = int(round(315 * frac))
    if kind == 'gbdt': F = lambda c: np.where(np.abs(E[c]['p34'][:, idx_p34(chs)].astype('f8')) > 1e3, np.sign(E[c]['p34'][:, idx_p34(chs)]) * np.log1p(np.abs(E[c]['p34'][:, idx_p34(chs)].astype('f8'))), E[c]['p34'][:, idx_p34(chs)].astype('f8')); H = [100, 300]
    else: F = lambda c: D[c]['stat'].astype('f8')[:, idx_stat(chs)]; H = list(np.logspace(0, 4, 9))
    def fit(A, B, h):
        Xt = np.concatenate([F(c)[:nt] for c in A]); yt = np.concatenate([y(c)[:nt] for c in A]); mu, sd = Xt.mean(0), Xt.std(0) + 1e-9
        m = HGB(max_iter=h, learning_rate=0.05, random_state=0) if kind == 'gbdt' else Ridge(alpha=h)
        return m.fit((Xt - mu) / sd, yt).predict((F(B) - mu) / sd)
    sc = [(np.mean([rm(fit([a], b, h), y(b)) for a, b in [(tr[0], tr[1]), (tr[1], tr[0])]]), h) for h in H]
    return fit(tr, te, min(sc)[1])
if __name__ == '__main__':
    scen = sys.argv[1]; R = {}
    runs = [('all', f) for f in (1.0, 0.8, 0.6, 0.4)] if scen == 'frac' else [(s, 1.0) for s in ('force', 'vib')]
    for chs_name, frac in runs:
        chs = CH[chs_name]
        for meth in ['ours', 'gbdt', 'ridge']:
            r = []
            for te in C:
                tr = [c for c in C if c != te]
                if meth == 'ours': p = ours(tr, te, chs, frac, views=('rs', 'ts') if chs_name != 'vib' else ('ts',))
                else: p = baseline(tr, te, chs, frac, meth)
                r.append(dict(te=te, rmse=rm(p, y(te)), mae=float(np.abs(p - y(te)).mean()), pred=list(map(float, p))))
            key = f'{meth}|{chs_name}|{frac}'; R[key] = r
            print(key, [round(z['rmse'], 2) for z in r], 'mean %.2f MAE %.2f' % (np.mean([z['rmse'] for z in r]), np.mean([z['mae'] for z in r])), flush=True)
    json.dump(R, open(f'res/v2_{scen}.json', 'w'))
