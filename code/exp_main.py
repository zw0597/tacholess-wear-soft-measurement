"""All methods under one strict leave-one-tool-out protocol with nested (inner cross-tool) selection."""
import numpy as np, itertools, json, glob, os, sys
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from sklearn.neural_network import MLPRegressor
from sklearn.isotonic import IsotonicRegression
C = ['c1', 'c4', 'c6']; D = {c: np.load(f'{c}_feat.npz') for c in C}; E = {c: np.load(f'{c}_feat2.npz') for c in C}
y = lambda c: D[c]['wear'].mean(1)
rm = lambda p, t: float(np.sqrt(((p - t) ** 2).mean()))
def ciso(p): return np.array([IsotonicRegression().fit(np.arange(i + 1), p[:i + 1]).predict([i])[0] for i in range(len(p))])
def raw(c, fs):
    P = {'rs': D[c]['rs'], 'ts': D[c]['ts'], 'stat': D[c]['stat'], 'p34': E[c]['p34']}
    a = np.concatenate([P[f].astype('f8') for f in fs], 1)
    return np.where(np.abs(a) > 1e3, np.sign(a) * np.log1p(np.abs(a)), a) if 'p34' in fs else a
def feats(c, fs, refs): a = raw(c, fs); return a if not refs else np.concatenate([a - a[:r].mean(0) for r in refs], 1)
TF = {'id': (lambda v: v, lambda v: v), 'sqrt': (np.sqrt, np.square)}
def make(m, h):
    if m == 'pls': return PLSRegression(n_components=h, scale=False)
    if m == 'ridge': return Ridge(alpha=h)
    if m == 'gbdt': return HGB(max_iter=h, learning_rate=0.05, random_state=0)
    if m == 'mlp': return MLPRegressor(hidden_layer_sizes=(64, 32), alpha=h, max_iter=2000, early_stopping=True, random_state=0)
def predict(tr, te, cfg):
    fs, refs, tf, m, h, iso = cfg
    Xt = np.concatenate([feats(c, fs, refs) for c in tr]); yt = np.concatenate([y(c) for c in tr]); mu, sd = Xt.mean(0), Xt.std(0) + 1e-9
    g, gi = TF[tf]; z = g(yt); zm = z.mean()
    p = gi(np.ravel(make(m, h).fit((Xt - mu) / sd, z - zm).predict((feats(te, fs, refs) - mu) / sd)) + zm)
    return ciso(p) if iso else p
HS = {'pls': [2, 3, 4, 6, 8, 12], 'ridge': list(np.logspace(0, 4, 9)), 'gbdt': [100, 300], 'mlp': [1e-3, 1e-1, 10.0]}
def grid(fsets, refsets, tfs, models, isos):
    return [(fs, r, tf, m, h, i) for fs in fsets for r in refsets for tf in tfs for m in models for h in HS[m] for i in isos]
METHODS = {
    'Ridge-stat': grid([('stat',)], [()], ['id'], ['ridge'], [False]),
    'PLS-stat': grid([('stat',)], [()], ['id'], ['pls'], [False]),
    'GBDT-p34': grid([('p34',)], [()], ['id'], ['gbdt'], [False]),
    'MLP-p34': grid([('p34',)], [()], ['id'], ['mlp'], [False]),
    'Ours-TS': grid([('ts', 'stat')], [(5,), (10,), (20,), (5, 20)], ['id', 'sqrt'], ['pls'], [True]),
    'Ours-RS': grid([('rs', 'stat')], [(5,), (10,), (20,), (5, 20)], ['id', 'sqrt'], ['pls'], [True]),
    'abl-noRef': grid([('rs', 'stat')], [()], ['id', 'sqrt'], ['pls'], [True]),
    'abl-noIso': grid([('rs', 'stat')], [(5,), (10,), (20,), (5, 20)], ['id', 'sqrt'], ['pls'], [False]),
    'abl-ridge': grid([('rs', 'stat')], [(5,), (10,), (20,), (5, 20)], ['id', 'sqrt'], ['ridge'], [True]),
    'abl-RSonly': grid([('rs',)], [(5,), (10,), (20,), (5, 20)], ['id', 'sqrt'], ['pls'], [True]),
    'abl-statonly': grid([('stat',)], [(5,), (10,), (20,), (5, 20)], ['id', 'sqrt'], ['pls'], [True]),
}
def run(name):
    out = []
    for te in C:
        tr = [c for c in C if c != te]; best = None
        for cfg in METHODS[name]:
            inner = [(a, b, predict([a], b, cfg)) for a, b in [(tr[0], tr[1]), (tr[1], tr[0])]]
            s = np.mean([rm(p, y(b)) for a, b, p in inner])
            if best is None or s < best[0]: best = (s, cfg, inner)
        s, cfg, inner = best; p = predict(tr, te, cfg); t = y(te)
        res = np.concatenate([np.abs(pp - y(b)) for a, b, pp in inner])          # cross-tool calibration residuals
        n = len(res); q = np.sort(res)[min(int(np.ceil((n + 1) * 0.9)), n) - 1]
        out.append(dict(te=te, rmse=rm(p, t), mae=float(np.abs(p - t).mean()), r2=float(1 - ((p - t) ** 2).sum() / ((t - t.mean()) ** 2).sum()),
                        inner=s, cfg=str(cfg), q90=float(q), cov90=float((np.abs(p - t) <= q).mean()), pred=p.tolist()))
    return out
if __name__ == '__main__':
    R = {}
    for name in sys.argv[1:] or METHODS:
        R[name] = run(name)
        print(name, [round(o['rmse'], 2) for o in R[name]], 'mean %.2f' % np.mean([o['rmse'] for o in R[name]]),
              'MAE %.2f' % np.mean([o['mae'] for o in R[name]]), 'cov', [round(o['cov90'], 2) for o in R[name]], flush=True)
        json.dump(R[name], open(f'../results/m_{name}.json', 'w'))
