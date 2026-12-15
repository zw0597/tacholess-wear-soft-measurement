"""Bearing condition across speed profiles for the compared tacholess estimators (same protocol as ott_classify.py:
leave-one-profile-out, inner leave-one-profile-out choice of C). Reads ott_cond.npz (tach, enc, time) and
ott_compare.npz (peak, mopa, bonn, time_est); writes res_ott_cond_compare.json."""
import numpy as np, json
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
D = {**dict(np.load('ott_cond.npz')), **dict(np.load('ott_compare.npz'))}
recs = sorted({k.split('|')[0] for k in D}); CL = 'HIOBC'; PR = 'ABCD'
def feats(grid, r):
    L = np.log(D[f'{r}|{grid}'] + 1e-9); return L - np.median(L, 1, keepdims=True)
def data(grid, profiles):
    X, y, g = [], [], []
    for r in recs:
        if r[2] in profiles: F = feats(grid, r); X.append(F); y += [CL.index(r[0])] * len(F); g += [r] * len(F)
    return np.vstack(X), np.array(y), np.array(g)
def fit(grid, prof, C):
    X, y, _ = data(grid, prof); return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(X, y)
out = {}
for grid in ('tach', 'enc', 'peak', 'mopa', 'bonn', 'time_est', 'time'):
    accw, accr = [], []
    for te in PR:
        tr = [p for p in PR if p != te]; Cs = 10.0 ** np.arange(-3, 2.1, 1)
        sc = [np.mean([fit(grid, [q for q in tr if q != v], C).score(*data(grid, [v])[:2]) for v in tr]) for C in Cs]
        C = Cs[int(np.argmax(sc))]; m = fit(grid, tr, C); X, y, g = data(grid, [te]); p = m.predict(X)
        accw.append((p == y).mean())
        accr.append(np.mean([(np.bincount(p[g == r], minlength=5).argmax() == CL.index(r[0])) for r in sorted(set(g))]))
    out[grid] = dict(window=float(np.mean(accw)), record=float(np.mean(accr)))
    print(f'{grid:9s} window {out[grid]["window"]*100:.1f}%  record {out[grid]["record"]*100:.1f}%', flush=True)
json.dump(out, open('res_ott_cond_compare.json', 'w'), indent=1)
# inner-race fault-line contrast at the order found on the encoder grid (as in ott_classify.py)
OB = np.arange(0.5, 12.0 + 1e-9, 0.1)
E = np.mean([D[f'{r}|enc'].mean(0) for r in recs if r[0] == 'I'], 0); k = int(np.argmax(E[OB > 1.5])) + int((OB <= 1.5).sum())
cont = {'order': float(OB[k])}
for grid in ('tach', 'enc', 'peak', 'mopa', 'bonn', 'time_est', 'time'):
    v = [D[f'{r}|{grid}'][:, k] / np.median(D[f'{r}|{grid}'], 1) for r in recs if r[0] == 'I']; cont[grid] = float(np.median(np.concatenate(v)))
out['contrast_inner'] = cont; print(cont)
json.dump(out, open('res_ott_cond_compare.json', 'w'), indent=1)
