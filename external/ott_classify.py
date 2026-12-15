"""Bearing condition across speed profiles: leave-one-profile-out, envelope order spectra on three grids."""
import numpy as np, json
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
D = np.load('ott/ott_cond.npz'); recs = sorted({k.split('|')[0] for k in D.files})
CL = 'HIOBC'; PR = 'ABCD'; OB = np.arange(0.5, 12.0 + 1e-9, 0.1)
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
for grid in ('tach', 'enc', 'time', 'nom'):
    accw, accr, per = [], [], {}
    for te in PR:
        tr = [p for p in PR if p != te]
        Cs = 10.0 ** np.arange(-3, 2.1, 1)
        sc = [np.mean([fit(grid, [q for q in tr if q != v], C).score(*data(grid, [v])[:2]) for v in tr]) for C in Cs]
        C = Cs[int(np.argmax(sc))]; m = fit(grid, tr, C); X, y, g = data(grid, [te]); p = m.predict(X)
        accw.append((p == y).mean())
        rec = [(np.bincount(p[g == r], minlength=5).argmax() == CL.index(r[0])) for r in sorted(set(g))]; accr.append(np.mean(rec))
        per[te] = dict(window=float(accw[-1]), record=float(accr[-1]), C=float(C))
    out[grid] = dict(per=per, window=float(np.mean(accw)), record=float(np.mean(accr)))
    print(grid, 'window acc %.3f record acc %.3f' % (out[grid]['window'], out[grid]['record']), {k: round(v['window'], 2) for k, v in per.items()})
# fault-order line contrast: dominant order of the mean encoder spectrum for each fault type
cont = {}
for c in 'IOB':
    E = np.mean([D[f'{r}|enc'].mean(0) for r in recs if r[0] == c], 0); k = int(np.argmax(E[OB > 1.5] if True else E)) + int((OB <= 1.5).sum())
    cont[c] = dict(order=float(OB[k]))
    for grid in ('tach', 'enc', 'time', 'nom'):
        v = [D[f'{r}|{grid}'][:, k] / np.median(D[f'{r}|{grid}'], 1) for r in recs if r[0] == c]
        cont[c][grid] = float(np.median(np.concatenate(v)))
print(cont)
out['contrast'] = cont; out['n_records'] = len(recs)
json.dump(out, open('res_ott_cond.json', 'w'), indent=1)
