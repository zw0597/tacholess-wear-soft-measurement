"""Hybrid variant (tested after v1): usage prior b(t, conditions) + PLS correction from label-free sensor features.
Pre-registered rule: adopt only if the mean RMSE over the four fractions improves over v1 on BOTH data sets."""
import numpy as np, json, os
exec(open('nasa_mill.py').read().split("OUTF =")[0])
UF = lambda c: np.hstack([np.c_[DATA[c]['t'], np.sqrt(DATA[c]['t']), np.log1p(DATA[c]['t'])], DATA[c]['cond']])
def usage_fit(tr, frac):
    X, Y = xy(tr, UF, frac); mu, sd = X.mean(0), X.std(0) + 1e-9; m = Ridge(alpha=1.0).fit((X - mu) / sd, Y)
    return lambda c: m.predict((UF(c) - mu) / sd)
def hyb_fit_pred(tr, te, mode, g, frac):
    R, h = g; b = usage_fit(tr, frac); fn = lambda c: feat(c, mode, R)
    X, Y = [], []
    for c in tr:
        k = ntrain(c, frac); yc = DATA[c]['vb'][:k]; m = np.isfinite(yc); X.append(fn(c)[:k][m]); Y.append((yc - b(c)[:k])[m])
    X, Y = np.vstack(X), np.concatenate(Y); mu, sd = X.mean(0), X.std(0) + 1e-9; tm = Y.mean()
    mdl = PLSRegression(n_components=min(h, X.shape[1], len(Y) - 1), scale=False).fit((X - mu) / sd, Y - tm)
    return b(te) + mdl.predict((fn(te) - mu) / sd).ravel() + tm
GH = [(R, h) for R in (1, 2, 3) for h in (1, 2, 3, 4, 6)]
OUT = json.load(open('res_nasa_hybrid.json')) if os.path.exists('res_nasa_hybrid.json') else {}
for frac in (0.4, 0.6, 0.8, 1.0):
    for te in CASES:
        key = f'{te}|{frac}'
        if key in OUT: continue
        tr = [c for c in CASES if c != te]; ps = []
        for mode in ('none', 'cum'):
            sc = [(inner(tr, lambda a, b, f, g=g: hyb_fit_pred(a, b, mode, g, f), frac), g) for g in GH]
            ps.append(hyb_fit_pred(tr, te, mode, min(sc, key=lambda z: z[0])[1], frac))
        p = ciso(np.mean(ps, 0)); OUT[key] = dict(pred=p.tolist(), rmse=rm(p, DATA[te]['vb']))
        json.dump(OUT, open('res_nasa_hybrid.json', 'w')); print(key, round(OUT[key]['rmse'], 1), flush=True)
