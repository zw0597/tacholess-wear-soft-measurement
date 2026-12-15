import numpy as np, sys, json
from sklearn.cross_decomposition import PLSRegression
from sklearn.isotonic import IsotonicRegression
C = ['c1', 'c4', 'c6']; D = {c: np.load(f'{c}_feat.npz') for c in C}
Wf = {c: np.sort(D[c]['wear'], 1) for c in C}
y = lambda c: D[c]['wear'].mean(1); rm = lambda p, t: float(np.sqrt(((p - t) ** 2).mean()))
def ciso(p): return np.array([IsotonicRegression().fit(np.arange(i + 1), p[:i + 1]).predict([i])[0] for i in range(len(p))])
def energy(c):
    st = D[c]['stat'].astype('f8'); L = D[c]['length'] / 5e4; return st[:, 14:20] ** 2 * L[:, None]
def base(c, view, R, scale, cum):
    a = np.c_[D[c][view].astype('f8'), D[c]['stat'].astype('f8')]
    b = a - a[:R].mean(0)
    if scale: b = b / (a[:max(R, 20)].std(0) + 1e-6 * np.abs(a).mean(0) + 1e-9)
    if cum: E = np.cumsum(energy(c), 0); b = np.c_[b, np.log(E), np.sqrt(E)]
    return b
def run(view, R, scale, cum, h, align, flute):
    out = []
    for te in C:
        tr = [c for c in C if c != te]
        Xs = [base(c, view, R, scale, cum) for c in tr]; Xt = np.concatenate(Xs)
        Ys = [Wf[c] if flute else y(c)[:, None] for c in tr]; Yt = np.concatenate(Ys)
        mu, sd = Xt.mean(0), Xt.std(0) + 1e-9; ym = Yt.mean(0)
        m = PLSRegression(n_components=h, scale=False).fit((Xt - mu) / sd, Yt - ym)
        Xe = base(te, view, R, scale, cum)
        if align:                                          # stage-matched online mean alignment over cuts 1..k
            Ms = np.mean([np.cumsum(x, 0) / np.arange(1, 316)[:, None] for x in Xs], 0)
            Me = np.cumsum(Xe, 0) / np.arange(1, 316)[:, None]
            Xe = Xe - align * (Me - Ms)
        p = m.predict((Xe - mu) / sd) + ym; p = p.mean(1) if p.ndim > 1 else p
        out.append(rm(ciso(np.ravel(p)), y(te)))
    return out
res = []
for view in ['rs', 'ts']:
    for R in [5, 10, 20]:
        for scale in [0, 1]:
            for cum in [0, 1]:
                for align in [0, 0.5, 1.0]:
                    for flute in [0, 1]:
                        for h in [3, 4, 6, 8]:
                            r = run(view, R, scale, cum, h, align, flute); res.append((np.mean(r), r, view, R, scale, cum, align, flute, h))
res.sort(key=lambda z: z[0])
for z in res[:15]: print('%.2f' % z[0], np.round(z[1], 2), z[2:])
# marginal effect of each factor (mean over all configs of the best-h)
import itertools
for name, i in [('scale', 4), ('cum', 5), ('align', 6), ('flute', 7), ('view', 2)]:
    vals = sorted(set(z[i] for z in res)); print(name, {v: round(float(np.mean([z[0] for z in res if z[i] == v])), 2) for v in vals}, ' best:', {v: round(min(z[0] for z in res if z[i] == v), 2) for v in vals})
json.dump([(float(z[0]), z[1], z[2:]) for z in res], open('../results/explore2.json', 'w'))
