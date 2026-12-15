"""Hybrid variant on PHM 2010: usage prior on cut index (ridge alpha=1 on k, sqrt k, log k) + PLS correction, 4 pipelines."""
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__))
import json, numpy as np, os
exec(open(_os.path.join(_HERE, 'exp_v2.py')).read().split("if __name__")[0])
from sklearn.linear_model import Ridge
UF = (lambda k: np.c_[k, np.sqrt(k), np.log(k)])(np.arange(1, 316, dtype='f8'))
def hyb_pred(tr, te, view, mode, g, frac):
    nt = int(round(315 * frac)); refs, h = g
    Xu = np.concatenate([UF[:nt] for _ in tr]); Yu = np.concatenate([y(c)[:nt] for c in tr]); mu_u, sd_u = Xu.mean(0), Xu.std(0) + 1e-9
    um = Ridge(alpha=1.0).fit((Xu - mu_u) / sd_u, Yu); b = um.predict((UF - mu_u) / sd_u)
    Xt = np.concatenate([feat(c, view, refs, mode, CH['all'])[:nt] for c in tr]); Yt = np.concatenate([y(c)[:nt] - b[:nt] for c in tr])
    mu, sd = Xt.mean(0), Xt.std(0) + 1e-9; zm = Yt.mean()
    return b + np.ravel(PLSRegression(n_components=h, scale=False).fit((Xt - mu) / sd, Yt - zm).predict((feat(te, view, refs, mode, CH['all']) - mu) / sd)) + zm
GH = [(r, h) for r in [(5,), (10,), (20,), (5, 20)] for h in [1, 2, 3, 4, 6, 8]]
OUT = json.load(open('../results/phm_hybrid.json')) if os.path.exists('../results/phm_hybrid.json') else {}
for frac in (0.4, 0.6, 0.8, 1.0):
    for te in C:
        key = f'{frac}|{te}'
        if key in OUT: continue
        tr = [c for c in C if c != te]; ps = []
        for v in ('rs', 'ts'):
            for m in ('none', 'cum'):
                sc = [(inner_score(tr, lambda A, B, g=g: hyb_pred(A, B, v, m, g, frac), frac), g) for g in GH]
                ps.append(hyb_pred(tr, te, v, m, min(sc, key=lambda z: z[0])[1], frac))
        p = ciso(np.mean(ps, 0)); OUT[key] = dict(pred=list(map(float, p)), rmse=rm(p, y(te)))
        json.dump(OUT, open('../results/phm_hybrid.json', 'w')); print(key, round(OUT[key]['rmse'], 2), flush=True)
