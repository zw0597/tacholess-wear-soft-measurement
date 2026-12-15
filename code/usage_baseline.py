import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__))
import json, numpy as np
exec(open(_os.path.join(_HERE, 'exp_v2.py')).read().split("if __name__")[0])
from sklearn.linear_model import Ridge
Fk = lambda c: (lambda k: np.c_[k, np.sqrt(k), np.log(k)])(np.arange(1, 316, dtype='f8'))
def fit(A, B, a, frac):
    nt = int(round(315 * frac)); X = np.concatenate([Fk(c)[:nt] for c in A]); Y = np.concatenate([y(c)[:nt] for c in A])
    mu, sd = X.mean(0), X.std(0) + 1e-9; return Ridge(alpha=a).fit((X - mu) / sd, Y).predict((Fk(B) - mu) / sd)
out = {}
for frac in (0.4, 0.6, 0.8, 1.0):
    r = []
    for te in C:
        tr = [c for c in C if c != te]
        a = min(np.logspace(-2, 4, 13), key=lambda a: np.mean([rm(fit([p], q, a, frac), y(q)) for p, q in [(tr[0], tr[1]), (tr[1], tr[0])]]))
        p = fit(tr, te, a, frac); r.append(rm(p, y(te))); out[f'{frac}|{te}'] = dict(rmse=r[-1], pred=p.tolist())
    print(frac, np.round(r, 2), round(np.mean(r), 2))
json.dump(out, open('../results/usage_baseline.json', 'w'))
