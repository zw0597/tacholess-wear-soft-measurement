import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__))
import numpy as np, itertools, json
exec(open(_os.path.join(_HERE, 'archard.py')).read().split("G = [")[0])
PV = {}
for view in ['rs', 'ts']:
    for c in C: PV[(view, c)] = np.concatenate([D[c][view].astype('f8'), D[c]['stat'].astype('f8')], 1)
def featV(c, view, refs, mode):
    global P
    P = {cc: PV[(view, cc)] for cc in C}; return featA(c, refs, mode)
def predV(tr, te, view, refs, mode, h, tf):
    Xt = np.concatenate([featV(c, view, refs, mode) for c in tr]); yt = np.concatenate([y(c) for c in tr]); mu, sd = Xt.mean(0), Xt.std(0) + 1e-9
    g, gi = TF[tf]; z = g(yt); zm = z.mean(); Xe = featV(te, view, refs, mode)
    return gi(np.ravel(PLSRegression(n_components=h, scale=False).fit((Xt - mu) / sd, z - zm).predict((Xe - mu) / sd)) + zm)
G = [(r, h, tf) for r in [(5,), (10,), (20,), (5, 20)] for h in [2, 3, 4, 6, 8, 12] for tf in ['id', 'sqrt']]
PIPES = [(v, m) for v in ['rs', 'ts'] for m in ['none', 'cum']]
R = {}
for te in C:
    tr = [c for c in C if c != te]; best = {}
    for v, m in PIPES:                              # per pipeline: inner selection of (refs,h,tf), keep inner raw preds
        cand = []
        for g in G:
            inn = {b: predV([a], b, v, g[0], m, g[1], g[2]) for a, b in [(tr[0], tr[1]), (tr[1], tr[0])]}
            cand.append((np.mean([rm(ciso(inn[b]), y(b)) for b in inn]), g, inn))
        s, g, inn = min(cand, key=lambda z: z[0]); best[(v, m)] = (s, g, inn, predV(tr, te, v, g[0], m, g[1], g[2]))
    order = sorted(best, key=lambda k: best[k][0])
    ens = []
    for M in range(1, len(order) + 1):              # ensemble of the M best pipelines (by inner score); average raw preds, then project
        sub = order[:M]
        s = np.mean([rm(ciso(np.mean([best[k][2][b] for k in sub], 0)), y(b)) for b in tr])
        p = ciso(np.mean([best[k][3] for k in sub], 0)); ens.append((s, M, sub, p))
    s, M, sub, p = min(ens, key=lambda z: z[0])
    R[te] = dict(inner=s, M=M, members=[f'{a}-{b}' for a, b in sub], rmse=rm(p, y(te)), mae=float(np.abs(p - y(te)).mean()), pred=p.tolist(),
                 all_M=[(e[1], round(e[0], 2), round(rm(e[3], y(te)), 2)) for e in ens], singles={f'{k[0]}-{k[1]}': (round(best[k][0], 2), round(rm(ciso(best[k][3]), y(te)), 2)) for k in best})
    print(te, 'chosen M', M, R[te]['members'], 'test %.2f MAE %.2f' % (R[te]['rmse'], R[te]['mae']), '| M-curve (M,inner,test)', R[te]['all_M'], '| singles (inner,test)', R[te]['singles'], flush=True)
print('ENSEMBLE mean RMSE %.2f MAE %.2f' % (np.mean([R[t]['rmse'] for t in C]), np.mean([R[t]['mae'] for t in C])))
json.dump(R, open('../results/ensemble.json', 'w'))
