import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__))
import numpy as np, json
exec(open(_os.path.join(_HERE, 'exp_v2.py')).read().split("if __name__")[0])
chs = CH['all']; out = {}
for te in C:
    tr = [c for c in C if c != te]; preds, inner = [], {tr[0]: [], tr[1]: []}; cfgs = []
    for v in ('rs', 'ts'):
        for m in ('none', 'cum'):
            sc = [(inner_score(tr, lambda A, B, g=g: pls_pred(A, B, v, m, chs, g, 1.0), 1.0), g) for g in G]
            s, g = min(sc, key=lambda z: z[0]); cfgs.append((v, m, str(g), round(s, 2)))
            preds.append(pls_pred(tr, te, v, m, chs, g, 1.0))
            for a, b in [(tr[0], tr[1]), (tr[1], tr[0])]: inner[b].append(pls_pred([a], b, v, m, chs, g, 1.0))
    p = ciso(np.mean(preds, 0)); t = y(te)
    res = np.concatenate([np.abs(ciso(np.mean(inner[b], 0)) - y(b)) for b in tr]); n = len(res)
    q = np.sort(res)[min(int(np.ceil((n + 1) * 0.9)), n) - 1]
    out[te] = dict(rmse=rm(p, t), mae=float(np.abs(p - t).mean()), r2=float(1 - ((p - t) ** 2).sum() / ((t - t.mean()) ** 2).sum()),
                   q90=float(q), cov90=float((np.abs(p - t) <= q).mean()), cfgs=cfgs, pred=p.tolist(),
                   members=[ciso(x).tolist() for x in preds], inner={b: ciso(np.mean(inner[b], 0)).tolist() for b in tr})
    print(te, 'RMSE %.2f MAE %.2f R2 %.3f width %.1f cov %.3f' % (out[te]['rmse'], out[te]['mae'], out[te]['r2'], 2 * q, out[te]['cov90']), cfgs, flush=True)
json.dump(out, open('../results/v3_final.json', 'w'))
