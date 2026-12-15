import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__))
import numpy as np, json
exec(open(_os.path.join(_HERE, 'exp_v2.py')).read().split("if __name__")[0])
chs = CH['all']; out = {}
for frac in (0.4, 0.6, 0.8, 1.0):
    for te in C:
        tr = [c for c in C if c != te]; mem = {}
        for v in ('rs', 'ts'):
            for m in ('none', 'cum'):
                sc = [(inner_score(tr, lambda A, B, g=g: pls_pred(A, B, v, m, chs, g, frac), frac), g) for g in G]
                s, g = min(sc, key=lambda z: z[0]); mem[f'{v}-{m}'] = dict(inner=float(s), cfg=str(g), pred=pls_pred(tr, te, v, m, chs, g, frac).tolist())
        out[f'{te}|{frac}'] = mem
        print(frac, te, {k: round(rm(ciso(np.array(x['pred'])), y(te)), 2) for k, x in mem.items()}, flush=True)
    json.dump(out, open('../results/frac_members.json', 'w'))
