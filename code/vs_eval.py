"""Wear estimation under semi-synthetic speed variation: angle view (tacholess / oracle) vs fixed-time view.
Resumable; member predictions in res/vs_members.json"""
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__))
import json, numpy as np, sys
exec(open(_os.path.join(_HERE, 'exp_v2.py')).read().split("if __name__")[0])
ORIG = {c: dict(np.load(f'{c}_feat.npz')) for c in C}
try: OUT = json.load(open('../results/vs_members.json'))
except Exception: OUT = {}
def set_gamma(g):
    for c in C:
        v = np.load(f'vs/{c}_vs{g:02d}.npz'); d = dict(ORIG[c]); d['rs'] = v['rs']; d['ts'] = v['ts']; d['orc'] = v['orc']; D[c] = d
for frac in [float(a) for a in sys.argv[1:]] or [1.0, 0.4]:
    for g in (0, 10, 20, 30):
        set_gamma(g)
        for te in C:
            tr = [c for c in C if c != te]
            for v in ('rs', 'ts', 'orc'):
                for m in ('none', 'cum'):
                    key = f'{frac}|{g}|{te}|{v}|{m}'
                    if key in OUT: continue
                    sc = [(inner_score(tr, lambda A, B, gg=gg: pls_pred(A, B, v, m, CH['all'], gg, frac), frac), gg) for gg in G]
                    gg = min(sc, key=lambda z: z[0])[1]
                    OUT[key] = dict(cfg=str(gg), pred=list(map(float, pls_pred(tr, te, v, m, CH['all'], gg, frac))))
                    json.dump(OUT, open('../results/vs_members.json', 'w')); print(key, flush=True)
