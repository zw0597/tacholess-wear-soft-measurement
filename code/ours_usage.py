import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__))
import os, json, numpy as np
os.environ['USAGE'] = '1'
exec(open(_os.path.join(_HERE, 'exp_v2.py')).read().split("if __name__")[0])
try: out = json.load(open('../results/v2u_frac.json'))
except Exception: out = {}
for frac in (0.4, 0.6, 0.8, 1.0):
    for te in C:
        key = f'{frac}|{te}'
        if key in out: continue
        tr = [c for c in C if c != te]; p = ours(tr, te, CH['all'], frac)
        out[key] = dict(te=te, rmse=rm(p, y(te)), mae=float(np.abs(p - y(te)).mean()), pred=list(map(float, p)))
        json.dump(out, open('../results/v2u_frac.json', 'w')); print(key, round(out[key]['rmse'], 2), flush=True)
