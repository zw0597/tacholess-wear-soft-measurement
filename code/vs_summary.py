import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__))
import json, numpy as np
exec(open(_os.path.join(_HERE, 'exp_v2.py')).read().split("def idx_rs")[0])
M = json.load(open('../results/vs_members.json')); out = {}
for frac in ('1.0', '0.4'):
    for g in (0, 10, 20, 30):
        for name, views in [('angle', ('rs',)), ('time', ('ts',)), ('oracle', ('orc',)), ('ours', ('rs', 'ts'))]:
            r = []
            for te in C:
                ks = [f'{frac}|{g}|{te}|{v}|{m}' for v in views for m in ('none', 'cum')]
                if not all(k in M for k in ks): break
                r.append(rm(ciso(np.mean([M[k]['pred'] for k in ks], 0)), y(te)))
            if len(r) == 3: out[f'{frac}|{g}|{name}'] = dict(per=r, mean=float(np.mean(r)))
for k, v in out.items(): print(k, np.round(v['per'], 2), round(v['mean'], 2))
json.dump(out, open('../results/vs_summary.json', 'w'), indent=1)
