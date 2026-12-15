import json, numpy as np
from scipy.stats import spearmanr, wilcoxon
R = json.load(open('res_nasa.json')); exec(open('nasa_mill.py').read().split('OUTF =')[0])
X, G, T, O = [], [], [], []
for f in ['0.4', '0.6', '0.8', '1.0']:
    for c in CASES:
        same = [d for d in CASES if d != c and np.allclose(DATA[d]['cond'][0], DATA[c]['cond'][0])]
        if not same: continue
        X.append(np.nanmax(DATA[c]['vb']) / max(np.nanmax(DATA[d]['vb'][:ntrain(d, float(f))]) for d in same))
        t, o = R[f'{c}|{f}']['time']['rmse'], R[f'{c}|{f}']['ours']['rmse']; T.append(t); O.append(o); G.append((t - o) / t)
X, G, T, O = map(np.array, (X, G, T, O)); r = spearmanr(X, G); hi = X > 1
out = dict(n=len(X), rho=float(r[0]), p=float(r[1]), n_ext=int(hi.sum()), ext_time=float(T[hi].mean()), ext_ours=float(O[hi].mean()), ext_wins=int((O[hi] < T[hi]).sum()),
           ext_p=float(wilcoxon(O[hi], T[hi], alternative='less').pvalue), n_int=int((~hi).sum()), int_time=float(T[~hi].mean()), int_ours=float(O[~hi].mean()))
json.dump(out, open('res_nasa_extrap.json', 'w'), indent=1); print(out)
