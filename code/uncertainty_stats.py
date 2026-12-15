"""Bootstrap confidence intervals for the headline comparisons and within-tool inner/test correlations.
PHM 2010: circular moving-block bootstrap over cuts (block 30) within each test tool, same blocks for both methods;
the mean over the three test tools is resampled tool-wise with independent block resamples.
NASA: bootstrap over the 15 test cases (pooled RMSE recomputed from resampled cases).
Run from the features/ directory: python ../code/uncertainty_stats.py -> ../results/uncertainty_stats.json"""
import json, glob, numpy as np
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
rng = np.random.default_rng(2026); B = 4000; BLK = 30; T = ['c1', 'c4', 'c6']
y = {c: np.load(f'{c}_feat.npz')['wear'].mean(1) for c in T}
R = '../results/'
def ciso(p): return np.array([IsotonicRegression().fit(np.arange(i + 1), p[:i + 1]).predict([i])[0] for i in range(len(p))])
V2 = json.load(open(R + 'v2_frac.json')); UB = json.load(open(R + 'usage_baseline.json'))
def preds(method, f):
    out = {}
    if method in ('ours', 'ridge', 'gbdt'):
        for o in V2[f'{method}|all|{f}']: out[o['te']] = np.array(o['pred'])
    elif method == 'cut':
        for c in T: out[c] = np.array(UB[f'{f}|{c}']['pred'])
    elif method == 'deep':
        for c in T:
            fs = sorted(glob.glob(R + (f'crcb_{c}_s*.json' if f == 1.0 else f'crcbf_{c}_s*_f{f}.json')))
            if not fs: return None
            out[c] = np.mean([np.array(json.load(open(x))['pred']) for x in fs], 0)
    return out
def blocks(n):
    k = int(np.ceil(n / BLK)); st = rng.integers(0, n, k)          # circular blocks: no edge under-sampling
    return (np.concatenate([np.arange(s, s + BLK) for s in st]) % n)[:n]
def rmse(p, t, idx=None):
    if idx is not None: p, t = p[idx], t[idx]
    return float(np.sqrt(((p - t) ** 2).mean()))
out = {'phm': {}, 'nasa': {}}
for f in (0.4, 0.6, 0.8, 1.0):
    P = {m: preds(m, f) for m in ('ours', 'ridge', 'gbdt', 'cut', 'deep')}
    for m in ('ridge', 'gbdt', 'cut', 'deep'):
        if P[m] is None: continue
        obs = np.mean([rmse(P[m][c], y[c]) - rmse(P['ours'][c], y[c]) for c in T])
        bs = []
        for _ in range(B):
            d = []
            for c in T:
                idx = blocks(len(y[c])); d.append(rmse(P[m][c], y[c], idx) - rmse(P['ours'][c], y[c], idx))
            bs.append(np.mean(d))
        bs = np.array(bs)
        out['phm'][f'{m}|{f}'] = dict(diff=float(obs), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                                      frac_pos=float((bs > 0).mean()))
    ours_b = []
    for _ in range(B):
        ours_b.append(np.mean([rmse(P['ours'][c], y[c], blocks(len(y[c]))) for c in T]))
    out['phm'][f'ours|{f}'] = dict(mean=float(np.mean([rmse(P['ours'][c], y[c]) for c in T])),
                                   lo=float(np.percentile(ours_b, 2.5)), hi=float(np.percentile(ours_b, 97.5)))
# NASA: case bootstrap of the pooled-RMSE ratio ours/baseline
NR = json.load(open('../external/res_nasa.json'))
CR = {}
for f in ('0.4', '0.6', '0.8', '1.0'):
    try: CR[f] = json.load(open(f'../external/res_nasa_crcb_s0_f{f}.json'))
    except Exception: pass
cases = sorted({k.split('|')[0] for k in NR}, key=int)
import sys
sys.argv = ['x']; exec(open('../external/nasa_mill.py').read().split("OUTF =")[0])
for f in ('0.4', '0.6', '0.8', '1.0'):
    se = {m: {} for m in ('ours', 'ridge', 'gbdt', 'time', 'crcb')}
    for c in cases:
        yv = DATA[int(c)]['vb']; msk = np.isfinite(yv)
        for m in ('ours', 'ridge', 'gbdt', 'time'):
            se[m][c] = (np.array(NR[f'{c}|{f}'][m]['pred'])[msk] - yv[msk]) ** 2
        if f in CR and f'{c}|{f}' in CR[f]: se['crcb'][c] = (np.array(CR[f][f'{c}|{f}']['pred'])[msk] - yv[msk]) ** 2
    def pooled(m, cs): return float(np.sqrt(np.concatenate([se[m][c] for c in cs]).mean()))
    for m in ('ridge', 'gbdt', 'time', 'crcb'):
        if len(se[m]) != len(cases): continue
        obs = 1 - pooled('ours', cases) / pooled(m, cases); bs = []
        for _ in range(B):
            cs = list(rng.choice(cases, len(cases))); bs.append(1 - pooled('ours', cs) / pooled(m, cs))
        out['nasa'][f'{m}|{f}'] = dict(reduction=float(obs), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                                       frac_pos=float((np.array(bs) > 0).mean()))
# within-tool inner/test correlations
A = json.load(open(R + 'anal.json'))['inner_test']; wt = {}
for c in T:
    pts = [(p[2], p[3]) for p in A if p[1] == c]
    r = spearmanr([a for a, _ in pts], [b for _, b in pts]); wt[c] = dict(n=len(pts), spearman=float(r[0]), p=float(r[1]))
out['within_tool_inner_test'] = wt
json.dump(out, open(R + 'uncertainty_stats.json', 'w'), indent=1)
for k, v in out['phm'].items(): print('PHM', k, {a: round(b, 2) for a, b in v.items()})
for k, v in out['nasa'].items(): print('NASA', k, {a: round(b, 3) for a, b in v.items()})
print(wt)
