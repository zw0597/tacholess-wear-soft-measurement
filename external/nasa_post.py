"""Post-processing of the NASA milling run: statistics, intervals. Output res_nasa_summary.json"""
import numpy as np, json
from scipy.stats import wilcoxon
exec(open('nasa_mill.py').read().split("if __name__")[0])
RES = json.load(open('res_nasa.json')); S = {}
import os
for f in ('0.4', '0.6', '0.8', '1.0'):
    fn = f'res_nasa_crcb_s0_f{f}.json'
    if os.path.exists(fn):
        for k, v in json.load(open(fn)).items():
            if k in RES: RES[k]['crcb'] = dict(pred=v['pred'], rmse=v['rmse'])
def q(r, a=0.9): n = len(r); return np.sort(r)[min(int(np.ceil((n + 1) * a)), n) - 1]
for frac in (0.4, 0.6, 0.8, 1.0):
    k = lambda c: f'{c}|{frac}'
    if not all(k(c) in RES for c in CASES): continue
    MM = ['ours', 'ridge', 'gbdt', 'time'] + (['crcb'] if all('crcb' in RES[k(c)] for c in CASES) else [])
    M = {m: np.array([RES[k(c)][m]['rmse'] for c in CASES]) for m in MM}
    # pooled RMSE over all labelled runs, plus per-case statistics
    pooled = {}
    for m in M:
        e = np.concatenate([(np.array(RES[k(c)][m]['pred']) - DATA[c]['vb'])[np.isfinite(DATA[c]['vb'])] for c in CASES]); pooled[m] = float(np.sqrt((e ** 2).mean()))
    st = {}
    for m in MM[1:]:
        w = wilcoxon(M['ours'], M[m], alternative='less'); st[m] = dict(p=float(w.pvalue), wins=int((M['ours'] < M[m]).sum()))
    mem = {mm: float(np.mean([rm(np.array(RES[k(c)]['ours']['members'][mm]['pred']), DATA[c]['vb']) for c in CASES])) for mm in ('none', 'cum')}
    S[str(frac)] = dict(mean={m: float(v.mean()) for m, v in M.items()}, median={m: float(np.median(v)) for m, v in M.items()},
                        pooled=pooled, per_case={m: v.tolist() for m, v in M.items()}, wilcoxon=st, members=mem, cases=CASES)
    print(frac, {m: round(v.mean(), 1) for m, v in M.items()}, 'median', {m: round(np.median(v), 1) for m, v in M.items()}, 'pooled', {m: round(v, 1) for m, v in pooled.items()}, st, mem)
# intervals with full labels: inner LOCO predictions of the averaged estimator with the selected configurations
frac = 1.0; IV = {}
for te in CASES:
    tr = [c for c in CASES if c != te]; mem = RES[f'{te}|{frac}']['ours']['members']; res_c, res_p = [], []
    fl = 0.1 * max(np.nanmax(DATA[c]['vb']) for c in tr)   # scale floor: 10% of the largest development label
    for v in tr:
        ps = [pls_fit_pred([c for c in tr if c != v], v, mode, eval(mem[mode]['cfg']), frac) for mode in ('none', 'cum')]
        p = ciso(np.mean(ps, 0)); yv = DATA[v]['vb']; m = np.isfinite(yv)
        res_c.append(np.abs(p[m] - yv[m])); res_p.append(np.abs(p[m] - yv[m]) / np.maximum(p[m], fl))
    qc, qp = q(np.concatenate(res_c)), q(np.concatenate(res_p))
    P = np.array(RES[f'{te}|{frac}']['ours']['pred']); yt = DATA[te]['vb']; m = np.isfinite(yt); e = np.abs(P[m] - yt[m])
    IV[te] = dict(const=dict(cov=float((e <= qc).mean()), width=float(2 * qc)), prop=dict(cov=float((e <= qp * np.maximum(P[m], fl)).mean()), width=float(2 * (qp * np.maximum(P[m], fl)).mean())), n=int(m.sum()))
cov = lambda kind: float(sum(IV[c][kind]['cov'] * IV[c]['n'] for c in IV) / sum(IV[c]['n'] for c in IV))
S['intervals'] = dict(per_case=IV, pooled_cov_const=cov('const'), pooled_cov_prop=cov('prop'),
                      mean_width_const=float(np.mean([IV[c]['const']['width'] for c in IV])), mean_width_prop=float(np.mean([IV[c]['prop']['width'] for c in IV])))
print(S['intervals']['pooled_cov_const'], S['intervals']['pooled_cov_prop'], S['intervals']['mean_width_const'], S['intervals']['mean_width_prop'])
json.dump(S, open('res_nasa_summary.json', 'w'), indent=1)
