"""Tables for the measured variable-speed data and the external NASA validation."""
import json, numpy as np
W = '../tables/'
R = json.load(open('../external/ott_res.json')); N = {}
prof = {'A': 'increasing', 'B': 'decreasing', 'C': 'incr.\\,/\\,decr.', 'D': 'decr.\\,/\\,incr.'}
L = []
for p in 'ABCD':
    rs = [r for r in R if r['file'][2] == p]
    fr = f"{min(r['f_min'] for r in rs) * 60:.0f}--{max(r['f_max'] for r in rs) * 60:.0f}"
    sp = ' / '.join(f"{100 * r['rpm_rel_rms']:.2f}" for r in rs)
    jt = ' / '.join(f"{r['jitter_rms_deg']:.1f}" for r in rs)
    T = np.median([r['amp_ratio_tacholess'][:3] for r in rs], 0); F = np.median([r['amp_ratio_fixedtime'][:3] for r in rs], 0)
    L.append(f"{p} ({prof[p]}) & {fr} & {sp} & {jt} & " + ' / '.join(f'{v:.2f}' for v in T) + ' & ' + ' / '.join(f'{v:.2f}' for v in F) + '\\\\')
    N[p] = dict(rel=[r['rpm_rel_rms'] for r in rs], jit=[r['jitter_rms_deg'] for r in rs], T=T.tolist(), F=F.tolist())
open(W + 'tab_real.tex', 'w').write('\n'.join(L) + '\n\\bottomrule\n')
S = json.load(open('../external/res_nasa_summary.json')); L = []
nm = {'ours': 'Ours (frozen design)', 'ridge': 'Ridge', 'gbdt': 'GBDT', 'time': 'Cutting time only', 'crcb': 'CNN-ResNet-CBAM-BiGRU$^\\dagger$'}
for f in ['0.4', '0.6', '0.8', '1.0']:
    L.append(f'\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{$f={float(f):g}$}}}}\\\\')
    best = min(S[f]['pooled'].values())
    for k in [m for m in ['ours', 'ridge', 'gbdt', 'crcb', 'time'] if m in S[f]['pooled']]:
        pv = S[f]['pooled'][k]; ps = f'\\textbf{{{pv:.0f}}}' if pv == best else f'{pv:.0f}'
        if k == 'ours': w = '--- & ---'
        else: w = f"{S[f]['wilcoxon'][k]['wins']}/15 & {S[f]['wilcoxon'][k]['p']:.3f}"
        L.append(f"{nm[k]} & {ps} & {S[f]['mean'][k]:.0f} & {S[f]['median'][k]:.0f} & {max(S[f]['per_case'][k]):.0f} & {w}\\\\")
    if f != '1.0': L.append('\\midrule')
open(W + 'tab_ext.tex', 'w').write('\n'.join(L) + '\n\\bottomrule\n')
json.dump(dict(real=N, ext=S), open(W + 'numbers3.json', 'w'), indent=1)
print(open(W + 'tab_real.tex').read()); print(open(W + 'tab_ext.tex').read())
