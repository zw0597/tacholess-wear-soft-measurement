"""All manuscript tables from result files. Writes ../tables/tab_*.tex and numbers2.json"""
import numpy as np, json, glob, os
T = ['c1', 'c4', 'c6']; y = {c: np.load(f'{c}_feat.npz')['wear'].mean(1) for c in T}
rm = lambda p, t: float(np.sqrt(((np.asarray(p) - t) ** 2).mean())); ma = lambda p, t: float(np.abs(np.asarray(p) - t).mean())
r2 = lambda p, t: float(1 - ((np.asarray(p) - t) ** 2).sum() / ((t - t.mean()) ** 2).sum())
from sklearn.isotonic import IsotonicRegression
def ciso(p): return np.array([IsotonicRegression().fit(np.arange(i + 1), p[:i + 1]).predict([i])[0] for i in range(len(p))])
M = {k: {o['te']: o for o in json.load(open(f'../results/m_{k}.json'))} for k in
     ['Ridge-stat', 'PLS-stat', 'GBDT-p34', 'MLP-p34', 'Ours-TS', 'Ours-RS', 'abl-noRef', 'abl-noIso', 'abl-ridge', 'abl-RSonly', 'abl-statonly']}
V2 = json.load(open('../results/v2_final.json')); ENS = json.load(open('../results/ensemble.json')); A = json.load(open('../results/anal.json'))
FR = json.load(open('../results/v2_frac.json')); SE = json.load(open('../results/v2_sens.json')); FM = json.load(open('../results/frac_members.json')); UB = json.load(open('../results/usage_baseline.json'))
CR = {}
for f in sorted(glob.glob('../results/crcb_c*_s*.json')):
    d = json.load(open(f)); CR.setdefault(d['te'], []).append(np.array(d['pred']))
N = {}; W = '../tables/'
def row(name, pr, multi=False, bold=False):
    cells, rs, mas = [], [], []
    for te in T:
        P = pr[te] if multi else [pr[te]]
        R = [rm(p, y[te]) for p in P]; Aa = [ma(p, y[te]) for p in P]; Q = [r2(p, y[te]) for p in P]
        N[f'main|{name}|{te}'] = dict(rmse=np.mean(R), mae=np.mean(Aa), r2=np.mean(Q))
        if multi: cells += [f'\\pmstd{{{np.mean(R):.2f}}}{{{np.std(R):.2f}}}', f'\\pmstd{{{np.mean(Aa):.2f}}}{{{np.std(Aa):.2f}}}', f'{np.mean(Q):.3f}']
        else: cells += [f'{R[0]:.2f}', f'{Aa[0]:.2f}', f'{Q[0]:.3f}']
        rs.append(np.mean(R)); mas.append(np.mean(Aa))
    N[f'main|{name}|mean'] = dict(rmse=np.mean(rs), mae=np.mean(mas))
    tail = [f'{np.mean(rs):.2f}', f'{np.mean(mas):.2f}']
    if bold: tail = [f'\\textbf{{{v}}}' for v in tail]
    return name + ' & ' + ' & '.join(cells) + ' & ' + ' & '.join(tail) + '\\\\'
cc = {te: np.mean([y[c] for c in T if c != te], 0) for te in T}
mem = lambda i: {t: np.array(V2[t]['members'][i]) for t in T}
L = [row('Cut count only', cc), row('Ridge (statistics)', {t: M['Ridge-stat'][t]['pred'] for t in T}),
     row('PLS (statistics)', {t: M['PLS-stat'][t]['pred'] for t in T}),
     row('GBDT (238 features~\\cite{sun2026cnn})', {t: M['GBDT-p34'][t]['pred'] for t in T}),
     row('MLP (238 features~\\cite{sun2026cnn})', {t: M['MLP-p34'][t]['pred'] for t in T}),
     row('CNN-ResNet-CBAM-BiGRU$^\\dagger$', CR, multi=True), '\\midrule',
     '\\multicolumn{12}{@{}l}{\\emph{Proposed pipelines, used alone}}\\\\',
     row('\\quad angle view', mem(0)), row('\\quad angle view $+W$', mem(1)), row('\\quad time view', mem(2)), row('\\quad time view $+W$', mem(3)),
     '\\multicolumn{12}{@{}l}{\\emph{Combinations}}\\\\',
     row('\\quad inner-selected subset$^\\ddagger$', {t: ENS[t]['pred'] for t in T}),
     row('\\quad average of four (proposed)', {t: V2[t]['pred'] for t in T}, bold=True)]
open(W + 'tab_main.tex', 'w').write('\n'.join(L) + '\n\\bottomrule\n')
# data efficiency table
def deep(f):
    if f == 1.0: return {t: CR[t] for t in T}
    fs = {t: [np.array(json.load(open(x))['pred']) for x in sorted(glob.glob(f'../results/crcbf_{t}_s*_f{f}.json'))] for t in T}
    return fs if all(fs[t] for t in T) else None
def fm_pred(t, f, keys): return ciso(np.mean([np.array(FM[f'{t}|{f}'][k]['pred']) for k in keys], 0))
rowsE = [('Ours (average of four)', lambda t, f: np.array({o['te']: o for o in FR[f'ours|all|{f}']}[t]['pred'])),
         ('\\quad without $W$ (two members)', lambda t, f: fm_pred(t, f, ['rs-none', 'ts-none'])),
         ('\\quad with $W$ only (two members)', lambda t, f: fm_pred(t, f, ['rs-cum', 'ts-cum'])),
         ('\\quad angle view alone', lambda t, f: fm_pred(t, f, ['rs-none'])),
         ('Ridge (statistics)', lambda t, f: np.array({o['te']: o for o in FR[f'ridge|all|{f}']}[t]['pred'])),
         ('GBDT (238 features)', lambda t, f: np.array({o['te']: o for o in FR[f'gbdt|all|{f}']}[t]['pred'])),
         ('Cut count only (fitted)', lambda t, f: np.array(UB[f'{f}|{t}']['pred']))]
L = []
for f in [0.4, 0.6, 0.8, 1.0]:
    L.append(f'\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{$f={f:g}$ ({int(round(315 * f))} labelled cuts per development tool)}}}}\\\\')
    best = None; R_ = []
    for name, fn in rowsE:
        v = [rm(fn(t, f), y[t]) for t in T]; R_.append((name, v))
    dp = deep(f)
    if dp: R_.append(('CNN-ResNet-CBAM-BiGRU$^\\dagger$', [np.mean([rm(p, y[t]) for p in dp[t]]) for t in T]))
    else: R_.append(('CNN-ResNet-CBAM-BiGRU$^\\dagger$', None))
    mn = min(np.mean(v) for _, v in R_ if v is not None)
    for name, v in R_:
        if v is None: L.append(name + ' & -- & -- & -- & -- & --\\\\'); continue
        m = np.mean(v); N[f'eff|{name}|{f}'] = dict(per=v, mean=m)
        ms = f'\\textbf{{{m:.2f}}}' if abs(m - mn) < 1e-9 else f'{m:.2f}'
        L.append(name + ' & ' + ' & '.join(f'{x:.2f}' for x in v) + f' & {ms} & {np.max(v):.2f}\\\\')
    if f != 1.0: L.append('\\midrule')
open(W + 'tab_eff.tex', 'w').write('\n'.join(L) + '\n\\bottomrule\n')
# stage table (mean over tools) RMSE and bias
S = ['1-50', '51-250', '251-315']; L = []
for m in ['Ours', 'Ridge', 'GBDT', 'CNN-ResNet-CBAM-BiGRU']:
    r = [np.mean([A['stage'][m][t][s] for t in T]) for s in S]; b = [np.mean([A['stage_bias'][m][t][s] for t in T]) for s in S]
    wb = [z[0] for z in A['wbin'][m]]
    N[f'stage|{m}'] = dict(rmse=r, bias=b, wbin=wb)
    nm = m if m != 'CNN-ResNet-CBAM-BiGRU' else 'CNN-ResNet-CBAM-BiGRU$^\\dagger$'
    L.append(nm + ' & ' + ' & '.join(f'{x:.1f}' for x in r) + ' & ' + ' & '.join('$' + f'{x + 0.0:+.1f}'.replace('-0.0', '+0.0') + '$' for x in b) + ' & ' + ' & '.join(f'{x:.1f}' for x in wb) + '\\\\')
open(W + 'tab_stage.tex', 'w').write('\n'.join(L) + '\n\\bottomrule\n')
# ablation (single angle-view pipeline without W)
AB = [('Angle-view pipeline (reference)', 'Ours-RS'), ('without monotone projection', 'abl-noIso'), ('ridge instead of PLS', 'abl-ridge'),
      ('fixed-time instead of angle view', 'Ours-TS'), ('without self-referencing', 'abl-noRef'),
      ('angle-domain features only', 'abl-RSonly'), ('cut statistics only', 'abl-statonly')]
L = []
for lab, k in AB:
    c = [f"{M[k][t]['rmse']:.2f}" for t in T]; mr = np.mean([M[k][t]['rmse'] for t in T]); mm = np.mean([M[k][t]['mae'] for t in T])
    L.append(lab + ' & ' + ' & '.join(c) + f' & {mr:.2f} & {mm:.2f}\\\\'); N[f'abl|{k}'] = dict(rmse=mr, mae=mm, per=[M[k][t]['rmse'] for t in T])
    if k == 'Ours-RS': L.append('\\midrule')
open(W + 'tab_abl.tex', 'w').write('\n'.join(L) + '\n\\bottomrule\n')
# intervals
L = []
for lab, src in [('Ridge (statistics)', M['Ridge-stat']), ('GBDT (238 features)', M['GBDT-p34']), ('Angle-view pipeline', M['Ours-RS']), ('Ours, constant width', V2)]:
    c = []
    for t in T: c += [f"{2 * src[t]['q90']:.1f}", f"{src[t]['cov90']:.3f}"]; N[f'int|{lab}|{t}'] = dict(width=2 * src[t]['q90'], cov=src[t]['cov90'])
    L.append(lab + ' & ' + ' & '.join(c) + '\\\\')
IP = json.load(open('../results/int_prop.json')); c = []
for t in T: c += [f"{IP[t]['width']:.1f}", f"{IP[t]['cov']:.3f}"]; N[f'int|prop|{t}'] = IP[t]
L.append('Ours, wear-scaled (proposed) & ' + ' & '.join(c) + '\\\\')
open(W + 'tab_int.tex', 'w').write('\n'.join(L) + '\n\\bottomrule\n')
# sensors and cost
c = A['cost']; L = []
for lab, key, par, tr, lat in [('Ours', 'ours', c['ours_params'], c['ours_train_s'], c['ours_latency_ms']),
                               ('Ridge', 'ridge', c['ridge_params'], c['ridge_train_s'], c['ridge_latency_ms']),
                               ('GBDT', 'gbdt', c['gbdt_params'], c['gbdt_train_s'], c['gbdt_latency_ms'])]:
    v = [np.mean([o['rmse'] for o in (FR if s == 'all' else SE)[f'{key}|{s}|1.0']]) for s in ['all', 'force', 'vib']]
    N[f'sens|{key}'] = v
    L.append(lab + ' & ' + ' & '.join(f'{x:.2f}' for x in v) + f' & {par:,} & {tr:.1f} & ' + (f'{lat:.2f}' if lat else '$<$0.1') + '\\\\')
L.append(f"CRCB$^\\dagger$ & 28.61 & -- & -- & {c['deep_params']:,} & {c['deep_train_s']:.0f} & {c['deep_latency_ms']:.1f}\\\\")
open(W + 'tab_cost.tex', 'w').write('\n'.join(L).replace(',', '\\,') + '\n\\bottomrule\n')
N['cost'] = c; N['inner_test_corr'] = A['inner_test_corr']; N['members'] = A['members']
N['v2'] = {t: {k: V2[t][k] for k in ['rmse', 'mae', 'r2', 'q90', 'cov90', 'cfgs']} for t in T}
json.dump(N, open(W + 'numbers2.json', 'w'), indent=1, default=str)
for k, v in N.items():
    if k.startswith('eff') or k.startswith('main') and 'mean' in k: print(k, v if not isinstance(v, dict) else {a: (np.round(b, 2) if not isinstance(b, str) else b) for a, b in v.items()})
