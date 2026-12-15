"""Fig. data efficiency: training on early life of the development tools."""
import numpy as np, json, glob
from figstyle import setup, panel, COL2, C
import re
import matplotlib.pyplot as plt
setup()
T = ['c1', 'c4', 'c6']; y = {c: np.load(f'{c}_feat.npz')['wear'].mean(1) for c in T}
V = json.load(open('../results/v2_frac.json')); rm = lambda p, t: float(np.sqrt(((np.array(p) - t) ** 2).mean()))
F = [0.4, 0.6, 0.8, 1.0]
def deep(frac):
    out = {}
    for te in T:
        fs = glob.glob(f'../results/crcb_{te}_s*.json') if frac == 1.0 else glob.glob(f'../results/crcbf_{te}_s*_f{frac}.json')
        out[te] = [np.array(json.load(open(f))['pred']) for f in fs]
    return out
DP = {f: deep(f) for f in [0.4, 0.6, 1.0]}
CC = {}; _blk = None
for line in open('../tables/tab_eff.tex'):
    m_ = re.search(r'f=([0-9.]+)', line)
    if m_: _blk = float(m_.group(1))
    if line.startswith('Cut count only'): v_ = [float(x) for x in re.findall(r'\d+\.\d+', line)]; CC[_blk] = dict(zip(['c1', 'c4', 'c6', 'mean'], v_[:4]))
M = [('Ours', 'ours', C[0], '-o'), ('Ridge', 'ridge', C[2], '--s'), ('GBDT', 'gbdt', C[4], ':^'), ('CNN-ResNet-CBAM-BiGRU', 'deep', C[1], '-.D')]
def curve(key, te):
    xs, ms, ss = [], [], []
    for f in F:
        if key == 'deep':
            if f not in DP: continue
            r = [rm(p, y[te]) for p in DP[f][te]]; xs.append(f); ms.append(np.mean(r)); ss.append(np.std(r))
        else:
            r = {o['te']: o for o in V[f'{key}|all|{f}']}[te]; xs.append(f); ms.append(r['rmse']); ss.append(0)
    return np.array(xs), np.array(ms), np.array(ss)
fig = plt.figure(figsize=(COL2, 3.9))
gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.1], hspace=0.62, wspace=0.42, left=0.065, right=0.99, top=0.90, bottom=0.10)
TAB = {}
for j, te in enumerate(T + ['mean']):
    ax = fig.add_subplot(gs[0, j])
    for lb, key, c, st in M:
        if te == 'mean':
            cs = [curve(key, t) for t in T]; xs = cs[0][0]; ms = np.mean([z[1] for z in cs], 0); ss = 0 * ms
        else: xs, ms, ss = curve(key, te)
        ax.plot(xs * 100, ms, st, color=c, ms=2.6, lw=0.9, label=lb)
        if key == 'deep' and te != 'mean': ax.fill_between(xs * 100, ms - ss, ms + ss, color=c, alpha=0.15, lw=0)
        for x, m_ in zip(xs, ms): TAB[f'{key}|{te}|{x}'] = float(m_)
    ax.plot(np.array(F) * 100, [CC[f][te] for f in F], ':', color='0.45', marker='x', ms=2.6, lw=0.8, label='cut count only (fitted)')
    ax.set_xlabel('training life used (%)'); ax.set_ylabel('RMSE (µm)') if j == 0 else None
    ax.set_title('mean of three tools' if te == 'mean' else f'test tool {te.upper()}', fontsize=7, pad=2); ax.set_xticks([40, 60, 80, 100]); ax.set_ylim(0, 85)
    panel(ax, f'({"abcd"[j]})', x=-0.30 if j == 0 else -0.22, y=1.04)
    if j == 0: ax.plot([], [], 'k-', lw=1.2, label='measured wear'); ax.legend(ncol=6, fontsize=5.8, loc='lower left', bbox_to_anchor=(0.0, 1.14), columnspacing=1.0, handlelength=2.0)
k = np.arange(1, 316)
for j, te in enumerate(T):
    ax = fig.add_subplot(gs[1, j]); f = 0.4; nt = int(round(315 * f))
    trs = [c for c in T if c != te]; top = max(y[c][:nt].max() for c in trs)
    ax.axhspan(0, top, color='0.93', zorder=0); ax.text(310, 8, 'grey: wear range\nseen in training', fontsize=5.4, color='0.4', va='bottom', ha='right')
    ax.plot(k, y[te], 'k-', lw=1.2, label='measured', zorder=4)
    for lb, key, c, st in M:
        if key == 'deep': p = np.mean(DP[f][te], 0)
        else: p = np.array({o['te']: o for o in V[f'{key}|all|{f}']}[te]['pred'])
        ax.plot(k, p, '-', color=c, lw=0.8 if key == 'ours' else 0.6, zorder=3 if key == 'ours' else 2)
    ax.text(0.03, 0.97, 'RMSE (µm)\n' + '\n'.join(f"{lb.split('-')[0] if key == 'deep' else lb}: {TAB[f'{key}|{te}|0.4']:.1f}" for lb, key, c, st in M), transform=ax.transAxes, fontsize=5.2, va='top', ha='left', color='0.15', linespacing=1.25)
    ax.set_xlim(1, 315); ax.set_ylim(0, 260); ax.set_xlabel('cut index'); ax.set_ylabel('mean flank wear (µm)') if j == 0 else None
    ax.set_title(f'{te.upper()}, trained on first 40% of life', fontsize=7, pad=2)
    panel(ax, f'({"efg"[j]})', x=-0.30 if j == 0 else -0.22, y=1.04)
ax = fig.add_subplot(gs[1, 3])
gain = [np.mean([TAB[f'{b}|{t}|{f}'] for t in T]) / np.mean([TAB[f'ours|{t}|{f}'] for t in T]) for f in [0.4, 0.6, 1.0] for b in ['deep']]
for lb, key, c, st in M[1:]:
    fs = [0.4, 0.6, 1.0] if key == 'deep' else F
    ax.plot(np.array(fs) * 100, [np.mean([TAB[f'{key}|{t}|{f}'] for t in T]) / np.mean([TAB[f'ours|{t}|{f}'] for t in T]) for f in fs], st, color=c, ms=2.6, lw=0.9, label=lb)
ax.axhline(1, color='k', lw=0.6, ls=':')
for lb, key, c, st in M[1:]:
    r40 = np.mean([TAB[f'{key}|{t}|0.4'] for t in T]) / np.mean([TAB[f'ours|{t}|0.4'] for t in T])
    ax.annotate(f'{r40:.1f}×', (40, r40), xytext=(-3, 3 if key != 'ridge' else -8), textcoords='offset points', ha='right', fontsize=5.4, color=c)
ax.set_xticks([40, 60, 80, 100]); ax.set_xlabel('training life used (%)'); ax.set_ylabel('RMSE ratio to ours')
ax.set_title('RMSE relative to ours', fontsize=7, pad=2); ax.set_ylim(0, 3.2); ax.set_xlim(30, 104); panel(ax, '(h)', x=-0.22, y=1.04)
fig.savefig('../figs/fig_eff.pdf'); fig.savefig('../figs/fig_eff.png', dpi=200)
json.dump(TAB, open('../results/eff_table.json', 'w'), indent=1)
