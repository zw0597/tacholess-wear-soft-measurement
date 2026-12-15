import numpy as np, json, glob
from figstyle import setup, panel, COL2, C
import matplotlib.pyplot as plt
setup()
T = ['c1', 'c4', 'c6']; y = {c: np.load(f'{c}_feat.npz')['wear'].mean(1) for c in T}
M = {k: {o['te']: o for o in json.load(open(f'../results/m_{k}.json'))} for k in ['Ours-RS', 'Ours-TS', 'GBDT-p34', 'Ridge-stat', 'PLS-stat', 'MLP-p34', 'abl-noRef', 'abl-noIso', 'abl-ridge', 'abl-RSonly', 'abl-statonly']}
CR = {}
for f in glob.glob('../results/crcb_c*_s*.json'):
    d = json.load(open(f)); CR.setdefault(d['te'], []).append(np.array(d['pred']))
fig = plt.figure(figsize=(COL2, 3.6))
gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], hspace=0.62, wspace=0.32, left=0.065, right=0.99, top=0.90, bottom=0.10)
k = np.arange(1, 316)
for j, te in enumerate(T):
    ax = fig.add_subplot(gs[0, j]); o = M['Ours-RS'][te]; p = np.array(o['pred']); q = o['q90']
    ax.fill_between(k, p - q, p + q, color=C[0], alpha=0.15, lw=0, label='ours 90% interval')
    ax.plot(k, y[te], 'k-', lw=1.1, label='measured')
    ax.plot(k, p, '-', color=C[0], lw=0.9, label='ours (RS)')
    ax.plot(k, M['GBDT-p34'][te]['pred'], '-', color=C[4], lw=0.6, label='GBDT')
    ax.plot(k, M['Ridge-stat'][te]['pred'], '-', color=C[2], lw=0.6, label='Ridge')
    ax.plot(k, np.mean(CR[te], 0), '-', color=C[1], lw=0.6, label='CNN-ResNet-CBAM-BiGRU')
    ax.set_xlim(1, 315); ax.set_ylim(0, 280); ax.set_xlabel('cut index'); ax.set_ylabel('mean flank wear (µm)')
    ax.set_title(f'test tool {te.upper()}', fontsize=7, pad=2)
    panel(ax, f'({"abc"[j]})', x=-0.25, y=1.04)
    if j == 0: ax.legend(ncol=6, fontsize=5.6, loc='lower left', bbox_to_anchor=(0.0, 1.13), columnspacing=0.9, handlelength=1.4)
cr = {te: np.mean([np.sqrt(((p - y[te]) ** 2).mean()) for p in CR[te]]) for te in T}
rows = [('Ours (RS)', 'Ours-RS', C[0]), ('Ours (TS)', 'Ours-TS', C[5]), ('GBDT', 'GBDT-p34', C[4]), ('Ridge', 'Ridge-stat', C[2]), ('PLS', 'PLS-stat', C[3]), ('CNN-ResNet-\nCBAM-BiGRU', None, C[1])]
ax = fig.add_subplot(gs[1, 0:2]); x = np.arange(3); w = 0.13
for i, (lb, key, c) in enumerate(rows):
    v = [cr[te] for te in T] if key is None else [M[key][te]['rmse'] for te in T]
    ax.bar(x + (i - 2.5) * w, v, w, color=c, label=lb.replace('\n', ''))
ax.set_xticks(x); ax.set_xticklabels([t.upper() for t in T]); ax.set_ylabel('RMSE (µm)'); ax.set_ylim(0, 52)
ax.legend(ncol=3, fontsize=5.6, loc='upper left', handlelength=1.2, columnspacing=0.8)
panel(ax, '(d)', x=-0.09, y=1.04)
ax = fig.add_subplot(gs[1, 2])
ab = [('full', 'Ours-RS'), ('no monotone', 'abl-noIso'), ('ridge', 'abl-ridge'), ('TS features', 'Ours-TS'), ('no self-ref.', 'abl-noRef'), ('RS only', 'abl-RSonly'), ('stats only', 'abl-statonly')]
v = [np.mean([M[k][te]['rmse'] for te in T]) for _, k in ab]
ax.barh(np.arange(len(ab))[::-1], v, color=[C[0]] + ['0.6'] * (len(ab) - 1), height=0.6)
for i, val in enumerate(v): ax.text(val + 0.2, len(ab) - 1 - i, f'{val:.2f}', va='center', fontsize=5.6)
ax.set_yticks(np.arange(len(ab))[::-1]); ax.set_yticklabels([a for a, _ in ab], fontsize=6); ax.set_xlim(0, 21); ax.set_xlabel('mean RMSE over tools (µm)')
panel(ax, '(e)', x=-0.48, y=1.04)
fig.savefig('../figs/fig_wear.pdf'); fig.savefig('../figs/fig_wear.png', dpi=200)
json.dump({te: cr[te] for te in T}, open('../results/crcb_rmse_mean.json', 'w'))
