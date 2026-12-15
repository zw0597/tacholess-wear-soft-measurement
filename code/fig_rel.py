"""Fig.: reliability of inner selection, ensemble size, sensor subsets and cost."""
import numpy as np, json
from figstyle import setup, panel, COL2, C
import matplotlib.pyplot as plt
setup()
T = ['c1', 'c4', 'c6']; A = json.load(open('../results/anal.json')); E = json.load(open('../results/ensemble.json'))
S = json.load(open('../results/v2_sens.json')); FR = json.load(open('../results/v2_frac.json'))
fig = plt.figure(figsize=(COL2, 2.35))
gs = fig.add_gridspec(1, 4, wspace=0.5, left=0.06, right=0.99, top=0.80, bottom=0.17)
# (a) inner vs test
ax = fig.add_subplot(gs[0, 0]); mk = {'c1': 'o', 'c4': 's', 'c6': '^'}
for name, t, inn, te in A['inner_test']:
    c = C[0] if name.startswith('pipeline') else (C[5] if name.startswith('ensemble') else '0.55')
    ax.scatter(inn, te, s=9, marker=mk[t], facecolor='none', edgecolor=c, lw=0.6)
ax.plot([5, 26], [5, 26], 'k:', lw=0.6)
ax.set_xlim(5, 26); ax.set_ylim(4, 26); ax.set_xlabel('inner cross-tool RMSE (µm)'); ax.set_ylabel('test RMSE (µm)')
r = A['inner_test_corr']; ax.text(25.5, 4.4, f'Spearman ρ = {r["spearman"]:.2f}\nn = {r["n"]}', fontsize=5.6, ha='right', va='bottom')
ax.set_title('inner vs. test error', fontsize=6.6, pad=2); panel(ax, '(a)', x=-0.32, y=1.03)
from matplotlib.lines import Line2D
h = [Line2D([], [], ls='', marker='o', mfc='none', mec=C[0], ms=3.5, label='pipelines'), Line2D([], [], ls='', marker='o', mfc='none', mec=C[5], ms=3.5, label='ensembles'),
     Line2D([], [], ls='', marker='o', mfc='none', mec='0.55', ms=3.5, label='baselines, ablations')]
h += [Line2D([], [], ls='', marker=mk[t], mfc='none', mec='k', ms=3.5, label=f'test {t.upper()}') for t in T]
fig.legend(handles=h, ncol=6, fontsize=5.8, loc='upper left', bbox_to_anchor=(0.03, 1.02), columnspacing=1.0, handletextpad=0.3)
# (b) ensemble size
ax = fig.add_subplot(gs[0, 1])
for i, t in enumerate(T):
    am = np.array(E[t]['all_M']); ax.plot(am[:, 0], am[:, 2], '-' + mk[t], color=C[i * 2 if i < 2 else 4], ms=3, lw=0.8, label=t.upper())
    sel = E[t]['M']; ax.plot(sel, am[sel - 1, 2], marker=mk[t], ms=6, mfc='none', mec='k', mew=0.6, ls='')
ax.set_xticks([1, 2, 3, 4]); ax.set_xlabel('pipelines averaged, M'); ax.set_ylabel('test RMSE (µm)'); ax.set_ylim(5, 18)
ax.text(4.0, 17.6, 'black ring: M chosen\nby inner validation', fontsize=5.3, ha='right', va='top')
ax.legend(fontsize=5.6, loc='lower left', handlelength=1.4)
ax.set_title('ensemble size', fontsize=6.6, pad=2); panel(ax, '(b)', x=-0.32, y=1.03)
# (c) sensor subsets
ax = fig.add_subplot(gs[0, 2]); sub = [('all', FR), ('force', S), ('vib', S)]; x = np.arange(3); w = 0.25
for i, (m, c) in enumerate([('ours', C[0]), ('ridge', C[2]), ('gbdt', C[4])]):
    v = [np.mean([o['rmse'] for o in d[f'{m}|{s}|1.0']]) for s, d in sub]
    ax.bar(x + (i - 1) * w, v, w, color=c, label={'ours': 'Ours', 'ridge': 'Ridge', 'gbdt': 'GBDT'}[m])
    for xi, vi in zip(x + (i - 1) * w, v): ax.text(xi, vi + 0.5, f'{vi:.1f}', ha='center', fontsize=4.8, rotation=90, va='bottom')
ax.set_xticks(x); ax.set_xticklabels(['all', 'force', 'vib.+AE']); ax.set_ylabel('mean RMSE (µm)'); ax.set_ylim(0, 38)
ax.legend(fontsize=5.6, loc='upper left', handlelength=1.0, ncol=3, columnspacing=0.6)
ax.set_title('sensor subsets (100% of life)', fontsize=6.6, pad=2); panel(ax, '(c)', x=-0.32, y=1.03)
# (d) cost
ax = fig.add_subplot(gs[0, 3]); c = A['cost']
pts = [('Ours', c['ours_params'], 11.00, c['ours_latency_ms'], C[0]), ('Ridge', c['ridge_params'], 13.77, None, C[2]),
       ('GBDT', c['gbdt_params'], 13.43, c['gbdt_latency_ms'], C[4]), ('CNN-ResNet-\nCBAM-BiGRU', c['deep_params'], 28.61, c['deep_latency_ms'], C[1])]
for lb, p, r, l, col in pts:
    ax.scatter(p, r, s=18, color=col, zorder=3)
    off = {'Ours': (1.6, -1.5), 'Ridge': (1.6, 0.3), 'GBDT': (1.6, 1.0), 'CNN-ResNet-\nCBAM-BiGRU': (0.55, 0)}[lb]
    ax.text(p * off[0], r + off[1], lb, fontsize=5.4, color=col, va='center', ha='right' if 'CNN' in lb else 'left')
ax.set_xscale('log'); ax.set_xlim(80, 1e6); ax.set_ylim(5, 32); ax.set_xlabel('stored parameters'); ax.set_ylabel('mean RMSE (µm)')
ax.set_title('accuracy vs. model size', fontsize=6.6, pad=2); panel(ax, '(d)', x=-0.32, y=1.03)
fig.savefig('../figs/fig_rel.pdf'); fig.savefig('../figs/fig_rel.png', dpi=220)
