"""Fig.: semi-synthetic variable-speed test on measured PHM 2010 signals with the measured wear labels."""
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__))
import numpy as np, json
from figstyle import setup, panel, COL2, C as COL
import matplotlib.pyplot as plt
setup()
exec(open(_os.path.join(_HERE, 'exp_v2.py')).read().split("def idx_rs")[0])
S = json.load(open('../results/vs_summary.json')); M = json.load(open('../results/vs_members.json'))
G = [0, 10, 20, 30]
fig = plt.figure(figsize=(COL2, 2.3))
gs = fig.add_gridspec(1, 4, wspace=0.42, left=0.06, right=0.99, top=0.80, bottom=0.19)
ax = fig.add_subplot(gs[0, 0])
for i, c in enumerate(C):
    e = [np.load(f'vs/{c}_vs{g:02d}.npz')['angerr'] for g in G]
    ax.plot(G, [np.median(v) for v in e], '-o', color=COL[i], ms=2.8, lw=0.9, label=f'{c.upper()} median')
    ax.plot(G, [np.percentile(v, 95) for v in e], ':', color=COL[i], lw=0.9)
ax.set_yscale('log'); ax.set_ylim(0.05, 1000); ax.set_xticks(G); ax.set_xlabel('speed ramp per segment, $\\gamma$ (%)'); ax.set_ylabel('angle error, RMS (deg)')
ax.text(1, 300, 'dotted: 95th percentile', fontsize=5.2, color='0.35')
ax.legend(fontsize=5.2, loc='center left', handlelength=1.4)
ax.set_title('tacholess angle vs. reference', fontsize=6.6, pad=2); panel(ax, '(a)', x=-0.3, y=1.03)
LAB = [('angle', 'angle view, tacholess', COL[0], '-o'), ('oracle', 'angle view, reference angle', '0.5', ':s'), ('time', 'time view', COL[4], '--^'), ('ours', 'average of both views', COL[2], '-.d')]
for j, fr in enumerate(['1.0', '0.4']):
    ax = fig.add_subplot(gs[0, 1 + j])
    for k, lab, col, st in LAB:
        ax.plot(G, [S[f'{fr}|{g}|{k}']['mean'] for g in G], st, color=col, ms=3, lw=0.9, label=lab)
        if k in ('angle', 'time'):
            P = np.array([S[f'{fr}|{g}|{k}']['per'] for g in G]); off = -0.6 if k == 'angle' else 0.6
            ax.vlines(np.array(G) + off, P.min(1), P.max(1), color=col, lw=0.6, alpha=0.6)
    ax.set_xticks(G); ax.set_xlabel('speed ramp per segment, $\\gamma$ (%)'); ax.set_ylabel('mean RMSE (µm)')
    ax.set_ylim(6, 22) if fr == '1.0' else ax.set_ylim(5, 75)
    ax.set_title('full labels' if fr == '1.0' else 'first 40% of life labelled', fontsize=6.6, pad=2)
    ax.text(0.97, 0.04 if fr == '1.0' else 0.96, 'bars: range over C1, C4, C6', transform=ax.transAxes, ha='right', va='bottom' if fr == '1.0' else 'top', fontsize=5.0, color='0.4'); panel(ax, f'({"bc"[j]})', x=-0.3, y=1.03)
    if j == 0:
        h, l = ax.get_legend_handles_labels()
        fig.legend(h, l, ncol=4, fontsize=6, loc='upper left', bbox_to_anchor=(0.27, 1.01), columnspacing=1.2, handlelength=2.2)
ax = fig.add_subplot(gs[0, 3]); k = np.arange(1, 316); te = 'c6'
ax.plot(k, y(te), 'k-', lw=1.1, label='measured')
for v, lab, col, st in [('rs', 'angle view', COL[0], '-'), ('ts', 'time view', COL[4], '--')]:
    p = ciso(np.mean([M[f'0.4|20|{te}|{v}|{m}']['pred'] for m in ('none', 'cum')], 0)); ax.plot(k, p, st, color=col, lw=0.9, label=lab)
ax.set_xlim(1, 315); ax.set_ylim(0, 260); ax.set_xlabel('cut index'); ax.set_ylabel('mean flank wear (µm)')
ax.legend(fontsize=5.4, loc='upper left', handlelength=1.6)
for v, lab, col, st in [('rs', 'angle view', COL[0], '-'), ('ts', 'time view', COL[4], '--')]:
    p = ciso(np.mean([M[f'0.4|20|{te}|{v}|{m}']['pred'] for m in ('none', 'cum')], 0))
    RM = float(np.sqrt(((p - y(te)) ** 2).mean())); ax.text(0.97, 0.04 if v == 'ts' else 0.13, f'{lab}: RMSE {RM:.1f} µm', transform=ax.transAxes, ha='right', fontsize=5.2, color=col)
ax.set_title('C6, $\\gamma$ = 20%, 40% labelled', fontsize=6.6, pad=2); panel(ax, '(d)', x=-0.3, y=1.03)
fig.savefig('../figs/fig_vs.pdf'); fig.savefig('../figs/fig_vs.png', dpi=220)
