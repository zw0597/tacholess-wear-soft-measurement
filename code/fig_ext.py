"""Fig.: external validation on the NASA milling data (design frozen from PHM 2010)."""
import numpy as np, json, sys
from scipy.stats import spearmanr
from figstyle import setup, panel, COL2, C, title
import matplotlib.pyplot as plt
setup()
sys.argv = ['x']; exec(open('../external/nasa_mill.py').read().split("OUTF =")[0])
RES = json.load(open('../external/res_nasa.json')); S = json.load(open('../external/res_nasa_summary.json'))
for _f in ('0.4', '0.6', '0.8', '1.0'):
    for _k, _v in json.load(open(f'../external/res_nasa_crcb_s0_f{_f}.json')).items(): RES[_k]['crcb'] = _v
F = ['0.4', '0.6', '0.8', '1.0']
M = [('ours', 'Ours', C[0], '-o'), ('ridge', 'Ridge', C[2], '--s'), ('gbdt', 'GBDT', C[4], ':^'), ('crcb', 'CNN-ResNet-CBAM-BiGRU', C[1], '--v'), ('time', 'cutting time only', '0.45', '-.d')]
fig = plt.figure(figsize=(COL2, 4.3))
gs = fig.add_gridspec(2, 3, wspace=0.45, hspace=0.62, left=0.07, right=0.985, top=0.88, bottom=0.09)
# (a) pooled RMSE
ax = fig.add_subplot(gs[0, 0]); x = [40, 60, 80, 100]
for k, lab, col, st in M: ax.plot(x, [S[f]['pooled'][k] for f in F], st, color=col, ms=3, lw=0.9, label=lab)
ax.set_xticks(x); ax.set_xlabel('training life used (%)'); ax.set_ylabel('pooled RMSE (µm)'); ax.set_ylim(100, 450)
title(ax, 'pooled, 144 VB readings'); panel(ax, '(a)', x=-0.3, y=1.04)
h, l = ax.get_legend_handles_labels()
fig.legend(h, l, ncol=5, fontsize=6, loc='upper center', bbox_to_anchor=(0.5, 1.0), columnspacing=1.2, handlelength=2.2)
# (b) wins and one-sided Wilcoxon p-values
ax = fig.add_subplot(gs[0, 1]); B = [('ridge', 'Ridge'), ('gbdt', 'GBDT'), ('crcb', 'CNN-ResNet-\nCBAM-BiGRU'), ('time', 'cutting\ntime only')]
W = np.array([[S[f]['wilcoxon'][b]['wins'] for f in F] for b, _ in B]); P = np.array([[S[f]['wilcoxon'][b]['p'] for f in F] for b, _ in B])
ax.imshow(W, cmap='Blues', vmin=4, vmax=15, aspect='auto'); ax.grid(False)
for i in range(len(B)):
    for j in range(4):
        ax.text(j, i, f'{W[i, j]}/15\n' + (f'$p$={P[i, j]:.3f}' if P[i, j] >= 0.001 else '$p$<0.001'), ha='center', va='center', fontsize=5.0,
                color='white' if W[i, j] >= 12 else 'k', fontweight='bold' if P[i, j] < 0.05 else 'normal')
ax.set_xticks(range(4)); ax.set_xticklabels(['40', '60', '80', '100']); ax.set_yticks(range(len(B))); ax.set_yticklabels([b[1] for b in B], fontsize=5.6)
ax.set_xlabel('training life used (%)'); ax.tick_params(length=0)
for s_ in ax.spines.values(): s_.set_visible(False)
title(ax, 'cases won by ours (bold: $p<0.05$)'); panel(ax, '(b)', x=-0.47, y=1.04)
# (c) gain over usage baseline vs extrapolation ratio
Xr, G = [], []
for f in F:
    for c in CASES:
        same = [d for d in CASES if d != c and np.allclose(DATA[d]['cond'][0], DATA[c]['cond'][0])]
        if not same: continue
        Xr.append(np.nanmax(DATA[c]['vb']) / max(np.nanmax(DATA[d]['vb'][:ntrain(d, float(f))]) for d in same))
        t_, o_ = RES[f'{c}|{f}']['time']['rmse'], RES[f'{c}|{f}']['ours']['rmse']; G.append(t_ / o_)
Xr, G = np.array(Xr), np.array(G); r = spearmanr(Xr, G)
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
ax = fig.add_subplot(gs[0, 2]); ax.axvspan(0.25, 1, color='0.93', zorder=0); ax.axhline(1, color='k', lw=0.5)
ax.scatter(Xr, G, s=9, facecolor='none', edgecolor=C[0], lw=0.7)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(0.25, 10); ax.set_ylim(0.08, 8)
for a_, tk in ((ax.xaxis, [0.3, 0.5, 1, 2, 5, 10]), (ax.yaxis, [0.1, 0.2, 0.5, 1, 2, 5])):
    a_.set_major_locator(FixedLocator(tk)); a_.set_major_formatter(FixedFormatter([f'{v:g}' for v in tk])); a_.set_minor_locator(NullLocator())
ax.set_xlabel('final VB / max. labelled VB (same condition)'); ax.set_ylabel('RMSE ratio, cutting time / ours')
ax.text(0.97, 0.04, f'Spearman $\\rho$={r[0]:.2f}, $p$={r[1]:.3f}\n$n$={len(Xr)} case–fraction pairs', transform=ax.transAxes, ha='right', fontsize=5.4)
ax.text(0.97, 0.96, 'grey: inside labelled range; above 1: ours better', transform=ax.transAxes, fontsize=5.0, ha='right', va='top', color='0.4')
title(ax, 'gain grows with extrapolation'); panel(ax, '(c)', x=-0.3, y=1.04)
# (d) per case vs ridge
ax = fig.add_subplot(gs[1, 0])
for f, mk, col in [('0.4', 'o', C[0]), ('1.0', 's', C[1])]:
    a = np.array(S[f]['per_case']['ridge']); b = np.array(S[f]['per_case']['ours'])
    ax.scatter(a, b, s=10, marker=mk, facecolor='none', edgecolor=col, lw=0.7, label=f'{int(float(f) * 100)}% labelled: ours lower in {(b < a).sum()}/15')
ax.plot([30, 1500], [30, 1500], 'k:', lw=0.6); ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(30, 1500); ax.set_ylim(30, 1500)
ax.set_xlabel('Ridge RMSE per case (µm)'); ax.set_ylabel('Ours RMSE per case (µm)'); ax.legend(fontsize=5.2, loc='upper left', handletextpad=0.2, borderaxespad=0.1)
ax.grid(True, which='major', axis='both')
title(ax, 'per case vs. ridge'); panel(ax, '(d)', x=-0.3, y=1.04)
# (e),(f) two cases
for j, cs in enumerate([11, 13]):
    ax = fig.add_subplot(gs[1, 1 + j]); d = DATA[cs]; k = np.arange(1, d['n'] + 1); r_ = RES[f'{cs}|0.4']
    same = [q for q in CASES if q != cs and np.allclose(DATA[q]['cond'][0], d['cond'][0])]
    top = max(np.nanmax(DATA[q]['vb'][:ntrain(q, 0.4)]) for q in same)
    ax.axhspan(0, top, color='0.93', zorder=0)
    m = np.isfinite(d['vb']); ax.plot(k[m], d['vb'][m], 'ko', ms=2.6, label='measured VB', zorder=5)
    for key, lab, col, st in M: ax.plot(k, r_[key]['pred'], st[:-1], color=col, lw=0.9 if key == 'ours' else 0.7, zorder=4 if key == 'ours' else 3)
    ax.set_xlabel('run'); ax.set_ylabel('flank wear VB (µm)'); ax.set_xlim(0.5, d['n'] + 0.5)
    ax.set_ylim(0, max(np.nanmax(d['vb']) * 1.3, 100))
    ax.text(0.03, 0.80 if j == 0 else 0.97, 'RMSE (µm)\n' + '\n'.join(f"{lab.split('-')[0] if key == 'crcb' else lab.replace('cutting time only', 'time')}: {r_[key]['rmse']:.0f}" for key, lab, col, st in M), transform=ax.transAxes, ha='left', va='top', fontsize=5.0, linespacing=1.2)
    c0 = d['cond'][0]; title(ax, f'case {cs}: {"steel" if c0[2] else "cast iron"}, DOC {c0[0]:g} mm, feed {c0[1]:g} mm/rev')
    if j == 0: ax.legend(fontsize=5.2, loc='upper left', handletextpad=0.2, borderaxespad=0.1)
    panel(ax, f'({"ef"[j]})', x=-0.3, y=1.04)
fig.savefig('../figs/fig_ext.pdf'); fig.savefig('../figs/fig_ext.png', dpi=220)
print(r, len(Xr))
