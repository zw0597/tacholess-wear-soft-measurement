import numpy as np, json
from figstyle import setup, panel, COL2, C, title
import matplotlib.pyplot as plt
setup()
F = np.load('figdata.npz'); S = json.load(open('../results/tacholess_sim.json'))
FS = 50000
fig = plt.figure(figsize=(COL2, 3.75))
gs = fig.add_gridspec(2, 3, hspace=0.85, wspace=0.42, left=0.07, right=0.985, top=0.92, bottom=0.11)
# (a) raw force and tooth band
ax = fig.add_subplot(gs[0, 0]); t = np.arange(len(F['fx'])) / FS * 1000
ax.plot(t, F['fx'], color='0.65', lw=0.5, label='$F_x$, raw')
ax.plot(t, F['tb'] * 4, color=C[0], lw=0.8, label='tooth band ($Zf_0\\pm90$ Hz) ×4')
ax.set_xlim(0, 30); ax.set_ylim(-32, 48); ax.set_xlabel('time (ms)'); ax.set_ylabel('force (N)')
ax.legend(loc='upper left', fontsize=5.6, ncol=1, handlelength=1.4, borderaxespad=0.1)
title(ax, 'C1, cut 150: force and tooth band'); panel(ax, '(a)', x=-0.30, y=1.04)
# (b) instantaneous speed
ax = fig.add_subplot(gs[0, 1]); ti = np.arange(len(F['inst'])) * 25 / FS
m = (ti > 0.04) & (ti < ti[-1] - 0.04); v = F['inst'][m]
ax.plot(ti[m], v, color=C[0], lw=0.6, label='tacholess estimate')
ax.axhline(10400, color='0.35', ls='--', lw=0.6, label='nominal 10 400 rpm')
ax.axhline(v.mean(), color=C[1], ls=':', lw=0.8, label=f'mean {v.mean():.0f} rpm')
ax.set_ylim(10370, 10480); ax.legend(loc='upper left', fontsize=5.4, ncol=1, borderaxespad=0.1, handlelength=1.4)
ax.text(0.98, 0.05, f'std {v.std():.1f} rpm', transform=ax.transAxes, ha='right', fontsize=5.6, color='0.3')
ax.set_xlabel('time (s)'); ax.set_ylabel('instantaneous speed (rpm)'); title(ax, 'speed from tooth phase'); panel(ax, '(b)', x=-0.30, y=1.04)
# (c) order spectrum with inset
ax = fig.add_subplot(gs[0, 2])
ax.semilogy(F['ords'], F['sts'], color=C[1], lw=0.55, label='fixed-time grid')
ax.semilogy(F['ords'], F['srs'], color=C[0], lw=0.55, label='tacholess angle grid')
for o in (3, 6, 9, 12): ax.axvline(o, color='0.5', lw=0.4, ls=':', zorder=0)
ax.set_xlim(0, 12.5); ax.set_ylim(1e-4, 5e3); ax.set_xlabel('order'); ax.set_ylabel('amplitude of $F_x$ (N)')
ax.legend(loc='upper center', fontsize=5.4, borderaxespad=0.1, handlelength=1.4, ncol=2, columnspacing=0.8)
title(ax, 'order spectrum, cut 150 (dotted: tooth orders)'); panel(ax, '(c)', x=-0.30, y=1.04)
# (d) mean speed per cut, all six tools
ax = fig.add_subplot(gs[1, 0:2]); lo, hi = 10412, 10434; OUT = []
for j, c in enumerate(['c1', 'c2', 'c3', 'c4', 'c5', 'c6']):
    sp = np.load(f'{c}_feat.npz')['spd'][:, 0]; k = np.arange(1, 316)
    ax.plot(k, sp, lw=0.7, color=C[j], label=c.upper() + (' (labelled)' if c in ('c1', 'c4', 'c6') else ''))
    out = [(int(i) + 1, sp[i]) for i in np.where((sp < lo) | (sp > hi))[0]]
    OUT.extend([(c.upper(), i, v) for i, v in out])
allsp = np.concatenate([np.load(f'{c}_feat.npz')['spd'][:, 0] for c in ['c1', 'c2', 'c3', 'c4', 'c5', 'c6']])
med = np.median(allsp); ax.axhline(med, color='k', lw=0.5, ls='--')
ax.text(0.99, 0.93, f'dashed: median {med:.0f} rpm, {(med / 10400 - 1) * 100:+.2f}% from nominal', transform=ax.transAxes, fontsize=5.6, ha='right', va='top', color='0.2')
from collections import defaultdict
dd = defaultdict(list)
for a_, i_, v_ in OUT: dd[a_].append(str(i_))
ax.text(0.99, 0.04, 'off-scale (force transients): ' + '; '.join(f"{k} cut{'s' if len(v) > 1 else ''} {', '.join(v)}" for k, v in dd.items()), transform=ax.transAxes, fontsize=5.4, ha='right', va='bottom', color='0.3')
ax.set_ylim(lo, hi); ax.set_xlim(-3, 318); ax.set_xlabel('cut index'); ax.set_ylabel('mean estimated speed (rpm)')
ax.legend(ncol=6, fontsize=5.6, loc='lower center', bbox_to_anchor=(0.5, 1.0), columnspacing=0.9, handlelength=1.4)
panel(ax, '(d)', x=-0.075, y=1.06)
# (e) simulator errors vs ramp amplitude
ax = fig.add_subplot(gs[1, 2]); K = sorted(S, key=float); g = [float(k) for k in K]
ax.plot(g, [S[k]['angle_rms_deg'] for k in K], '-o', ms=2.5, color=C[0], label='angle, RMS')
ax.plot(g, [S[k]['angle_p95_deg'] for k in K], '--s', ms=2.5, color=C[0], label='angle, 95th pct.')
ax2 = ax.twinx(); ax2.plot(g, [S[k]['speed_rms_rpm'] for k in K], '-^', ms=2.5, color=C[1], label='speed, RMS (right)')
ax2.grid(False)
ax.set_xlabel('speed-ramp amplitude $\\gamma_{\\max}$'); ax.set_ylabel('angle error (deg)'); ax2.set_ylabel('speed error (rpm)', color=C[1])
ax.set_ylim(0, 3); ax2.set_ylim(0, 6); ax2.spines['right'].set_visible(True); ax2.tick_params(axis='y', colors=C[1])
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, fontsize=5.4, loc='upper left', borderaxespad=0.1)
title(ax, 'spinning simulator, 720 rpm'); panel(ax, '(e)', x=-0.30, y=1.04)
fig.savefig('../figs/fig_meas.pdf'); fig.savefig('../figs/fig_meas.png', dpi=200)
