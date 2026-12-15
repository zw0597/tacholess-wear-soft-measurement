"""Fig.: tacholess angle on measured variable-speed data (Ottawa bearing rig, encoder ground truth)."""
import numpy as np, json
from figstyle import setup, panel, COL2, C
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
setup()
R = {r['file']: r for r in json.load(open('../external/ott_res.json'))}
fig = plt.figure(figsize=(COL2, 2.25))
gs = fig.add_gridspec(1, 4, width_ratios=[1.2, 1.2, 1.1, 1.1], wspace=0.78, left=0.055, right=0.995, top=0.84, bottom=0.2)
prof = {'A': 'increasing', 'B': 'decreasing', 'C': 'incr.–decr.', 'D': 'decr.–incr.'}
ax = fig.add_subplot(gs[0, 0])
for i, p in enumerate('ABCD'):
    tr = R[f'H-{p}-1.mat']['trace']; t = np.array(tr['t'])
    ax.plot(t, tr['enc'], '-', color=C[i], lw=1.6, alpha=0.35)
    ax.plot(t, tr['est'], '--', color=C[i], lw=0.7, label=f'{p}: {prof[p]}')
ax.set_xlabel('time (s)'); ax.set_ylabel('shaft speed (rpm)'); ax.set_xlim(0, 10); ax.set_ylim(600, 1900)
ax.legend(fontsize=5.2, loc='upper left', ncol=2, handlelength=1.4, columnspacing=0.7)
ax.text(9.8, 640, 'thick: encoder; dashed: tacholess', fontsize=5.2, ha='right', va='bottom', color='0.3')
ax.set_title('speed, trial 1 of each profile', fontsize=6.6, pad=2); panel(ax, '(a)', x=-0.27, y=1.03)
ax = fig.add_subplot(gs[0, 1])
for i, p in enumerate('ABCD'):
    tr = R[f'H-{p}-1.mat']['trace']; ax.plot(tr['t'], tr['angerr'], '-', color=C[i], lw=0.6)
ax.axhline(0, color='k', lw=0.4); ax.set_xlim(0, 10); ax.set_ylim(-80, 95)
ax.text(0.03, 0.97, 'RMS: ' + ', '.join(f"{p} {R[f'H-{p}-1.mat']['ang_rms_global_deg']:.0f}°" for p in 'ABCD'), transform=ax.transAxes, fontsize=5.2, va='top', color='0.25')
ax.text(0.97, 0.03, 'slow, speed-dependent phase\nof the structural path', transform=ax.transAxes, fontsize=5.0, ha='right', va='bottom', color='0.4')
ax.set_xlabel('time (s)'); ax.set_ylabel('angle error (deg)')
ax.set_title('angle error after offset removal', fontsize=6.6, pad=2); panel(ax, '(b)', x=-0.27, y=1.03)
ax = fig.add_subplot(gs[0, 2]); F = sorted(R)
rel = [100 * R[f]['rpm_rel_rms'] for f in F]; x = np.arange(len(F))
ax.bar(x, rel, 0.7, color=[C[{'A': 0, 'B': 1, 'C': 2, 'D': 3}[f[2]]] for f in F])
ax.set_xticks(x); ax.set_xticklabels([f[2:5] for f in F], rotation=90, fontsize=5.2); ax.set_ylabel('speed error, RMS (%)'); ax.set_ylim(0, 4.2)
ax.axhline(np.median(rel), color='k', ls=':', lw=0.6); ax.text(-0.4, 4.15, f'dotted: median {np.median(rel):.2f}%', fontsize=5.2, ha='left', va='top')
a2 = ax.twinx(); jit = [R[f]['jitter_rms_deg'] for f in F]; a2.plot(x, jit, 'kD', ms=2.2, mfc='white', mew=0.6); a2.grid(False)
a2.set_ylim(0, 8.4); a2.spines['right'].set_visible(True); a2.set_ylabel('jitter > 1 Hz, RMS (deg)', fontsize=6.2); a2.tick_params(labelsize=6)
ax.legend([Line2D([], [], color='0.5', lw=4), Line2D([], [], color='k', marker='D', ls='', ms=2.2, mfc='white', mew=0.6)], ['speed (left)', 'jitter (right)'], fontsize=5.0, loc='upper left', bbox_to_anchor=(0.0, 0.9), handlelength=1.0)
ax.set_title('errors per record (12 healthy)', fontsize=6.6, pad=2); panel(ax, '(c)', x=-0.32, y=1.03)
ax = fig.add_subplot(gs[0, 3]); o = R[F[0]]['orders']; xo = np.arange(len(o)); w = 0.36
T = np.array([R[f]['amp_ratio_tacholess'] for f in F]); Fx = np.array([R[f]['amp_ratio_fixedtime'] for f in F])
for j, (A, col, lab) in enumerate([(T, C[0], 'tacholess angle'), (Fx, C[4], 'fixed time')]):
    med = np.median(A, 0); lo, hi = np.percentile(A, 25, 0), np.percentile(A, 75, 0)
    ax.bar(xo + (j - 0.5) * w, med, w, color=col, label=lab, yerr=[med - lo, hi - med], error_kw=dict(lw=0.5, capsize=1.2))
ax.axhline(1, color='k', lw=0.5, ls=':'); ax.set_xticks(xo); ax.set_xticklabels([str(k) for k in o]); ax.set_xlabel('order')
ax.set_ylabel('amplitude / encoder-based'); ax.set_ylim(0, 1.7); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]); ax.legend(fontsize=5.4, loc='upper right', ncol=2, handlelength=1.0, columnspacing=0.6)
ax.set_title('order-line amplitude retained', fontsize=6.6, pad=2); panel(ax, '(d)', x=-0.3, y=1.03)
fig.savefig('../figs/fig_real.pdf'); fig.savefig('../figs/fig_real.png', dpi=220)
