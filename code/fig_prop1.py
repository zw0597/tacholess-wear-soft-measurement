"""Fig.: check of Proposition 1. (a) Monte Carlo at PHM 2010 conditions; (b) Ottawa records, predicted vs measured jitter."""
import json, numpy as np
from figstyle import setup, panel, COL1, C
import matplotlib.pyplot as plt
setup()
R = json.load(open('../external/res_prop1.json'))
fig, axs = plt.subplots(1, 2, figsize=(COL1, 1.75), gridspec_kw=dict(wspace=0.55, left=0.13, right=0.98, top=0.86, bottom=0.24))
ax = axs[0]; mc = R['mc']; s = np.array([m['snr_db'] for m in mc]); p = np.array([m['pred_deg'] for m in mc]); o = np.array([m['obs_deg'] for m in mc])
lo = min(R['phm'][c]['snr_db_p5'] for c in R['phm']); hi = max(R['phm'][c]['snr_db_median'] for c in R['phm'])
ax.axvspan(lo, hi, color=C[0], alpha=0.12, lw=0); ax.text((lo + hi) / 2, 0.13, 'PHM\n2010', ha='center', va='bottom', fontsize=5.2, color=C[0])
ax.semilogy(s, p, '-', color='k', lw=0.8, label='Prop. 1'); ax.semilogy(s, o, 'o', color=C[1], ms=3, mfc='white', mew=0.8, label='Monte Carlo')
ax.set_xlabel('in-band SNR (dB)'); ax.set_ylabel(r'$\sigma_\theta$ (deg)'); ax.set_ylim(0.1, 100); ax.legend(loc='upper right', fontsize=5.2, handlelength=1.4, borderaxespad=0.1)
ax.grid(True, axis='both', which='major'); panel(ax, '(a)', x=-0.36, y=1.03)
ax = axs[1]; ot = R['ottawa']; p = np.array([x['pred_jitter_deg'] for x in ot]); o = np.array([x['obs_jitter_deg'] for x in ot])
ax.loglog(p, o, 'o', color=C[0], ms=3, mfc='white', mew=0.8); v = np.array([0.5, 20])
ax.loglog(v, v, '-', color='k', lw=0.6); ax.loglog(v, np.median(o / p) * v, '--', color=C[1], lw=0.7)
ax.text(8, 5.2, '1:1', fontsize=5.2); ax.text(12, 1.6, r'dashed: $\times$%.1f' % np.median(o / p) + '\n(median ratio)', fontsize=5.0, color=C[1], ha='right')
for x, y_, r in zip(p, o, [q['record'] for q in ot]):
    if r == 'H-D-3': ax.annotate('D-3', (x, y_), xytext=(-12, 2), textcoords='offset points', fontsize=5.0)
ax.set_xlim(0.5, 20); ax.set_ylim(0.5, 20); ax.set_xlabel('predicted jitter (deg)'); ax.set_ylabel('measured jitter (deg)')
ax.grid(True, axis='both', which='major'); panel(ax, '(b)', x=-0.40, y=1.03)
fig.savefig('../figs/fig_prop1.pdf'); fig.savefig('../figs/fig_prop1.png', dpi=300)
