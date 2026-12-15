"""Fig.: condition information under measured speed variation (Ottawa rig, 59 records)."""
import numpy as np, json
from figstyle import setup, panel, COL1, C
import matplotlib.pyplot as plt
setup()
D = np.load('../external/ott_cond.npz'); R = json.load(open('../external/res_ott_cond.json'))
recs = sorted({k.split('|')[0] for k in D.files}); OB = np.arange(0.5, 12.0 + 1e-9, 0.1)
fig = plt.figure(figsize=(COL1, 2.25)); gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], wspace=0.5, left=0.12, right=0.98, top=0.74, bottom=0.2)
ax = fig.add_subplot(gs[0, 0])
for g, lab, col, st in [('tach', 'tacholess angle', C[0], '-'), ('time', 'fixed time, true mean speed', C[4], '--'), ('nom', 'fixed time, nominal speed', '0.5', ':')]:
    E = np.mean([np.log(D[f'{r}|{g}']).mean(0) for r in recs if r[0] == 'I'], 0); ax.plot(OB, E - np.median(E), st, color=col, lw=0.8, label=lab)
ax.axvline(5.4, color='k', lw=0.4, ls=(0, (2, 2))); ax.text(5.2, 2.85, 'inner-race\nfault order', fontsize=5.0, va='top', ha='right')
ax.set_xlim(0.5, 12); ax.set_ylim(-1, 3); ax.set_xlabel('envelope order'); ax.set_ylabel('ln(amplitude / spectral median)')
h, l = ax.get_legend_handles_labels(); fig.legend(h, l, fontsize=5.2, loc='upper left', bbox_to_anchor=(0.0, 1.0), ncol=2, handlelength=1.8, columnspacing=0.8)
ax.set_title('inner-race records (12)', fontsize=6.4, pad=2); panel(ax, '(a)', x=-0.28, y=1.03)
ax = fig.add_subplot(gs[0, 1]); G = [('nom', 'nom.\nspeed', '0.6'), ('time', 'true\nspeed', C[4]), ('tach', 'tach-\nless', C[0]), ('enc', 'enc-\noder', C[2])]
x = np.arange(4); w = 0.38
ax.bar(x - w / 2, [100 * R[g]['window'] for g, _, _ in G], w, color=[c for _, _, c in G], label='2-s windows')
ax.bar(x + w / 2, [100 * R[g]['record'] for g, _, _ in G], w, color=[c for _, _, c in G], alpha=0.5, hatch='///', label='records (vote)')
ax.set_xticks(x); ax.set_xticklabels([l for _, l, _ in G], fontsize=5.0); ax.set_ylim(0, 132); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_ylabel('accuracy, unseen profile (%)')
for i, (g, _, col) in enumerate(G):
    pr = [100 * R[g]['per'][p]['record'] for p in 'ABCD']
    ax.plot(np.full(4, x[i] + w / 2) + np.linspace(-0.08, 0.08, 4), pr, 'k.', ms=2.2, zorder=5)
    ax.text(x[i] - w / 2, 4, f"{100 * R[g]['window']:.0f}", ha='center', fontsize=4.6, color='white')
    ax.text(x[i] + w / 2, 4, f"{100 * R[g]['record']:.0f}", ha='center', fontsize=4.6, color='k', bbox=dict(fc='white', ec='none', pad=0.3))
ax.legend(fontsize=4.9, loc='upper left', ncol=2, handlelength=1.0, columnspacing=0.5, borderaxespad=0.2)
ax.set_title('five conditions (dots: per profile)', fontsize=6.0, pad=2); panel(ax, '(b)', x=-0.36, y=1.03)
fig.savefig('../figs/fig_cond.pdf'); fig.savefig('../figs/fig_cond.png', dpi=250)
