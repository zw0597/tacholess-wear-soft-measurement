"""Fig.: full-data cross-tool results of the ensemble, residuals and error structure."""
import numpy as np, json, glob
from figstyle import setup, panel, COL2, C
import matplotlib.pyplot as plt
setup()
T = ['c1', 'c4', 'c6']; y = {c: np.load(f'{c}_feat.npz')['wear'].mean(1) for c in T}
V2 = json.load(open('../results/v2_final.json')); A = json.load(open('../results/anal.json'))
M = {k: {o['te']: o for o in json.load(open(f'../results/m_{k}.json'))} for k in ['GBDT-p34', 'Ridge-stat']}
CR = {}
for f in sorted(glob.glob('../results/crcb_c*_s*.json')):
    d = json.load(open(f)); CR.setdefault(d['te'], []).append(np.array(d['pred']))
P = {'Ours': {t: np.array(V2[t]['pred']) for t in T}, 'Ridge': {t: np.array(M['Ridge-stat'][t]['pred']) for t in T},
     'GBDT': {t: np.array(M['GBDT-p34'][t]['pred']) for t in T}, 'CNN-ResNet-CBAM-BiGRU': {t: np.mean(CR[t], 0) for t in T}}
COLS = {'Ours': C[0], 'Ridge': C[2], 'GBDT': C[4], 'CNN-ResNet-CBAM-BiGRU': C[1]}
LS = {'Ours': '-', 'Ridge': '--', 'GBDT': ':', 'CNN-ResNet-CBAM-BiGRU': '-.'}
k = np.arange(1, 316)
fig = plt.figure(figsize=(COL2, 6.1))
gs = fig.add_gridspec(3, 3, height_ratios=[1.15, 0.8, 1.0], hspace=0.72, wspace=0.34, left=0.07, right=0.99, top=0.93, bottom=0.07)
for j, te in enumerate(T):
    ax = fig.add_subplot(gs[0, j]); p = P['Ours'][te]; q = V2[te]['q90']
    ax.fill_between(k, p - q, p + q, color=C[0], alpha=0.14, lw=0, label='ours, 90% cross-tool interval')
    ax.plot(k, y[te], 'k-', lw=1.2, label='measured')
    for m in ['Ridge', 'GBDT', 'CNN-ResNet-CBAM-BiGRU']: ax.plot(k, P[m][te], LS[m], color=COLS[m], lw=0.7, label=m)
    ax.plot(k, p, '-', color=C[0], lw=1.0, label='ours (ensemble)')
    ax.set_xlim(1, 315); ax.set_ylim(0, 290); ax.set_xlabel('cut index'); ax.set_ylabel('mean flank wear (µm)')
    ax.set_title(f'test tool {te.upper()}  (RMSE {V2[te]["rmse"]:.2f} µm, cov. {V2[te]["cov90"]:.2f})', fontsize=6.8, pad=2)
    panel(ax, f'({"abc"[j]})', x=-0.25, y=1.03)
    if j == 0:
        h, l = ax.get_legend_handles_labels(); o = [1, 5, 0, 2, 3, 4]
        ax.legend([h[i] for i in o], [l[i] for i in o], ncol=6, fontsize=5.8, loc='lower left', bbox_to_anchor=(0.0, 1.16), columnspacing=1.0, handlelength=1.8)
for j, te in enumerate(T):
    ax = fig.add_subplot(gs[1, j])
    for a, b in [(1, 50), (251, 315)]: ax.axvspan(a, b, color='0.93', lw=0, zorder=0)
    ax.axhline(0, color='k', lw=0.5)
    for m in ['CNN-ResNet-CBAM-BiGRU', 'GBDT', 'Ridge', 'Ours']: ax.plot(k, P[m][te] - y[te], LS[m], color=COLS[m], lw=0.7 if m != 'Ours' else 0.9)
    ax.set_xlim(1, 315); ax.set_ylim(-60, 60); ax.set_xlabel('cut index'); ax.set_ylabel('residual (µm)')
    ax.set_title(f'{te.upper()}: prediction − measurement', fontsize=6.8, pad=2)
    panel(ax, f'({"def"[j]})', x=-0.25, y=1.03)
    if (P['CNN-ResNet-CBAM-BiGRU'][te] - y[te]).min() < -60:
        ax.text(312, 57, 'deep-model residual\nfalls below −60 µm', fontsize=5.3, color=C[1], ha='right', va='top')
# (g) stage-wise RMSE, mean over tools
ax = fig.add_subplot(gs[2, 0]); S = ['1-50', '51-250', '251-315']; x = np.arange(3); w = 0.2
for i, m in enumerate(P):
    v = [np.mean([A['stage'][m][t][s] for t in T]) for s in S]
    ax.bar(x + (i - 1.5) * w, v, w, color=COLS[m], label=m)
ax.set_xticks(x); ax.set_xticklabels(['cuts 1–50', 'cuts 51–250', 'cuts 251–315']); ax.set_ylabel('RMSE (µm)'); ax.set_ylim(0, 55)
ax.set_title('error by life stage (mean of tools)', fontsize=6.8, pad=2); panel(ax, '(g)', x=-0.25, y=1.03)
ax.legend(ncol=2, fontsize=5.5, loc='upper left', handlelength=1.2, columnspacing=0.8)
# (h) RMSE vs true wear level
ax = fig.add_subplot(gs[2, 1]); e = A['wbin']['edges']; xc = np.arange(len(e) - 1)
for m in P: ax.plot(xc, [z[0] for z in A['wbin'][m]], LS[m] + 'o', color=COLS[m], ms=2.6, lw=0.9)
ax.set_xticks(xc); ax.set_xticklabels([f'{a}–{b}' if b < 250 else f'≥{a}' for a, b in zip(e[:-1], e[1:])], fontsize=6.0)
ax.set_xlabel('measured wear (µm)'); ax.set_ylabel('RMSE (µm)'); ax.set_yscale('log'); ax.set_ylim(5, 100)
ax.set_yticks([5, 10, 20, 50, 100]); ax.set_yticklabels(['5', '10', '20', '50', '100'])
n = [z[1] for z in A['wbin']['Ours']]
for xi, ni in zip(xc, n): ax.text(xi, 5.6, f'n={ni}', fontsize=5.0, ha='center', color='0.35')
ax.set_title('error by wear level (pooled)', fontsize=6.8, pad=2); panel(ax, '(h)', x=-0.25, y=1.03)
# (i) members vs ensemble
ax = fig.add_subplot(gs[2, 2]); mem = ['rs-none', 'rs-cum', 'ts-none', 'ts-cum']; w = 0.15
lab = {'rs-none': 'angle, no work', 'rs-cum': 'angle + work', 'ts-none': 'time, no work', 'ts-cum': 'time + work'}
for i, mm in enumerate(mem): ax.bar(x + (i - 2) * w, [A['members'][t][mm] for t in T], w, color=['#9fb7d0', '#5d86ad', '#d8b49a', '#b0784f'][i], label=lab[mm])
ax.bar(x + 2 * w, [V2[t]['rmse'] for t in T], w, color=C[0], label='ensemble')
ax.set_xticks(x); ax.set_xticklabels([t.upper() for t in T]); ax.set_ylabel('RMSE (µm)'); ax.set_ylim(0, 29)
ax.legend(ncol=2, fontsize=5.3, loc='upper right', handlelength=1.0, columnspacing=0.6)
ax.set_title('pipelines and their average', fontsize=6.8, pad=2); panel(ax, '(i)', x=-0.25, y=1.03)
fig.savefig('../figs/fig_wear.pdf'); fig.savefig('../figs/fig_wear.png', dpi=200)
