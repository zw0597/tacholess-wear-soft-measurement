"""Tables added in the revision, generated from the result files:
tab_cmp.tex (tacholess estimators on the Ottawa rig), supp_cmp_records.tex (per-record speed error),
supp_boot.tex (bootstrap intervals). Run from code/: python tables_rev.py <latex_dir>"""
import json, sys, os, numpy as np
L = sys.argv[1] if len(sys.argv) > 1 else '../tables'; os.makedirs(L, exist_ok=True)
J = json.load(open('../external/res_ott_compare.json')); C = json.load(open('../external/res_ott_cond_compare.json'))
O = json.load(open('../external/res_ott_cond.json')); H = sorted(J)
rows = [('prop', 'tach', 'Proposed (DP ridge + demodulation)'), ('peak', 'peak', 'Spectrogram peak, frame-wise'),
        ('mopa', 'mopa', 'Multi-order, frame-wise$^\\ddagger$'), ('bonn', 'bonn', 'Fixed-band demodulation~\\cite{bonnardot2005use}')]
out = []
f2 = lambda a: ' / '.join(f'{v:.2f}' for v in a)
for k, g, name in rows:
    e = np.array([J[r][k]['rpm_rel_rms'] for r in H]) * 100; lost = np.array([J[r][k]['lost_frac'] for r in H]) * 100
    amp = np.median([J[r][k]['amp'] for r in H], 0)
    out.append(f"{name} & {np.median(e):.2f} & {(e < 2).sum()}/{len(H)} & {lost.max():.1f} & {f2(amp)} & {100*C[g]['window']:.1f} / {100*C[g]['record']:.1f} & {C['contrast_inner'][g]:.1f}\\\\")
out.append('\\midrule')
amp = np.median([J[r]['time_est']['amp'] for r in H], 0)
out.append(f"Fixed time, tacholess mean speed & -- & -- & -- & {f2(amp)} & {100*C['time_est']['window']:.1f} / {100*C['time_est']['record']:.1f} & {C['contrast_inner']['time_est']:.1f}\\\\")
amp = np.median([J[r]['time_true']['amp'] for r in H], 0)
out.append(f"Fixed time, true mean speed$^*$ & -- & -- & -- & {f2(amp)} & {100*C['time']['window']:.1f} / {100*C['time']['record']:.1f} & {C['contrast_inner']['time']:.1f}\\\\")
out.append(f"Fixed time, nominal speed & -- & -- & -- & -- & {100*O['nom']['window']:.1f} / {100*O['nom']['record']:.1f} & {O['contrast']['I']['nom']:.1f}\\\\")
out.append(f"Encoder angle$^*$ & 0 & -- & -- & 1 / 1 / 1 & {100*C['enc']['window']:.1f} / {100*C['enc']['record']:.1f} & {C['contrast_inner']['enc']:.1f}\\\\")
out.append('\\bottomrule')
open(os.path.join(L, 'tab_cmp.tex'), 'w').write('\n'.join(out) + '\n')
# per-record speed error
rec = []
for r in H:
    rec.append(r + ' & ' + ' & '.join(f"{100*J[r][k]['rpm_rel_rms']:.2f} ({100*J[r][k]['lost_frac']:.1f})" for k, _, _ in rows) + '\\\\')
rec.append('\\bottomrule'); open(os.path.join(L, 'supp_cmp_records.tex'), 'w').write('\n'.join(rec) + '\n')
# bootstrap intervals
B = json.load(open('../results/uncertainty_stats.json')); b = []
nm = {'ridge': 'Ridge (statistics)', 'gbdt': 'GBDT', 'cut': 'Cut count only (fitted)', 'deep': 'CNN-ResNet-CBAM-BiGRU', 'time': 'Cutting time only', 'crcb': 'CNN-ResNet-CBAM-BiGRU'}
for m in ('ridge', 'gbdt', 'cut', 'deep'):
    cells = []
    for f in ('0.4', '0.6', '0.8', '1.0'):
        v = B['phm'].get(f'{m}|{float(f)}')
        cells.append('--' if v is None else f"{v['diff']:+.1f} [{v['lo']:+.1f}, {v['hi']:+.1f}]")
    b.append(f"{nm[m]} & " + ' & '.join(cells) + '\\\\')
b.append('\\midrule\\multicolumn{5}{@{}l}{\\emph{NASA: reduction of the pooled RMSE by the proposed method (\\%), case bootstrap}}\\\\')
for m in ('ridge', 'gbdt', 'crcb', 'time'):
    cells = [f"{100*B['nasa'][f'{m}|{f}']['reduction']:.0f} [{100*B['nasa'][f'{m}|{f}']['lo']:.0f}, {100*B['nasa'][f'{m}|{f}']['hi']:.0f}]" for f in ('0.4', '0.6', '0.8', '1.0')]
    b.append(f"{nm[m]} & " + ' & '.join(cells) + '\\\\')
b.append('\\bottomrule'); open(os.path.join(L, 'supp_boot.tex'), 'w').write('\n'.join(b) + '\n')
print(open(os.path.join(L, 'tab_cmp.tex')).read()); print(open(os.path.join(L, 'supp_boot.tex')).read())
