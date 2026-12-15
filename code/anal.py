"""Error analysis, inner-vs-test reliability and cost. Output: res/anal.json"""
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__))
import numpy as np, json, glob, time, sys
exec(open(_os.path.join(_HERE, 'exp_v2.py')).read().split("if __name__")[0])
T3 = C; V2 = json.load(open('../results/v2_final.json')); FR = json.load(open('../results/v2_frac.json'))
M = {k: {o['te']: o for o in json.load(open(f'../results/m_{k}.json'))} for k in ['Ridge-stat', 'GBDT-p34', 'Ours-RS', 'Ours-TS', 'PLS-stat',
     'abl-noRef', 'abl-noIso', 'abl-ridge', 'abl-RSonly', 'abl-statonly']}
CR = {}
for f in sorted(glob.glob('../results/crcb_c*_s*.json')):
    d = json.load(open(f)); CR.setdefault(d['te'], []).append(np.array(d['pred']))
P = {'Ours': {t: np.array(V2[t]['pred']) for t in T3},
     'Ridge': {t: np.array(M['Ridge-stat'][t]['pred']) for t in T3},
     'GBDT': {t: np.array(M['GBDT-p34'][t]['pred']) for t in T3},
     'CNN-ResNet-CBAM-BiGRU': {t: np.mean(CR[t], 0) for t in T3}}
out = {}
# 1) stage-wise RMSE (cut index convention: initial 1-50, steady 51-250, accelerated 251-315)
ST = [('1-50', slice(0, 50)), ('51-250', slice(50, 250)), ('251-315', slice(250, 315))]
out['stage'] = {m: {t: {s: rm(P[m][t][sl], y(t)[sl]) for s, sl in ST} for t in T3} for m in P}
out['stage_bias'] = {m: {t: {s: float((P[m][t][sl] - y(t)[sl]).mean()) for s, sl in ST} for t in T3} for m in P}
# 2) error vs true wear level (pooled over tools)
edges = [0, 60, 90, 120, 150, 250]
out['wbin'] = {'edges': edges}
for m in P:
    e = np.concatenate([P[m][t] - y(t) for t in T3]); w = np.concatenate([y(t) for t in T3])
    out['wbin'][m] = [[float(np.sqrt((e[(w >= a) & (w < b)] ** 2).mean())), int(((w >= a) & (w < b)).sum())] for a, b in zip(edges[:-1], edges[1:])]
# 3) inner vs test for every configuration we have an inner score for
E_ = json.load(open('../results/ensemble.json')); pts = []
for t in T3:
    for k, (inn, te) in E_[t]['singles'].items(): pts.append(('pipeline ' + k, t, inn, te))
    for Mm, inn, te in E_[t]['all_M']: pts.append((f'ensemble M={Mm}', t, inn, te))
for k in ['Ridge-stat', 'GBDT-p34', 'PLS-stat', 'abl-noRef', 'abl-noIso', 'abl-ridge', 'abl-RSonly', 'abl-statonly']:
    for t in T3: pts.append((k, t, M[k][t]['inner'], M[k][t]['rmse']))
out['inner_test'] = pts
a = np.array([[p[2], p[3]] for p in pts])
from scipy.stats import spearmanr, pearsonr
out['inner_test_corr'] = dict(spearman=float(spearmanr(a[:, 0], a[:, 1])[0]), pearson=float(pearsonr(a[:, 0], a[:, 1])[0]), n=len(a))
# 4) member predictions vs ensemble
out['members'] = {t: {'rs-none rs-cum ts-none ts-cum'.split()[i]: rm(np.array(V2[t]['members'][i]), y(t)) for i in range(4)} for t in T3}
out['members_corr'] = {t: np.corrcoef([np.array(V2[t]['members'][i]) - y(t) for i in range(4)]).round(3).tolist() for t in T3}
# 5) cost: parameter count, training time (CPU, single thread), inference latency per cut
cost = {}
te, tr = 'c6', ['c1', 'c4']; chs = CH['all']
t0 = time.time(); _ = ours(tr, te, chs, 1.0); cost['ours_train_s'] = time.time() - t0
cfgs = V2[te]['cfgs']; npar = 0; lat = 0
for v, m, g, _s in cfgs:
    g = eval(g); X = feat(tr[0], v, g[0], m, chs); npar += X.shape[1] + 1
    Xt = np.concatenate([feat(c, v, g[0], m, chs) for c in tr]); yt = np.concatenate([y(c) for c in tr])
    mdl = PLSRegression(n_components=g[1], scale=False).fit(Xt, yt); x1 = X[:1]
    t1 = time.perf_counter(); [mdl.predict(x1) for _ in range(200)]; lat += (time.perf_counter() - t1) / 200
cost['ours_params'] = npar; cost['ours_latency_ms'] = lat * 1e3
t0 = time.time(); _ = baseline(tr, te, chs, 1.0, 'gbdt'); cost['gbdt_train_s'] = time.time() - t0
Fp = lambda c: np.where(np.abs(E[c]['p34'].astype('f8')) > 1e3, np.sign(E[c]['p34']) * np.log1p(np.abs(E[c]['p34'].astype('f8'))), E[c]['p34'].astype('f8'))
g = HGB(max_iter=300, learning_rate=0.05, random_state=0).fit(np.concatenate([Fp(c) for c in tr]), np.concatenate([y(c) for c in tr]))
cost['gbdt_params'] = int(sum(len(p.nodes) for pr in g._predictors for p in pr) * 2)  # split feature/threshold or leaf value per node
x1 = Fp(te)[:1]; t1 = time.perf_counter(); [g.predict(x1) for _ in range(200)]; cost['gbdt_latency_ms'] = (time.perf_counter() - t1) / 200 * 1e3
t0 = time.time(); _ = baseline(tr, te, chs, 1.0, 'ridge'); cost['ridge_train_s'] = time.time() - t0
cost['ridge_params'] = len(idx_stat(chs)) + 1
import os; os.environ['OMP_NUM_THREADS'] = '1'; sys.argv = ['x']
src = open(_os.path.join(_HERE, 'crcb.py')).read().split("def run(")[0]; ns = {}; exec(src, ns)
net = ns['CRCB'](np.random.default_rng(0)); cost['deep_params'] = int(sum(p.data.size for p in net.params())); net.set_train(False)
xx = np.random.default_rng(0).standard_normal((1, 7, 34)).astype('f4')
t1 = time.perf_counter(); [net(xx) for _ in range(20)]; cost['deep_latency_ms'] = (time.perf_counter() - t1) / 20 * 1e3
cost['deep_train_s'] = float(np.mean([json.load(open(f))['time'] for f in glob.glob('../results/crcb_c*_s*.json')]))
out['cost'] = cost
json.dump(out, open('../results/anal.json', 'w'), indent=1)
print(json.dumps({k: out[k] for k in ['stage', 'members', 'inner_test_corr', 'cost']}, indent=0)[:4000]); print(out['wbin'])
