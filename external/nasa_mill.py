"""External validation on the NASA milling data set (Agogino & Goebel), design frozen from PHM 2010.
Leave-one-case-out over 15 cases, nested leave-one-case-out selection, reduced-data fractions.
Output: res_nasa.json"""
import numpy as np, scipy.io as sio, json, sys, warnings, os
from scipy.stats import skew, kurtosis
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from sklearn.isotonic import IsotonicRegression
warnings.filterwarnings('ignore')
MAT = os.environ.get('NASA_MILL_MAT', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'mill.mat'))
CH = ['smcAC', 'smcDC', 'vib_table', 'vib_spindle', 'AE_table', 'AE_spindle']
FS = 250.0

def run_features(x):
    """17 statistics of one channel over the steady part of the run (30-85% of the record)."""
    n = len(x); x = x[int(0.30 * n):int(0.85 * n)]
    a = np.abs(x); r = np.sqrt((x ** 2).mean())
    X = np.abs(np.fft.rfft(x - x.mean())) ** 2; f = np.fft.rfftfreq(len(x), 1 / FS); P = X.sum() + 1e-12
    bands = [X[(f >= lo) & (f < hi)].sum() / P for lo, hi in [(0, 10), (10, 30), (30, 60), (60, 126)]]
    return [x.mean(), x.std(), r, x.min(), x.max(), np.percentile(x, 5), np.percentile(x, 95), skew(x), kurtosis(x),
            x.max() - x.min(), x.max() / (r + 1e-12), np.abs(np.diff(x)).mean(), (f * X).sum() / P] + bands

def load():
    m = sio.loadmat(MAT)['mill'][0]; D = {}
    for r in m:
        c = int(r['case'][0, 0]); D.setdefault(c, []).append(r)
    out = {}
    for c, rs in D.items():
        rs = sorted(rs, key=lambda r: int(r['run'][0, 0]))
        rs = [r for r in rs if max(float(np.nanmax(np.abs(r[ch]))) for ch in CH) < 100]   # drop corrupted records (case 2, run 1)
        F = np.nan_to_num(np.array([sum([run_features(np.nan_to_num(r[ch].ravel().astype('f8'))) for ch in CH], []) for r in rs]))
        rms2 = np.array([[np.mean(np.nan_to_num(r[ch].ravel()).astype('f8')[int(.3 * len(r[ch])):int(.85 * len(r[ch]))] ** 2) for ch in CH] for r in rs])
        tm = np.array([float(r['time'][0, 0]) for r in rs]); dt = np.diff(np.concatenate([[0.0], tm]))
        dt = np.where(dt > 0, dt, np.median(dt[dt > 0]))
        E = (rms2 / rms2[:1].clip(1e-12)).sum(1) * dt       # energy proxy, per-channel normalised by run 1
        W = np.cumsum(E)
        vb = np.array([float(r['VB'][0, 0]) * 1000 if r['VB'].size and not np.isnan(r['VB'][0, 0]) else np.nan for r in rs])
        cond = np.array([[float(rs[0]['DOC'][0, 0]), float(rs[0]['feed'][0, 0]), float(rs[0]['material'][0, 0] == 2)]] * len(rs))
        out[c] = dict(F=F, W=W, t=tm, vb=vb, cond=cond, n=len(rs))
    return out

DATA = load(); CASES = [c for c in sorted(DATA) if np.isfinite(DATA[c]['vb']).sum() >= 3]

def ciso(p): return np.array([IsotonicRegression().fit(np.arange(i + 1), p[:i + 1]).predict([i])[0] for i in range(len(p))])
def rm(p, y): m = np.isfinite(y); return float(np.sqrt(((p[m] - y[m]) ** 2).mean()))
def ntrain(c, frac): return max(2, int(np.ceil(frac * DATA[c]['n'])))

def feat(c, mode, R):
    d = DATA[c]; F = d['F']; R = min(R, d['n'])
    X = F - F[:R].mean(0)                                  # self-referencing (label-free)
    X = np.hstack([X, d['cond']])
    if mode == 'cum': X = np.hstack([X, np.log1p(d['W'])[:, None], np.sqrt(d['W'])[:, None]])
    if mode == 'cum' and os.environ.get('USAGE') == '1': X = np.hstack([X, np.log1p(d['t'])[:, None], np.sqrt(d['t'])[:, None]])
    return X

def xy(cases, fn, frac):
    X, Y = [], []
    for c in cases:
        k = ntrain(c, frac); Xc = fn(c)[:k]; yc = DATA[c]['vb'][:k]; m = np.isfinite(yc); X.append(Xc[m]); Y.append(yc[m])
    return np.vstack(X), np.concatenate(Y)

def pls_fit_pred(tr, te, mode, g, frac):
    R, tf, h = g; fn = lambda c: feat(c, mode, R); X, Y = xy(tr, fn, frac)
    mu, sd = X.mean(0), X.std(0) + 1e-9; T = np.sqrt(np.clip(Y, 0, None)) if tf == 'sqrt' else Y; tm = T.mean()
    mdl = PLSRegression(n_components=min(h, X.shape[1], len(Y) - 1), scale=False).fit((X - mu) / sd, T - tm)
    p = mdl.predict((fn(te) - mu) / sd).ravel() + tm
    return np.clip(p, 0, None) ** 2 if tf == 'sqrt' else p

G = [(R, tf, h) for R in (1, 2, 3) for tf in ('id', 'sqrt') for h in (2, 3, 4, 6, 8)]
def inner(tr, fitpred, frac):
    """leave-one-case-out among the training cases; RMSE pooled over held-out labelled runs (full life)."""
    e = []
    for v in tr:
        p = ciso(fitpred([c for c in tr if c != v], v, frac)); y = DATA[v]['vb']; m = np.isfinite(y); e.append((p[m] - y[m]) ** 2)
    return float(np.sqrt(np.concatenate(e).mean()))

def ours(tr, te, frac):
    mem = {}
    for mode in ('none', 'cum'):
        sc = [(inner(tr, lambda a, b, f, g=g: pls_fit_pred(a, b, mode, g, f), frac), g) for g in G]
        s, g = min(sc, key=lambda z: z[0]); mem[mode] = (s, g, pls_fit_pred(tr, te, mode, g, frac))
    p = ciso(np.mean([mem[k][2] for k in mem], 0))
    return p, {k: dict(inner=v[0], cfg=str(v[1]), pred=ciso(v[2]).tolist()) for k, v in mem.items()}

def raw(c): d = DATA[c]; return np.hstack([d['F'], d['cond']])
def ridge(tr, te, frac):
    best = None
    for a in 10.0 ** np.arange(-2, 4.5, 0.5):
        def fp(A, B, f, a=a):
            X, Y = xy(A, raw, f); mu, sd = X.mean(0), X.std(0) + 1e-9
            return Ridge(alpha=a).fit((X - mu) / sd, Y).predict((raw(B) - mu) / sd)
        s = inner(tr, fp, frac)
        if best is None or s < best[0]: best = (s, fp)
    return best[1](tr, te, frac)
def gbdt(tr, te, frac):
    best = None
    for it in (100, 300):
        def fp(A, B, f, it=it):
            X, Y = xy(A, raw, f); return HGB(max_iter=it, learning_rate=0.05, min_samples_leaf=5, random_state=0).fit(X, Y).predict(raw(B))
        s = inner(tr, fp, frac)
        if best is None or s < best[0]: best = (s, fp)
    return best[1](tr, te, frac)
def timeonly(tr, te, frac):
    """cumulative cutting time and conditions only (no sensor information)"""
    fn = lambda c: np.hstack([np.c_[DATA[c]['t'], np.sqrt(DATA[c]['t']), np.log1p(DATA[c]['t'])], DATA[c]['cond']])
    best = None
    for a in 10.0 ** np.arange(-2, 4.5, 0.5):
        def fp(A, B, f, a=a):
            X, Y = xy(A, fn, f); mu, sd = X.mean(0), X.std(0) + 1e-9
            return Ridge(alpha=a).fit((X - mu) / sd, Y).predict((fn(B) - mu) / sd)
        s = inner(tr, fp, frac)
        if best is None or s < best[0]: best = (s, fp)
    return best[1](tr, te, frac)

OUTF = 'res_nasa_usage.json' if os.environ.get('USAGE') == '1' else 'res_nasa.json'
if __name__ == '__main__':
    fracs = [float(a) for a in sys.argv[1:]] or [0.4, 0.6, 0.8, 1.0]
    try: RES = json.load(open(OUTF))
    except Exception: RES = {}
    for frac in fracs:
        for te in CASES:
            if f'{te}|{frac}' in RES: continue
            tr = [c for c in CASES if c != te]; y = DATA[te]['vb']; out = {}
            p, mem = ours(tr, te, frac); out['ours'] = dict(pred=p.tolist(), members=mem)
            out['ridge'] = dict(pred=ridge(tr, te, frac).tolist()); out['gbdt'] = dict(pred=gbdt(tr, te, frac).tolist())
            out['time'] = dict(pred=timeonly(tr, te, frac).tolist())
            for k in out: out[k]['rmse'] = rm(np.array(out[k]['pred']), y)
            RES[f'{te}|{frac}'] = out
            print(frac, te, {k: round(v['rmse'], 1) for k, v in out.items()}, flush=True); json.dump(RES, open(OUTF, 'w'))
        json.dump(RES, open(OUTF, 'w'))
        for k in ['ours', 'ridge', 'gbdt', 'time']:
            print('  mean', frac, k, round(np.mean([RES[f'{c}|{frac}'][k]['rmse'] for c in CASES]), 2))
