import os, sys, glob, numpy as np, pandas as pd
FS, RPM, NREV = 50000, 10400, 64
SEG = int(round(NREV * FS * 60 / RPM)); ENV = 1000
edges = np.unique(np.round(np.geomspace(50, 25000, 17)).astype(int))
def stats(x):
    m = x.mean(0); s = x.std(0) + 1e-12; z = (x - m) / s
    f = [m, s, np.sqrt((x**2).mean(0)), np.abs(x).max(0), (z**3).mean(0), (z**4).mean(0), x.max(0) - x.min(0), np.abs(x).max(0) / np.sqrt((x**2).mean(0))]
    X = np.abs(np.fft.rfft(x - m, axis=0))**2; fr = np.fft.rfftfreq(len(x), 1 / FS)
    f += [np.log(X[(fr >= a) & (fr < b)].sum(0) + 1e-12) for a, b in zip(edges[:-1], edges[1:])]
    return np.concatenate(f).astype(np.float32)
root = '../data/phm2010'; name = sys.argv[1]
files = sorted(glob.glob(f'{root}/{name}/**/c_{name[1:]}_*.csv', recursive=True))
seg, env, feat, lens = [], [], [], []
for i, f in enumerate(files):
    x = pd.read_csv(f, header=None, dtype=np.float32, engine='c').values
    n = len(x); ss = []
    for q in (0.25, 0.5, 0.75):
        a = max(0, int(n * q) - SEG // 2); s = x[a:a + SEG]
        if len(s) < SEG: s = np.pad(s, ((0, SEG - len(s)), (0, 0)))
        ss.append(s.astype(np.float16))
    seg.append(np.stack(ss)); nb = n // ENV
    env.append(np.sqrt((x[:nb * ENV].reshape(nb, ENV, -1)**2).mean(1)).astype(np.float16))
    feat.append(stats(x)); lens.append(n)
    if (i + 1) % 50 == 0: print(name, i + 1, flush=True)
L = max(len(e) for e in env)
out = dict(seg=np.stack(seg), env=np.stack([np.pad(e, ((0, L - len(e)), (0, 0))) for e in env]), feat=np.stack(feat),
           length=np.array(lens), files=np.array([os.path.basename(f) for f in files]), fs=FS, rpm=RPM, nrev=NREV)
w = f'{root}/{name}/{name}_wear.csv'
if os.path.exists(w): out['wear'] = pd.read_csv(w).iloc[:, 1:4].values.astype(np.float32)
np.savez_compressed(f'{name}_compact.npz', **out); print('DONE', name, len(files), flush=True)
