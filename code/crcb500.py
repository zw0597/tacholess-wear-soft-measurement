"""Reimplementation of CNN-ResNet-CBAM-BiGRU (Sun et al., Sensors 2026) on PHM2010, leave-one-tool-out."""
import numpy as np, os, sys, json, time
os.environ.setdefault('OMP_NUM_THREADS', '1')
import ag
from ag import T, Linear, sigmoid, tanh, relu, conv2d, BN2d, amax, concat, AdamW
C = ['c1', 'c4', 'c6']
D = {c: np.load(f'{c}_feat.npz') for c in C}; E = {c: np.load(f'{c}_feat2.npz') for c in C}
y = lambda c: D[c]['wear'].mean(1).astype('f4')
def p34(c):
    a = E[c]['p34'].astype('f8'); return np.where(np.abs(a) > 1e3, np.sign(a) * np.log1p(np.abs(a)), a)
class Conv:
    def __init__(s, i, o, k, rng):
        s.W = T(rng.standard_normal((o, i, k, k)) * np.sqrt(2 / (i * k * k))); s.b = T(np.zeros(o)); s.p = k // 2
    def params(s): return [s.W, s.b]
    def __call__(s, x): return conv2d(x, s.W, s.b, s.p)
class Res:
    def __init__(s, i, o, rng):
        s.c1, s.b1, s.c2, s.b2 = Conv(i, o, 3, rng), BN2d(o), Conv(o, o, 3, rng), BN2d(o)
        s.sk = Conv(i, o, 1, rng) if i != o else None
    def params(s): return s.c1.params() + s.b1.params() + s.c2.params() + s.b2.params() + (s.sk.params() if s.sk else [])
    def bns(s): return [s.b1, s.b2]
    def __call__(s, x):
        h = relu(s.b1(s.c1(x))); h = s.b2(s.c2(h)); return relu(h + (s.sk(x) if s.sk else x))
class CBAM:
    def __init__(s, c, rng, r=16):
        m = max(1, c // r); s.l1 = Linear(c, m, rng); s.l2 = Linear(m, c, rng); s.sp = Conv(2, 1, 7, rng)
    def params(s): return [s.l1.W, s.l1.b, s.l2.W, s.l2.b] + s.sp.params()
    def __call__(s, x):
        B, Cc, H, W = x.shape
        av = x.mean((2, 3)); mx = amax(x.reshape(B, Cc, H * W), 2, False)
        a = sigmoid(s.l2(relu(s.l1(av))) + s.l2(relu(s.l1(mx)))).reshape(B, Cc, 1, 1)
        x = x * a
        sm = concat([x.mean(1, keepdims=True), amax(x, 1, True)], 1)
        return x * sigmoid(s.sp(sm))
class GRUL:
    def __init__(s, din, h, rng):
        s.x = Linear(din, 3 * h, rng); s.h = Linear(h, 3 * h, rng, bias=False); s.H = h
    def params(s): return [s.x.W, s.x.b, s.h.W]
    def __call__(s, X, rev=False):
        B, L, _ = X.shape; H = s.H; xs = s.x(X); h = T(np.zeros((B, H), 'f4')); outs = [None] * L
        order = range(L - 1, -1, -1) if rev else range(L)
        for t in order:
            g = xs[:, t]; r = s.h(h)
            z = sigmoid(g[:, :H] + r[:, :H]); q = sigmoid(g[:, H:2 * H] + r[:, H:2 * H]); n = tanh(g[:, 2 * H:] + q * r[:, 2 * H:])
            h = n - z * n + z * h; outs[t] = h.reshape(B, 1, H)
        return concat(outs, 1), h
class CRCB:
    def __init__(s, rng, hid=64):
        s.stem, s.bn0 = Conv(1, 16, 3, rng), BN2d(16); s.r1 = Res(16, 16, rng); s.cb = CBAM(16, rng); s.r2 = Res(16, 1, rng)
        s.g = [GRUL(7, hid, rng), GRUL(7, hid, rng), GRUL(2 * hid, hid, rng), GRUL(2 * hid, hid, rng)]
        s.fc = Linear(2 * hid, 1, rng); s.rng = rng; s.train = True
    def params(s):
        ps = s.stem.params() + s.bn0.params() + s.r1.params() + s.cb.params() + s.r2.params() + [s.fc.W, s.fc.b]
        for g in s.g: ps += g.params()
        return ps
    def set_train(s, v):
        s.train = v
        for b in [s.bn0] + s.r1.bns() + s.r2.bns(): b.train = v
    def __call__(s, X):                      # X (B,7,34)
        B = X.shape[0]; x = T(X[:, None])
        h = relu(s.bn0(s.stem(x))); h = s.r1(h); h = s.cb(h); h = s.r2(h)         # (B,1,7,34)
        seq = h.reshape(B, 7, 34).transpose(0, 2, 1)                               # (B,34,7): 34 steps, input 7
        f1, hf = s.g[0](seq); b1, hb = s.g[1](seq, rev=True); l1 = concat([f1, b1], 2)
        if s.train: l1 = l1 * T((s.rng.random(l1.shape) > 0.1).astype('f4') / 0.9)
        _, hf2 = s.g[2](l1); _, hb2 = s.g[3](l1, rev=True)
        return s.fc(concat([hf2, hb2], 1)).reshape(B)
def run(te, seed, ep=500, bs=100, lr=1e-3, frac=1.0, ck=None, tmax=540):
    import pickle; t_start = time.time()
    rng = np.random.default_rng(seed); tr = [c for c in C if c != te]
    Xtr, Ytr, Xva, Yva = [], [], [], []
    for c in tr:                                 # chronological 80/20 split per development tool
        nt = int(round(315 * frac)); n = int(round(0.8 * nt))
        Xtr.append(p34(c)[:n]); Ytr.append(y(c)[:n]); Xva.append(p34(c)[n:nt]); Yva.append(y(c)[n:nt])
    Xtr, Ytr, Xva, Yva = map(np.concatenate, (Xtr, Ytr, Xva, Yva))
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9; ym, ys = Ytr.mean(), Ytr.std()
    f = lambda a: ((a - mu) / sd).reshape(len(a), 7, 34).astype('f4')
    m = CRCB(rng); opt = AdamW(m.params(), lr=lr, wd=1e-4); best = (1e9, None, -1)
    Xt, Yt = f(Xtr), ((Ytr - ym) / ys).astype('f4'); e0 = 0
    if ck and os.path.exists(ck): m, opt, rng, best, e0 = pickle.load(open(ck, 'rb'))
    for e in range(e0, ep):
        if ck and time.time() - t_start > tmax:
            pickle.dump((m, opt, rng, best, e), open(ck, 'wb')); return None
        m.set_train(True); perm = rng.permutation(len(Xt))
        for i in range(0, len(Xt), bs):
            idx = perm[i:i + bs]; d = m(Xt[idx]) - T(Yt[idx]); L = (d * d).mean(); L.backward(); opt.step()
        if e % 5 == 4 or e == ep - 1:
            m.set_train(False); pv = m(f(Xva)).data * ys + ym; v = float(np.sqrt(((pv - Yva) ** 2).mean()))
            if v < best[0]: best = (v, [p.data.copy() for p in m.params()], e)
    for p, s0 in zip(m.params(), best[1]): p.data = s0
    m.set_train(False); p = m(f(p34(te))).data * ys + ym; t = y(te)
    return dict(te=te, seed=seed, rmse=float(np.sqrt(((p - t) ** 2).mean())), mae=float(np.abs(p - t).mean()), best_ep=best[2], pred=p.tolist())
if __name__ == '__main__':
    te, seed, ep = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); ck = f'../results/ck_{te}_s{seed}_e{ep}.pkl'
    r = run(te, seed, ep, ck=ck)
    if r is None: print('checkpoint', te, flush=True)
    else:
        json.dump(r, open(f'../results/crcb500_{te}_s{seed}.json', 'w')); print(te, seed, 'RMSE %.2f best_ep %d' % (r['rmse'], r['best_ep']))
