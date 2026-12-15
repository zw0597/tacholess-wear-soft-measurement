"""CNN-ResNet-CBAM-BiGRU adapted to the NASA milling data: 6 channels x 17 statistics map, GRU over the 17 positions,
cutting conditions concatenated before the output layer. Leave-one-case-out; resumable. usage: python3 crcb_nasa.py frac seed"""
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__))
import numpy as np, os, sys, json, time
os.environ.setdefault('OMP_NUM_THREADS', '1')
src = open(_os.path.join(_HERE, 'crcb.py')).read(); exec(src.split("class CRCB:")[0].split("C = ['c1'")[0]); exec("class Conv:" + src.split("class Conv:")[1].split("class CRCB:")[0])
exec(open('../external/nasa_mill.py').read().split("OUTF =")[0].replace("import numpy as np, scipy.io", "import numpy as np, scipy.io"))
class CRCBN:
    def __init__(s, rng, hid=64, R=6, K=17, nc=3):
        s.stem, s.bn0 = Conv(1, 16, 3, rng), BN2d(16); s.r1 = Res(16, 16, rng); s.cb = CBAM(16, rng); s.r2 = Res(16, 1, rng)
        s.g = [GRUL(R, hid, rng), GRUL(R, hid, rng), GRUL(2 * hid, hid, rng), GRUL(2 * hid, hid, rng)]
        s.fc = Linear(2 * hid + nc, 1, rng); s.rng = rng; s.train = True; s.R, s.K = R, K
    def params(s):
        ps = s.stem.params() + s.bn0.params() + s.r1.params() + s.cb.params() + s.r2.params() + [s.fc.W, s.fc.b]
        for g in s.g: ps += g.params()
        return ps
    def set_train(s, v):
        s.train = v
        for b in [s.bn0] + s.r1.bns() + s.r2.bns(): b.train = v
    def __call__(s, X, Cn):
        B = X.shape[0]; x = T(X[:, None]); h = relu(s.bn0(s.stem(x))); h = s.r1(h); h = s.cb(h); h = s.r2(h)
        seq = h.reshape(B, s.R, s.K).transpose(0, 2, 1)
        f1, hf = s.g[0](seq); b1, hb = s.g[1](seq, rev=True); l1 = concat([f1, b1], 2)
        if s.train: l1 = l1 * T((s.rng.random(l1.shape) > 0.1).astype('f4') / 0.9)
        _, hf2 = s.g[2](l1); _, hb2 = s.g[3](l1, rev=True)
        return s.fc(concat([hf2, hb2, T(Cn)], 1)).reshape(B)
def fold(te, frac, seed, ep=200, bs=32, lr=1e-3):
    rng = np.random.default_rng(seed); tr = [c for c in CASES if c != te]; S = {k: [] for k in ('Xt', 'Ct', 'Yt', 'Xv', 'Cv', 'Yv')}
    for c in tr:
        k = ntrain(c, frac); yc = DATA[c]['vb'][:k]; m = np.flatnonzero(np.isfinite(yc)); nv = int(round(0.2 * len(m))) if len(m) >= 5 else 0
        it, iv = m[:len(m) - nv], m[len(m) - nv:]
        for X_, C_, Y_, ii in (('Xt', 'Ct', 'Yt', it), ('Xv', 'Cv', 'Yv', iv)):
            S[X_].append(DATA[c]['F'][ii]); S[C_].append(DATA[c]['cond'][ii]); S[Y_].append(yc[ii])
    S = {k: np.concatenate(v) for k, v in S.items()}
    mu, sd = S['Xt'].mean(0), S['Xt'].std(0) + 1e-9; cm, cs = S['Ct'].mean(0), S['Ct'].std(0) + 1e-9; ym, ys = S['Yt'].mean(), S['Yt'].std()
    fx = lambda a: ((a - mu) / sd).reshape(len(a), 6, 17).astype('f4'); fc = lambda a: ((a - cm) / cs).astype('f4')
    m = CRCBN(rng); opt = AdamW(m.params(), lr=lr, wd=1e-4); best = (1e9, None, -1)
    Xt, Ct, Yt = fx(S['Xt']), fc(S['Ct']), ((S['Yt'] - ym) / ys).astype('f4')
    for e in range(ep):
        m.set_train(True); perm = rng.permutation(len(Xt))
        for i in range(0, len(Xt), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2: continue
            d = m(Xt[idx], Ct[idx]) - T(Yt[idx]); L = (d * d).mean(); L.backward(); opt.step()
        if e % 5 == 4 or e == ep - 1:
            m.set_train(False); pv = m(fx(S['Xv']), fc(S['Cv'])).data * ys + ym; v = float(np.sqrt(((pv - S['Yv']) ** 2).mean()))
            if v < best[0]: best = (v, [p.data.copy() for p in m.params()], e)
    for p, s0 in zip(m.params(), best[1]): p.data = s0
    m.set_train(False); p = m(fx(DATA[te]['F']), fc(DATA[te]['cond'])).data * ys + ym
    return p, best[2]
if __name__ == '__main__':
    frac, seed = float(sys.argv[1]), int(sys.argv[2]); fn = f'../external/res_nasa_crcb_s{seed}_f{frac}.json'
    OUT = json.load(open(fn)) if os.path.exists(fn) else {}
    for te in CASES:
        key = f'{te}|{frac}'
        if key in OUT: continue
        t0 = time.time(); p, be = fold(te, frac, seed); OUT[key] = dict(pred=p.tolist(), rmse=rm(p, DATA[te]['vb']), best_ep=be, time=time.time() - t0)
        json.dump(OUT, open(fn, 'w')); print(key, round(OUT[key]['rmse'], 1), be, '%.0fs' % OUT[key]['time'], flush=True)
