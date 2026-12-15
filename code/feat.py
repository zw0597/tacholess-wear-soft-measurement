"""Per-cut features: tacholess angle-domain (RS) and fixed-time (TS) order features. usage: python3 feat.py c1"""
import sys, numpy as np
FS, F0 = 50000.0, 10400 / 60.0            # sampling rate, nominal spindle frequency [Hz]
NA, NR = 256, 64                          # angular samples per rev, revolutions per segment
KO = 40                                   # integer orders kept
def analytic(x):
    X = np.fft.fft(x); n = len(x); h = np.zeros(n); h[0] = 1; h[1:(n + 1) // 2] = 2
    if n % 2 == 0: h[n // 2] = 1
    return np.fft.ifft(X * h)
def bandpass(x, lo, hi):
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / FS); X[(f < lo) | (f > hi)] = 0
    return np.fft.irfft(X, len(x))
def phase_track(F):
    """Spindle angle from the tooth-passing (3x) component of the in-plane force."""
    s = bandpass(F[:, 0], 3 * F0 - 90, 3 * F0 + 90) + 1j * 0
    s2 = bandpass(F[:, 1], 3 * F0 - 90, 3 * F0 + 90)
    z = analytic(s.real) + 1j * analytic(s2)            # quasi-circular tooth vector (Fx, Fy)
    ph = np.unwrap(np.angle(analytic(s.real)))
    theta = ph / 3.0                                     # spindle angle (origin: tooth phase)
    inst = np.gradient(theta) * FS / (2 * np.pi)         # instantaneous spindle frequency [Hz]
    return theta - theta[0], inst
def feats(seg, theta):
    """seg: (n, 6) Fx..Vz; theta: spindle angle [rad] (monotone)."""
    n = len(seg); nrev = int(theta[-1] // (2 * np.pi)) - 1; nrev = min(nrev, NR - 2)
    ang = 2 * np.pi * np.arange(nrev * NA) / NA
    t = np.arange(n)
    ti = np.interp(ang, theta, t)
    Y = np.stack([np.interp(ti, t, seg[:, c]) for c in range(seg.shape[1])], 1)   # (nrev*NA, 6)
    Y = Y - Y.mean(0)
    S = np.abs(np.fft.rfft(Y * np.hanning(len(Y))[:, None], axis=0)) * 2 / len(Y) * 2
    k = np.arange(1, KO + 1) * nrev                     # bins of integer orders
    oa = np.log(S[k] + 1e-6)                            # (KO, 6)
    tot = (S[1:] ** 2).sum(0); syn = (S[k] ** 2).sum(0)
    tsa = Y.reshape(nrev, NA, -1).mean(0)               # time-synchronous average (NA, 6)
    sec = tsa.reshape(3, NA // 3 + (0), -1) if NA % 3 == 0 else tsa[:255].reshape(3, 85, -1)
    pk = np.sort(sec.max(1), 0); rm = np.sort(np.sqrt((sec ** 2).mean(1)), 0)       # (3, 6) each, sorted
    resid = np.log(((Y.reshape(nrev, NA, -1) - tsa) ** 2).mean((0, 1)) + 1e-12)
    return np.concatenate([oa.ravel(), np.log(syn / tot + 1e-9), pk.ravel(), rm.ravel(), resid]).astype(np.float32)
name = sys.argv[1]
D = np.load(f'{name}_compact.npz')
seg = D['seg']                                           # (N, 3, L, 7) float16
N = seg.shape[0]; out_rs, out_ts, spd = [], [], []
L = seg.shape[2]; t_nom = 2 * np.pi * F0 * np.arange(L) / FS
for i in range(N):
    rs, ts, sp = [], [], []
    for q in range(seg.shape[1]):
        x = seg[i, q].astype(np.float32)
        th, inst = phase_track(x[:, :2])
        if not np.all(np.diff(th) > 0): th = np.maximum.accumulate(th) + 1e-9 * np.arange(L)
        rs.append(feats(x[:, :6], th)); ts.append(feats(x[:, :6], t_nom))
        sp.append([inst[2000:-2000].mean() * 60, inst[2000:-2000].std() * 60])
    out_rs.append(np.mean(rs, 0)); out_ts.append(np.mean(ts, 0)); spd.append(np.mean(sp, 0))
res = dict(rs=np.array(out_rs, np.float16), ts=np.array(out_ts, np.float16), spd=np.array(spd, np.float32),
           stat=D['feat'].astype(np.float16), length=D['length'])
if 'wear' in D.files: res['wear'] = D['wear']
np.savez_compressed(f'{name}_feat.npz', **res)
print(name, 'done', res['rs'].shape, 'speed rpm mean %.1f sd %.2f' % (res['spd'][:, 0].mean(), res['spd'][:, 0].std()))
