"""(1) 34 multi-domain features x 7 channels on samples 50000-60000 (as in Sun et al., Sensors 2026);
(2) tooth-synchronous average force/vibration profile in the angle domain (tacholess).  usage: python3 feat2.py c1"""
import sys, glob, numpy as np, pandas as pd
FS, F0 = 50000.0, 10400 / 60.0
LO = np.array([0.03522629188570953, -0.08544127388202666, -0.13501102001025458, 0.45987750211849154, 0.8068915093110925, 0.33267055295008263])
HI = LO[::-1] * np.array([1, -1, 1, -1, 1, -1]) * -1
assert abs(LO.sum() - np.sqrt(2)) < 1e-9 and abs((LO**2).sum() - 1) < 1e-9 and abs(LO @ HI) < 1e-9
def dwt_step(x, h):
    p = len(h) - 1; xp = np.concatenate([x[p - 1::-1], x, x[:-p - 1:-1]])       # symmetric extension
    y = np.convolve(xp, h[::-1], 'valid'); return y[1::2][: (len(x) + p) // 2]
def wpd_energy(x, level=3):
    nodes = [x]
    for _ in range(level): nodes = [c for n in nodes for c in (dwt_step(n, LO), dwt_step(n, HI))]
    return np.array([(n**2).sum() for n in nodes])
def f34(x):
    ax = np.abs(x); mu = x.mean(); sd = x.std() + 1e-12; rms = np.sqrt((x**2).mean()); ra = np.sqrt(ax).mean()**2; ma = ax.mean()
    m3 = ((x - mu)**3).mean(); m4 = ((x - mu)**4).mean()
    zc = np.count_nonzero(np.diff(np.signbit(x - mu)))
    t = [ma, x.max(), x.min(), rms, ra, m3, m4, sd**2, np.median(x), x.max() - x.min(), zc, (x**2).sum(),
         rms / ma, ax.max() / ma, m3 / sd**3, ax.max() / rms, ax.max() / ra, m4 / sd**4]
    X = np.fft.rfft(x - mu); A = np.abs(X); P = A**2; f = np.fft.rfftfreq(len(x), 1 / FS); Ps = P.sum() + 1e-30
    fc = (f * P).sum() / Ps; msf = (f**2 * P).sum() / Ps; vf = ((f - fc)**2 * P).sum() / Ps
    sc = (f * A).sum() / (A.sum() + 1e-30); bw = np.sqrt(((f - sc)**2 * A).sum() / (A.sum() + 1e-30))
    flat = np.exp(np.log(P[1:] + 1e-30).mean()) / (P[1:].mean() + 1e-30)
    fr = [fc, msf, np.sqrt(msf), vf, sc, bw, flat, f[np.argmax(P[1:]) + 1]]
    return np.array(t + fr + list(wpd_energy(x)), np.float64)
def bandpass(x, lo, hi):
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / FS); X[(f < lo) | (f > hi)] = 0; return np.fft.irfft(X, len(x))
def tooth_profile(seg, NP=32):
    s = bandpass(seg[:, 0].astype(np.float64), 3 * F0 - 90, 3 * F0 + 90)
    S = np.fft.fft(s); n = len(s); h = np.zeros(n); h[0] = 1; h[1:(n + 1) // 2] = 2
    ph = np.unwrap(np.angle(np.fft.ifft(S * h))); ph = np.maximum.accumulate(ph)    # tooth phase (rad), monotone
    nt = int((ph[-1] - ph[0]) // (2 * np.pi)) - 1
    grid = ph[0] + 2 * np.pi * np.arange(nt * NP) / NP; ti = np.interp(grid, ph, np.arange(n))
    Y = np.stack([np.interp(ti, np.arange(n), seg[:, c].astype(np.float64)) for c in range(6)], 1)
    return Y.reshape(nt, NP, 6).mean(0)                                             # (NP, 6) per tooth period
name = sys.argv[1]
files = sorted(glob.glob(f'../{name}/**/c_{name[1:]}_*.csv', recursive=True))
P34 = []
for f in files:
    x = pd.read_csv(f, header=None, dtype=np.float32, engine='c').values.astype(np.float64)
    s = x[50000:60000] if len(x) >= 60000 else x[-10000:]
    P34.append(np.concatenate([f34(s[:, c]) for c in range(7)]))
D = np.load(f'{name}_compact.npz'); seg = D['seg']
TP = np.array([np.mean([tooth_profile(seg[i, q]) for q in range(seg.shape[1])], 0).T.ravel() for i in range(seg.shape[0])])
np.savez_compressed(f'{name}_feat2.npz', p34=np.array(P34, np.float32), tooth=TP.astype(np.float32))
print(name, 'done', np.array(P34).shape, TP.shape)
