"""Semi-synthetic variable-speed test on measured PHM 2010 signals.
Each 64-revolution segment of a cut is time-warped so that the spindle speed ramps linearly by +-gamma/2
around nominal (direction alternating pseudo-randomly per cut). The wear label is unchanged.
Features: angle view on the tacholess angle (two-stage tracker), angle view on the true (oracle) angle,
and the fixed-time view on the nominal grid.   usage: python3 feat_vs.py c1 0.2"""
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__))
import sys, numpy as np
exec(open(_os.path.join(_HERE, 'feat.py')).read().split("name = sys.argv[1]")[0])   # FS, F0, analytic, bandpass, feats
def warp(x, gamma, sign):
    """x: (L, C) at nominal speed. Returns warped signal and its true spindle angle (rad)."""
    L = len(x); T = L / FS
    # speed ratio r(t') = a + b t', with r from 1-sign*g/2 to 1+sign*g/2, chosen so that int r dt' = T
    r0, r1 = 1 - sign * gamma / 2, 1 + sign * gamma / 2
    Tp = 2 * T / (r0 + r1); M = int(Tp * FS); tp = np.arange(M) / FS
    tau = r0 * tp + (r1 - r0) / (2 * Tp) * tp ** 2          # original time reached at warped time t'
    n = tau * FS; y = np.stack([np.interp(n, np.arange(L), x[:, c]) for c in range(x.shape[1])], 1)
    th0, _ = phase_track(x[:, :2])                           # angle of the original (constant-speed) record
    return y, np.interp(n, np.arange(L), th0)               # reference angle of the warped record
def track(Fx):
    """Two-stage tacholess angle: STFT ridge of the tooth order (harmonic sum 1x,2x), then demodulation."""
    n = len(Fx); nw = 2048; hop = 256; nfft = 8192; win = np.hanning(nw)
    fr = np.fft.rfftfreq(nfft, 1 / FS); Fc = np.arange(0.75 * 3 * F0, 1.25 * 3 * F0, fr[1])
    cen, rid, prev = [], [], None
    for s in range(0, n - nw, hop):
        A = np.log(np.abs(np.fft.rfft(Fx[s:s + nw] * win, nfft)) + 1e-9)
        sc = np.interp(Fc, fr, A) + np.interp(2 * Fc, fr, A)
        if prev is not None: sc = np.where(np.abs(Fc - prev) <= 25, sc, -np.inf)
        k = int(np.argmax(sc)); prev = Fc[k]; rid.append(Fc[k]); cen.append(s + nw / 2)
    t = np.arange(n); fc = np.interp(t, cen, rid)
    k = 4000; fc = np.convolve(np.pad(fc, k, mode='edge'), np.ones(k) / k, 'same')[k:-k]
    phc = 2 * np.pi * np.cumsum(fc) / FS
    z = analytic(Fx - Fx.mean()) * np.exp(-1j * phc)
    Z = np.fft.fft(z); ff = np.fft.fftfreq(n, 1 / FS); Z[np.abs(ff) > 60] = 0
    th = (phc + np.unwrap(np.angle(np.fft.ifft(Z)))) / 3.0
    th = th - th[0]
    if not np.all(np.diff(th) > 0): th = np.maximum.accumulate(th) + 1e-9 * np.arange(n)
    return th
name, gamma = sys.argv[1], float(sys.argv[2])
D = np.load(f'{name}_compact.npz'); seg = D['seg']; N = seg.shape[0]
rng = np.random.default_rng(int(gamma * 1000) + int(name[1]))
R, O, Tt, E = [], [], [], []
for i in range(N):
    sg = 1.0 if rng.random() < 0.5 else -1.0; rs, orc, ts, er = [], [], [], []
    for q in range(seg.shape[1]):
        x = seg[i, q].astype(np.float64)[:, :6]
        y, th_true = warp(x, gamma, sg)
        th = track(y[:, 0]); L = len(y)
        rs.append(feats(y, th)); orc.append(feats(y, th_true - th_true[0]))
        ts.append(feats(y, 2 * np.pi * F0 * np.arange(L) / FS))
        e = (th - (th_true - th_true[0])); e = e - e.mean(); er.append(np.degrees(np.sqrt((e[2000:-2000] ** 2).mean())))
    R.append(np.mean(rs, 0)); O.append(np.mean(orc, 0)); Tt.append(np.mean(ts, 0)); E.append(np.mean(er))
np.savez_compressed(f'{name}_vs{int(round(gamma * 100)):02d}.npz', rs=np.array(R, np.float16), orc=np.array(O, np.float16),
                    ts=np.array(Tt, np.float16), angerr=np.array(E, np.float32))
print(name, gamma, 'angle err RMS deg: median %.2f p95 %.2f' % (np.median(E), np.percentile(E, 95)))
