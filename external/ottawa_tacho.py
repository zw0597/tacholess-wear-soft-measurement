"""Tacholess speed/angle estimation on the Ottawa time-varying-speed bearing data (numpy only).
Ground truth: encoder (1024 CPR) in Channel_2. Estimate: from accelerometer Channel_1 only.
Usage: python3 ottawa_tacho.py <dir> <out.json>"""
import numpy as np, zlib, struct, sys, os, json, glob

def read_mat5(path):
    """Minimal MATLAB v5 reader: top-level numeric matrices (compressed or not)."""
    b = open(path, 'rb').read(); out = {}; pos = 128
    def parse(buf):
        dt, nb = struct.unpack('<II', buf[:8]); return dt, nb
    def elem(buf, p):
        dt, nb = struct.unpack('<II', buf[p:p + 8])
        if dt >> 16:  # small data element
            nb2 = dt >> 16; dt &= 0xffff; return dt, buf[p + 4:p + 4 + nb2], p + 8
        q = p + 8 + nb; q += (-q) % 8 if dt != 15 else 0
        return dt, buf[p + 8:p + 8 + nb], q
    TYP = {1: 'i1', 2: 'u1', 3: 'i2', 4: 'u2', 5: 'i4', 6: 'u4', 7: 'f4', 9: 'f8', 12: 'i8', 13: 'u8'}
    while pos < len(b):
        dt, data, pos = elem(b, pos)
        if dt == 15: data = zlib.decompress(data); dt, data, _ = elem(data, 0)
        if dt != 14: continue
        p = 0; _, flags, p = elem(data, p); _, dims, p = elem(data, p); _, name, p = elem(data, p)
        dims = np.frombuffer(dims, '<i4'); name = name.decode('latin1').rstrip('\x00')
        cls = np.frombuffer(flags[:4], '<u4')[0] & 0xff
        if cls not in (6, 7, 8, 9, 10, 11, 12, 13, 14, 15): continue
        t, re_, p = elem(data, p)
        out[name] = np.frombuffer(re_, TYP[t]).astype('f8').reshape(dims[::-1]).T
    return out

def bandpass_fft(x, fs, lo, hi):
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / fs); X[(f < lo) | (f > hi)] = 0; return np.fft.irfft(X, len(x))

def analytic(x):
    n = len(x); X = np.fft.fft(x); h = np.zeros(n); h[0] = 1; h[1:(n + 1) // 2] = 2
    if n % 2 == 0: h[n // 2] = 1
    return np.fft.ifft(X * h)

def encoder_speed(e, fs, cpr=1024, fs_out=1000):
    """Encoder angle from rising edges of the pulse train; speed (Hz) on a uniform grid."""
    th = e > 0.5 * (e.max() + e.min()); idx = np.flatnonzero(th[1:] & ~th[:-1]) + 1
    t_e = idx / fs; ang = np.arange(len(idx)) / cpr  # revolutions
    t = np.arange(t_e[0], t_e[-1], 1 / fs_out); a = np.interp(t, t_e, ang)
    w = int(0.05 * fs_out); sp = np.gradient(np.convolve(a, np.ones(w) / w, 'same'), 1 / fs_out)
    return t, a, sp

def tacholess(x, fs, fmin=8, fmax=40, order=1, fs_out=1000, dec=40):
    """Two-stage tacholess estimate. (1) coarse ridge of the order-`order` component in an STFT,
    (2) heterodyne with the coarse phase, low-pass, analytic phase -> fine angle (Prop. 1 with Z=order)."""
    # decimate by FFT low-pass to fs/dec
    y = bandpass_fft(x, fs, 0.5, 400)[::dec]; f2 = fs / dec
    nw = int(float(os.environ.get("WIN", "1.0")) * f2); hop = int(0.05 * f2); win = np.hanning(nw); nfft = 8 * nw
    fr = np.fft.rfftfreq(nfft, 1 / f2); df = fr[1]
    F = np.arange(order * fmin, order * fmax, df)            # candidate frequencies of the tracked order
    cen, ridge, SS = [], [], []
    for s in range(0, len(y) - nw, hop):
        A = np.log(np.abs(np.fft.rfft(y[s:s + nw] * win, nfft)) + 1e-12)
        # harmonic-sum score: the tracked line and its 2nd and 3rd multiples
        SS.append(sum(np.interp(h * F, fr, A) for h in (1, 2, 3))); cen.append((s + nw / 2) / f2)
    SS = np.array(SS); n, m = SS.shape; jump = int(round(2.0 * order / df))   # max +-2 Hz per hop
    # dynamic programming (Viterbi) for the best continuous ridge
    acc = SS[0].copy(); bp = np.zeros((n, m), int)
    for i in range(1, n):
        best = np.full(m, -np.inf); arg = np.zeros(m, int)
        for d in range(-jump, jump + 1, max(1, jump // 8)):
            sh = np.roll(acc, d)
            if d > 0: sh[:d] = -np.inf
            elif d < 0: sh[d:] = -np.inf
            upd = sh > best; best = np.where(upd, sh, best); arg = np.where(upd, np.arange(m) - d, arg)
        acc = best + SS[i]; bp[i] = arg
    k = int(np.argmax(acc)); path = [k]
    for i in range(n - 1, 0, -1): k = bp[i, k]; path.append(k)
    ridge = list(F[np.array(path[::-1])])
    cen, ridge = np.array(cen), np.array(ridge)
    t = np.arange(len(y)) / f2; fc = np.interp(t, cen, ridge)
    # smooth coarse frequency
    k = int(0.3 * f2); fc = np.convolve(np.pad(fc, k, mode='edge'), np.ones(k) / k, 'same')[k:-k]
    phc = 2 * np.pi * np.cumsum(fc) / f2
    z = analytic(y) * np.exp(-1j * phc)              # heterodyne to baseband
    Z = np.fft.fft(z); ff = np.fft.fftfreq(len(z), 1 / f2); Z[np.abs(ff) > 3.0] = 0  # +-3 Hz
    zb = np.fft.ifft(Z); dphi = np.unwrap(np.angle(zb))
    phase = phc + dphi; ang = phase / (2 * np.pi * order)   # revolutions
    to = np.arange(t[0], t[-1], 1 / fs_out); a = np.interp(to, t, ang)
    w = int(0.05 * fs_out); sp = np.gradient(np.convolve(a, np.ones(w) / w, 'same'), 1 / fs_out)
    return to, a, sp, cen, ridge

def order_amp(t, a, y, fs, t0, t1, orders, ppr=256):
    """Order amplitudes of y over [t0,t1] after resampling on angle a(t) (revolutions)."""
    m = (t >= t0) & (t <= t1); tt, aa = t[m], a[m]
    ag = np.arange(aa[0], aa[-1], 1.0 / ppr); ts = np.interp(ag, aa, tt); xs = np.interp(ts, t, y)
    n = (len(xs) // ppr) * ppr; xs = xs[:n] * np.hanning(n)
    X = np.abs(np.fft.rfft(xs)) * 2 / np.hanning(n).sum(); o = np.fft.rfftfreq(n, 1.0 / ppr)
    return np.array([X[np.argmin(np.abs(o - k))] for k in orders])

def time_amp(t, y, fmean, t0, t1, orders):
    m = (t >= t0) & (t <= t1); xs = y[m] * np.hanning(m.sum()); dt = t[1] - t[0]
    X = np.abs(np.fft.rfft(xs)) * 2 / np.hanning(m.sum()).sum(); f = np.fft.rfftfreq(m.sum(), dt)
    return np.array([X[np.argmin(np.abs(f - k * fmean))] for k in orders])

def evaluate(path, ORD=(1, 2, 3, 6, 8, 9)):
    d = read_mat5(path); x = d['Channel_1'].ravel(); e = d['Channel_2'].ravel(); fs = 200000
    te, ae, se = encoder_speed(e, fs)
    tt, at, st, cen, ridge = tacholess(x, fs)
    lo, hi = max(te[0], tt[0]) + 0.5, min(te[-1], tt[-1]) - 0.5
    g = np.arange(lo, hi, 1e-3); ae_ = np.interp(g, te, ae); at_ = np.interp(g, tt, at)
    se_ = np.interp(g, te, se); st_ = np.interp(g, tt, st)
    err = (at_ - ae_) * 360.0; err -= err.mean()
    E = np.fft.rfft(err); f = np.fft.rfftfreq(len(err), 1e-3); Eh = E.copy(); Eh[f < 1.0] = 0
    jit = np.fft.irfft(Eh, len(err))                      # angle jitter above 1 Hz (governs Prop. 2)
    seg = 1000; loc = np.concatenate([q - q.mean() for q in np.array_split(err, len(err) // seg)])
    sp_err = (st_ - se_) * 60
    # order amplitudes on 2-s windows: encoder angle (reference), tacholess angle, fixed-time spectrum
    dec = 20; y = bandpass_fft(x, fs, 1, 1000)[::dec]; ty = np.arange(len(y)) * dec / fs
    aE = np.interp(ty, te, ae); aT = np.interp(ty, tt, at)
    R_t, R_f = [], []
    for w0 in np.arange(lo, hi - 2.0, 1.0):
        ref = order_amp(ty, aE, y, fs / dec, w0, w0 + 2, ORD)
        R_t.append(order_amp(ty, aT, y, fs / dec, w0, w0 + 2, ORD) / ref)
        fm = np.interp(w0 + 1, te, se); R_f.append(time_amp(ty, y, fm, w0, w0 + 2, ORD) / ref)
    R_t, R_f = np.array(R_t), np.array(R_f)
    return dict(file=os.path.basename(path), f_min=float(se_.min()), f_max=float(se_.max()),
                rpm_rms_err=float(np.sqrt((sp_err ** 2).mean())), rpm_rel_rms=float(np.sqrt(((st_ - se_) ** 2).mean()) / se_.mean()),
                rpm_p95=float(np.percentile(np.abs(sp_err), 95)),
                ang_rms_global_deg=float(np.sqrt((err ** 2).mean())), ang_rms_1s_deg=float(np.sqrt((loc ** 2).mean())),
                jitter_rms_deg=float(jit.std()), orders=list(ORD),
                amp_ratio_tacholess=np.median(R_t, 0).tolist(), amp_ratio_fixedtime=np.median(R_f, 0).tolist(),
                trace=dict(t=g[::50].round(3).tolist(), enc=(se_[::50] * 60).round(1).tolist(), est=(st_[::50] * 60).round(1).tolist(),
                           angerr=err[::50].round(2).tolist()))

if __name__ == '__main__':
    files = sorted(glob.glob(os.path.join(sys.argv[1], 'H-?-?.mat'))); res = []
    for f in files:
        r = evaluate(f); res.append(r)
        print(r['file'], 'f %.1f-%.1f Hz' % (r['f_min'], r['f_max']), 'rpm rms %.2f (rel %.4f) p95 %.2f' % (r['rpm_rms_err'], r['rpm_rel_rms'], r['rpm_p95']),
              'ang global %.1f, 1s %.2f, jitter %.2f deg' % (r['ang_rms_global_deg'], r['ang_rms_1s_deg'], r['jitter_rms_deg']), 'ratio T', np.round(r['amp_ratio_tacholess'], 2), 'F', np.round(r['amp_ratio_fixedtime'], 2), flush=True)
    json.dump(res, open(sys.argv[2], 'w'))
