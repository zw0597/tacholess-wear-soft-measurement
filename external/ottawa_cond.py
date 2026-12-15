"""Condition-related order content under measured speed variation (Ottawa rig, all 60 records).
Envelope order spectra on three grids: tacholess angle (vibration only), encoder angle (reference), fixed time
(with the true mean speed of each window, i.e. the most favourable fixed-time analysis).
usage: python3 ottawa_cond.py <dir> <out.npz> [files...]"""
import numpy as np, sys, os, glob
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ottawa_tacho.py')).read().split("def order_amp")[0])
FS = 200000; DEC = 50; F2 = FS / DEC                     # envelope sampled at 4 kHz
OB = np.arange(0.5, 12.0 + 1e-9, 0.1)                    # order bins for features
def envelope(x):
    b = bandpass_fft(x, FS, 2000, 20000); e = np.abs(analytic(b))
    return bandpass_fft(e - e.mean(), FS, 1, 1000)[::DEC]
def spec_angle(t, a, y, t0, t1, ppr=64):
    m = (t >= t0) & (t <= t1); tt, aa = t[m], a[m]
    ag = np.arange(aa[0], aa[-1], 1.0 / ppr); xs = np.interp(np.interp(ag, aa, tt), t, y)
    n = len(xs); X = np.abs(np.fft.rfft((xs - xs.mean()) * np.hanning(n))) * 2 / np.hanning(n).sum(); o = np.fft.rfftfreq(n, 1.0 / ppr)
    return o, X
def spec_time(t, y, fmean, t0, t1):
    m = (t >= t0) & (t <= t1); xs = y[m]; n = len(xs)
    X = np.abs(np.fft.rfft((xs - xs.mean()) * np.hanning(n))) * 2 / np.hanning(n).sum(); f = np.fft.rfftfreq(n, 1 / F2)
    return f / fmean, X
def binned(o, X):
    return np.array([X[(o >= lo - 0.05) & (o < lo + 0.05)].max() for lo in OB])
def record(path):
    d = read_mat5(path); x = d['Channel_1'].ravel(); e = d['Channel_2'].ravel()
    te, ae, se = encoder_speed(e, FS); tt, at, st, _, _ = tacholess(x, FS)
    y = envelope(x); ty = np.arange(len(y)) / F2
    aE = np.interp(ty, te, ae); aT = np.interp(ty, tt, at)
    out = {'tach': [], 'enc': [], 'time': [], 'nom': []}; win = []
    lo, hi = max(te[0], tt[0]) + 0.5, min(te[-1], tt[-1]) - 0.5
    for w0 in np.arange(lo, hi - 2.0, 1.0):
        out['enc'].append(binned(*spec_angle(ty, aE, y, w0, w0 + 2)))
        out['tach'].append(binned(*spec_angle(ty, aT, y, w0, w0 + 2)))
        fm = (np.interp(w0 + 2, te, ae) - np.interp(w0, te, ae)) / 2.0
        out['time'].append(binned(*spec_time(ty, y, fm, w0, w0 + 2)))
        out['nom'].append(binned(*spec_time(ty, y, 20.0, w0, w0 + 2))); win.append(w0)   # no speed information: nominal 1200 rpm
    return {k: np.array(v, np.float32) for k, v in out.items()}, np.array(win)
if __name__ == '__main__':
    files = sys.argv[3:] or sorted(glob.glob(os.path.join(sys.argv[1], '?-?-?.mat')))
    res = dict(np.load(sys.argv[2], allow_pickle=True)) if os.path.exists(sys.argv[2]) else {}
    for f in files:
        name = os.path.basename(f)[:-4]
        if f'{name}|nom' in res: continue
        o, w = record(f)
        for k, v in o.items(): res[f'{name}|{k}'] = v
        np.savez_compressed(sys.argv[2], **res); print(name, o['tach'].shape, flush=True)
