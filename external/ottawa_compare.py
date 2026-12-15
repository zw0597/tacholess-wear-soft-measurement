"""Comparison of tacholess angle estimators on the Ottawa variable-speed bearing data (accelerometer only;
encoder used as reference only), and a fixed-time baseline that uses the tacholess mean speed (no tachometer).

Estimators (all on the decimated accelerometer signal, order-1 shaft line, 8-40 Hz search band):
  prop  : proposed two-stage tracker (harmonic-sum ridge with dynamic programming + demodulation), ottawa_tacho.tacholess
  peak  : frame-wise STFT maximum of the order-1 line, instantaneous frequency integrated to angle
  mopa  : frame-wise multi-order estimate in the spirit of Leclere et al. (2016): sum over orders 1-3 of the
          log of per-frame median-normalised spectra, maximised per frame (no temporal prior), IF integrated
  bonn  : phase demodulation in a fixed band (Bonnardot et al., 2005): band [0.7, 1.3] x the record's dominant
          order-1 frequency, analytic phase -> angle
Outputs res_ott_compare.json (speed/angle errors, fraction of time with |speed error| > 5 %, order-amplitude retention) and ott_compare.npz (envelope order
spectra for the condition classifier).  usage: python ottawa_compare.py <ottawa_dir>"""
import numpy as np, os, sys, glob, json
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, 'ottawa_tacho.py')).read().split("if __name__")[0]; exec(src)
FS = 200000; DEC = 40; F2 = FS / DEC
def _if_to_angle(cen, ridge, n, f2):
    t = np.arange(n) / f2; fc = np.interp(t, cen, ridge)
    k = int(0.3 * f2); fc = np.convolve(np.pad(fc, k, mode='edge'), np.ones(k) / k, 'same')[k:-k]
    return t, np.cumsum(fc) / f2                                   # revolutions
def _frames(y, f2, nw_s=1.0):
    nw = int(nw_s * f2); hop = int(0.05 * f2); win = np.hanning(nw); nfft = 8 * nw
    fr = np.fft.rfftfreq(nfft, 1 / f2); out, cen = [], []
    for s in range(0, len(y) - nw, hop):
        out.append(np.abs(np.fft.rfft(y[s:s + nw] * win, nfft))); cen.append((s + nw / 2) / f2)
    return fr, np.array(out), np.array(cen)
def est_peak(x, fmin=8, fmax=40):
    y = bandpass_fft(x, FS, 0.5, 400)[::DEC]; fr, S, cen = _frames(y, F2); F = np.arange(fmin, fmax, fr[1])
    ridge = np.array([F[np.argmax(np.interp(F, fr, s))] for s in S]); return _if_to_angle(cen, ridge, len(y), F2)
def est_mopa(x, fmin=8, fmax=40, orders=(1, 2, 3)):
    y = bandpass_fft(x, FS, 0.5, 400)[::DEC]; fr, S, cen = _frames(y, F2); F = np.arange(fmin, fmax, fr[1]); ridge = []
    for s in S:
        m = (fr > 1) & (fr < 150); L = np.log(s / np.median(s[m]) + 1e-12)
        ridge.append(F[np.argmax(sum(np.interp(h * F, fr, L) for h in orders))])
    return _if_to_angle(cen, np.array(ridge), len(y), F2)
def est_bonn(x, fmin=8, fmax=40):
    y = bandpass_fft(x, FS, 0.5, 400)[::DEC]; Y = np.abs(np.fft.rfft(y * np.hanning(len(y)))); f = np.fft.rfftfreq(len(y), 1 / F2)
    m = (f >= fmin) & (f <= fmax); fbar = f[m][np.argmax(Y[m])]
    s = bandpass_fft(y, F2, 0.7 * fbar, 1.3 * fbar); ph = np.unwrap(np.angle(analytic(s)))
    return np.arange(len(y)) / F2, (ph - ph[0]) / (2 * np.pi)
def speed(t, a, fs_out=1000):
    to = np.arange(t[0], t[-1], 1 / fs_out); aa = np.interp(to, t, a); w = int(0.05 * fs_out)
    return to, aa, np.gradient(np.convolve(aa, np.ones(w) / w, 'same'), 1 / fs_out)
def envelope(x, dec=50):
    b = bandpass_fft(x, FS, 2000, 20000); e = np.abs(analytic(b)); return bandpass_fft(e - e.mean(), FS, 1, 1000)[::dec]
OB = np.arange(0.5, 12.0 + 1e-9, 0.1)
def spec_angle(t, a, y, t0, t1, ppr=64):
    m = (t >= t0) & (t <= t1); tt, aa = t[m], a[m]
    if aa[-1] - aa[0] < 2: return np.arange(10) * 0.1, np.zeros(10)
    ag = np.arange(aa[0], aa[-1], 1.0 / ppr); xs = np.interp(np.interp(ag, aa, tt), t, y); n = len(xs)
    X = np.abs(np.fft.rfft((xs - xs.mean()) * np.hanning(n))) * 2 / np.hanning(n).sum(); return np.fft.rfftfreq(n, 1.0 / ppr), X
def spec_time(t, y, fmean, t0, t1, f2):
    m = (t >= t0) & (t <= t1); xs = y[m]; n = len(xs)
    X = np.abs(np.fft.rfft((xs - xs.mean()) * np.hanning(n))) * 2 / np.hanning(n).sum(); return np.fft.rfftfreq(n, 1 / f2) / fmean, X
def binned(o, X): return np.array([X[(o >= lo - 0.05) & (o < lo + 0.05)].max() if np.any((o >= lo - 0.05) & (o < lo + 0.05)) else 0.0 for lo in OB])
def record(path, healthy):
    d = read_mat5(path); x = d['Channel_1'].ravel(); e = d['Channel_2'].ravel()
    te, ae, se = encoder_speed(e, FS)
    tp, ap, sp, _, _ = tacholess(x, FS)
    est = {'prop': (tp, ap)}
    for k, fn in (('peak', est_peak), ('mopa', est_mopa), ('bonn', est_bonn)):
        t_, a_ = fn(x); to, aa, _ = speed(t_, a_); est[k] = (to, aa)
    lo, hi = max(te[0], tp[0]) + 0.5, min(te[-1], tp[-1]) - 0.5; g = np.arange(lo, hi, 1e-3)
    se_ = np.interp(g, te, se); ae_ = np.interp(g, te, ae); res = {}
    if healthy:
        dec = 20; y = bandpass_fft(x, FS, 1, 1000)[::dec]; ty = np.arange(len(y)) * dec / FS; aE = np.interp(ty, te, ae)
        for k, (t_, a_) in est.items():
            _, aa, ss = speed(t_, a_); to = np.arange(t_[0], t_[-1], 1e-3)[:len(ss)]
            st_ = np.interp(g, to, ss); at_ = np.interp(g, t_, a_)
            err = (at_ - ae_) * 360.0; err -= err.mean(); E = np.fft.rfft(err); f = np.fft.rfftfreq(len(err), 1e-3); E[f < 1.0] = 0
            aT = np.interp(ty, t_, a_); R = []
            for w0 in np.arange(lo, hi - 2.0, 1.0):
                ref = order_amp(ty, aE, y, FS / dec, w0, w0 + 2, (1, 2, 3)); R.append(order_amp(ty, aT, y, FS / dec, w0, w0 + 2, (1, 2, 3)) / ref)
            rel = np.abs(st_ / se_ - 1)                                # instantaneous relative speed error
            res[k] = dict(rpm_rel_rms=float(np.sqrt(((st_ - se_) ** 2).mean()) / se_.mean()),
                          jitter_deg=float(np.fft.irfft(E, len(err)).std()), amp=np.median(np.array(R), 0).tolist(),
                          lost_frac=float((rel > 0.05).mean()), rpm_rel_median=float(np.median(rel)))
        # fixed time with the tacholess mean speed of each window (no tachometer) and with the true mean speed
        to, aa, ss = speed(tp, ap); Rt, Re = [], []
        for w0 in np.arange(lo, hi - 2.0, 1.0):
            ref = order_amp(ty, aE, y, FS / dec, w0, w0 + 2, (1, 2, 3))
            fm_est = (np.interp(w0 + 2, tp, ap) - np.interp(w0, tp, ap)) / 2.0; fm_true = np.interp(w0 + 1, te, se)
            Rt.append(time_amp(ty, y, fm_est, w0, w0 + 2, (1, 2, 3)) / ref); Re.append(time_amp(ty, y, fm_true, w0, w0 + 2, (1, 2, 3)) / ref)
        res['time_est'] = dict(amp=np.median(np.array(Rt), 0).tolist()); res['time_true'] = dict(amp=np.median(np.array(Re), 0).tolist())
    # envelope order spectra for the condition classifier (2-s windows, 1-s hop)
    yv = envelope(x); tv = np.arange(len(yv)) / 4000.0; spec = {k: [] for k in ('peak', 'mopa', 'bonn', 'time_est')}
    for w0 in np.arange(lo, hi - 2.0, 1.0):
        for k in ('peak', 'mopa', 'bonn'):
            t_, a_ = est[k]; spec[k].append(binned(*spec_angle(tv, np.interp(tv, t_, a_), yv, w0, w0 + 2)))
        fm_est = (np.interp(w0 + 2, tp, ap) - np.interp(w0, tp, ap)) / 2.0
        spec['time_est'].append(binned(*spec_time(tv, yv, fm_est, w0, w0 + 2, 4000.0)))
    return res, {k: np.array(v, np.float32) for k, v in spec.items()}
if __name__ == '__main__':
    root = sys.argv[1]; prev = dict(np.load(os.path.join(HERE, 'ott_cond.npz')))
    recs = sorted({k.split('|')[0] for k in prev})                       # the 59 records used in the paper
    files = {os.path.basename(f)[:-4]: f for f in glob.glob(os.path.join(root, '*', '?-?-?.mat'))}
    outj = os.path.join(HERE, 'res_ott_compare.json'); outn = os.path.join(HERE, 'ott_compare.npz')
    J = json.load(open(outj)) if os.path.exists(outj) else {}; N = dict(np.load(outn)) if os.path.exists(outn) else {}
    for r in recs:
        if f'{r}|time_est' in N: continue
        res, spec = record(files[r], r[0] == 'H')
        if res: J[r] = res
        for k, v in spec.items(): N[f'{r}|{k}'] = v
        json.dump(J, open(outj, 'w')); np.savez_compressed(outn, **N)
        print(r, {k: round(v.get('rpm_rel_rms', float('nan')) * 100, 2) for k, v in res.items() if 'rpm_rel_rms' in v}, flush=True)
    K = ('prop', 'peak', 'mopa', 'bonn'); H = sorted(J)
    for k in K:
        e = np.array([J[r][k]['rpm_rel_rms'] for r in H]) * 100; L = np.array([J[r][k]['lost_frac'] for r in H]) * 100
        print(f'{k:5s} speed error median {np.median(e):.2f} %  records < 2 %: {(e < 2).sum()}/{len(H)}  time lost median {np.median(L):.1f} % max {L.max():.1f} %',
              'order 1/2/3 retention', np.round(np.median([J[r][k]['amp'] for r in H], 0), 2))
    print('time_est order 1/2/3 retention', np.round(np.median([J[r]['time_est']['amp'] for r in H], 0), 2))
