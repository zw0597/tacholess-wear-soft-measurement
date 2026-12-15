"""Check of Proposition 1 (sigma_theta = sigma_v / (Z A) = 1 / (Z sqrt(2 SNR))).
(a) Monte Carlo at PHM 2010 conditions: Z=3, f0=173.3 Hz, fs=50 kHz, 18462-sample segments, speed ramps of
    +-5 %, tooth component plus a 2nd harmonic and white noise at a prescribed in-band SNR; the estimator of Eq. (1)
    (band-pass [Zf0-90, Zf0+90] Hz, analytic phase / Z) is compared with the true angle.
(b) Measured SNR of the tooth component of F_x on PHM 2010 (cut 1-315 of C1, C4, C6, central segment) and the
    angle uncertainty that Proposition 1 then predicts.
(c) Ottawa: in-band SNR of the order-1 line in the demodulated baseband and the predicted angle jitter above 1 Hz,
    against the jitter measured with the encoder.
usage: python prop1_check.py <phm_compact_dir> <ottawa_dir>  -> res_prop1.json"""
import numpy as np, sys, os, json, runpy
HERE = os.path.dirname(os.path.abspath(__file__)); rng = np.random.default_rng(7)
FS, F0, Z = 50000.0, 10400 / 60.0, 3
def bp(x, lo, hi, fs):
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / fs); X[(f < lo) | (f > hi)] = 0; return np.fft.irfft(X, len(x))
def analytic(x):
    n = len(x); X = np.fft.fft(x); h = np.zeros(n); h[0] = 1; h[1:(n + 1) // 2] = 2
    if n % 2 == 0: h[n // 2] = 1
    return np.fft.ifft(X * h)
def est(s):
    ph = np.unwrap(np.angle(analytic(bp(s, Z * F0 - 90, Z * F0 + 90, FS)))); return (ph - ph[0]) / Z
out = {'mc': [], 'phm': {}, 'ottawa': []}
# (a) Monte Carlo
N = 18462; t = np.arange(N) / FS; B = 180.0                       # pass-band width (Hz)
for snr_db in (0, 5, 10, 15, 20, 25, 30, 40):
    obs = []
    for _ in range(40):
        g = rng.uniform(-0.05, 0.05); th = 2 * np.pi * F0 * (t + g * t ** 2 / (2 * t[-1]))
        A = 1.0; s = A * np.cos(Z * th + rng.uniform(0, 2 * np.pi)) + 0.4 * np.cos(2 * Z * th)
        sig_v2 = A ** 2 / (2 * 10 ** (snr_db / 10))               # in-band noise variance
        w = rng.standard_normal(N) * np.sqrt(sig_v2 * (FS / 2) / B)  # white noise with that variance inside the band
        e = est(s + w) - (th - th[0]); e = e[1000:-1000]; e -= e.mean(); obs.append(np.sqrt((e ** 2).mean()))
    pred = 1 / (Z * np.sqrt(2 * 10 ** (snr_db / 10)))
    out['mc'].append(dict(snr_db=snr_db, pred_deg=float(np.degrees(pred)), obs_deg=float(np.degrees(np.median(obs)))))
    print('MC', snr_db, 'dB  pred %.3f deg  obs %.3f deg' % (np.degrees(pred), np.degrees(np.median(obs))), flush=True)
# (b) PHM 2010 measured SNR
for c in ('c1', 'c4', 'c6'):
    seg = np.load(os.path.join(sys.argv[1], f'{c}_compact.npz'))['seg']; snr = []
    for i in range(seg.shape[0]):
        x = seg[i, 1, :, 0].astype('f8'); x = x - x.mean(); X = np.fft.rfft(x * np.hanning(len(x))); f = np.fft.rfftfreq(len(x), 1 / FS)
        P = np.abs(X) ** 2; band = (f >= Z * F0 - 90) & (f <= Z * F0 + 90); line = np.abs(f - Z * F0) < 3.0
        noise = band & ~line
        # remove other order-locked lines inside the band (shaft orders 2,4 at +-f0 lie outside +-90 Hz)
        snr.append(P[line].sum() / (P[noise].mean() * band.sum()))
    snr = np.array(snr); pred = np.degrees(1 / (Z * np.sqrt(2 * snr)))
    out['phm'][c] = dict(snr_db_median=float(10 * np.log10(np.median(snr))), snr_db_p5=float(10 * np.log10(np.percentile(snr, 5))),
                         pred_deg_median=float(np.median(pred)), pred_deg_p95=float(np.percentile(pred, 95)))
    print('PHM', c, out['phm'][c], flush=True)
# (c) Ottawa
ns = runpy.run_path(os.path.join(HERE, 'ottawa_tacho.py'), run_name='lib'); J = json.load(open(os.path.join(HERE, 'ott_res.json')))
jit = {r['file'][:-4]: r['jitter_rms_deg'] for r in J}
for r in sorted(jit):
    d = ns['read_mat5'](os.path.join(sys.argv[2], '1 Data collected from a healthy bearing', r + '.mat')); x = d['Channel_1'].ravel()
    fs = 200000; dec = 40; y = ns['bandpass_fft'](x, fs, 0.5, 400)[::dec]; f2 = fs / dec
    tt, at, st, cen, ridge = ns['tacholess'](x, fs)
    tg = np.arange(len(y)) / f2; phc = 2 * np.pi * np.interp(tg, tt, at)     # demodulate with the final tacholess phase
    z = ns['analytic'](y) * np.exp(-1j * phc); z = z[int(f2):-int(f2)]
    Zs = np.fft.fft(z * np.hanning(len(z))); ff = np.fft.fftfreq(len(z), 1 / f2); P = np.abs(Zs) ** 2 / (np.hanning(len(z)) ** 2).sum() / f2
    A = np.abs(np.mean(z * np.exp(-1j * np.unwrap(np.angle(np.fft.ifft(np.where(np.abs(ff) < 0.5, np.fft.fft(z), 0)))))))
    psd = np.median(P[(np.abs(ff) > 1.0) & (np.abs(ff) < 3.0)])            # noise density in the band that drives the jitter
    pred = np.degrees(np.sqrt(psd * 2.0) / A)                               # var(Im) = psd * (4 Hz) / 2
    out['ottawa'].append(dict(record=r, snr_db=float(10 * np.log10(A ** 2 / (psd * 6.0))), pred_jitter_deg=float(pred), obs_jitter_deg=float(jit[r])))
    print('OTT', r, 'pred %.2f obs %.2f' % (pred, jit[r]), flush=True)
json.dump(out, open(os.path.join(HERE, 'res_prop1.json'), 'w'), indent=1)
