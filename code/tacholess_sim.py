import numpy as np, json
from sim import stream, FS_V, N0_NOM
def an(v):
    X = np.fft.fft(v); m = len(v); h = np.zeros(m); h[0] = 1; h[1:(m+1)//2] = 2; return np.fft.ifft(X*h)
def est(o):
    a = o['vib'].astype('f8'); n0 = o['exog']['n0']/60.0
    X = np.fft.rfft(a); f = np.fft.rfftfreq(len(a), 1/FS_V); X[(f < 0.78*n0) | (f > 1.28*n0)] = 0
    ph = np.unwrap(np.angle(an(np.fft.irfft(X, len(a))))); return ph
R = {}
for j, g in enumerate([0, 0.08, 0.16, 0.24, 0.32]):
    errs, serr = [], []
    for o in stream(30, 500 + j, gamma_max=g, fluct=0.015*g/0.16, anom_rate=0):
        th = o['theta']; ph = est(o); m = slice(4096, int(o['t_rev_end'][-1]*FS_V) - 4096)
        e = (ph - th)[m]; e = e - e.mean(); errs.append(np.sqrt((e**2).mean()))
        sp_t = np.gradient(th)*FS_V/(2*np.pi)*60; sp_e = np.gradient(ph)*FS_V/(2*np.pi)*60
        k = np.ones(819)/819; serr.append(np.sqrt(((np.convolve(sp_e-sp_t, k, 'same'))[m]**2).mean()))
    R[g] = dict(angle_rms_deg=float(np.degrees(np.mean(errs))), angle_p95_deg=float(np.degrees(np.percentile(errs, 95))), speed_rms_rpm=float(np.mean(serr)))
    print(g, R[g], flush=True)
json.dump(R, open('../results/tacholess_sim.json', 'w'), indent=1)
