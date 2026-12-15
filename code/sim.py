"""
Physics-informed digital testbed of a multi-pass poly-V pulley spinning cell.
Generates, part by part, the multi-rate process signals (vibration 8192 Hz,
spindle current 256 Hz, roller-housing temperature 2 Hz, once-per-revolution
tacho), the logged process / material / equipment variables and the
CMM-type quality labels (finished wall thickness t_w [mm], wedge filling eta [%]).
The structural causal model is known, so root causes are ground truth.
"""
import numpy as np

FS_V, FS_I, FS_T = 8192, 256, 2.0
R_REV = 32                    # revolutions in the instrumented (final) pass
N0_NOM = 720.0                # nominal spindle speed [rpm]
T_NOM_WIN = 60.0 / N0_NOM     # nominal revolution period [s]
REC_DUR = R_REV * T_NOM_WIN * 1.25   # recorded duration [s] (pass + dwell)
R_W, KT, I0 = 0.060, 1.60, 6.0       # workpiece radius [m], torque const [Nm/A], no-load current [A]
T_AMB = 25.0
ORDER_BPFO = 1.5 * 3.57       # roller-bearing outer-race order w.r.t. spindle
F_RES_B, F_RES_N, F_CHAT = 2600.0, 1850.0, 620.0

CAND = ['t0', 'H', 'f', 'dc', 'n0', 'p', 'ql', 'w', 'e', 'b']   # root-cause candidates
ROOTS = ['t0', 'H', 'f', 'dc', 'p', 'ql', 'w', 'e', 'b']        # injectable harmful roots (n0 = distractor)
# anomaly magnitudes (harmful direction), uniform in [lo, hi]
ANOM = {'t0': (-0.100, -0.070), 'H': (0.07, 0.11), 'f': (0.05, 0.08), 'dc': (0.030, 0.045),
        'n0': (70., 110.), 'p': (-1.6, -1.0), 'ql': (-2.2, -1.5), 'w': (28., 40.),
        'e': (22., 34.), 'b': (0.6, 1.0)}


def _exog(rng, k, lot_mean, wear_cycle=2500):
    z = rng.standard_normal(10)
    v = dict(t0=3.00 + 0.012 * z[0], H=lot_mean + 0.008 * z[1], f=0.80 + 0.012 * z[2],
             dc=0.002 * z[3], n0=N0_NOM + 10. * z[4], p=12.0 + 0.12 * z[5], ql=6.0 + 0.12 * z[6],
             w=max(0.0, 0.012 * (k % wear_cycle) + 2.0 * z[7]), es=max(2.0, 12. + 1.5 * z[8]),
             b=abs(0.05 * z[9]))
    return v


def _apply_anomaly(v, root, rng):
    lo, hi = ANOM[root]
    a = rng.uniform(lo, hi)
    if root == 'dc':
        a *= rng.choice([-1, 1])
    key = 'es' if root == 'e' else root
    v[key] = v[key] + a
    return v


def simulate_part(v, rng, T_start, gamma, fluct=0.015):
    """Simulate one instrumented pass. Returns dict of signals, quality and states."""
    # ---------- kinematics: spindle speed profile (constant-surface-speed ramp + droop + fluctuation)
    n_v = int(REC_DUR * FS_V)
    t = np.arange(n_v) / FS_V
    mu = 0.08 + 0.10 * np.exp(-(v['ql'] - 3.0) / 1.5)
    e_dyn = v['es'] * (1.0 + 0.35 * ((v['n0'] / N0_NOM) ** 2 - 1.0))
    r_eff = 8.0 + 0.04 * v['w']
    # per-revolution forming loop (thermal coupling); first estimate the pass duration
    T_c = T_start
    n_mean = v['n0']
    revF, revT, revMu = [], [], []
    tau_th = 8.0 / (v['ql'] / 6.0) ** 0.7
    for r in range(R_REV):
        sig = 300.0 * v['H'] * (1.0 - 0.0008 * (T_c - 60.0))
        F = 1.10 * sig * v['t0'] * np.sqrt(2 * v['f'] * r_eff) * (1.0 - 8.0 * v['dc'] / v['t0'])
        Tq = (0.30 + mu) * F * R_W
        omega = 2 * np.pi * n_mean / 60.0
        P = mu * F * omega * R_W * 0.02 + 0.30 * F * v['f'] * 1e-3 * n_mean / 60.0
        T_ss = T_AMB + 0.95 * P
        dt = 60.0 / n_mean
        T_c = T_ss + (T_c - T_ss) * np.exp(-dt / tau_th)
        revF.append(F); revT.append(T_c); revMu.append(sig)
    revF = np.array(revF); revT = np.array(revT); revSig = np.array(revMu)
    F_mean = revF.mean()
    Tq_mean = (0.30 + mu) * F_mean * R_W
    # speed profile
    phi_s = rng.uniform(0, 2 * np.pi)
    f_s = rng.uniform(0.9, 1.6)
    pass_T = R_REV * 60.0 / v['n0']
    s = np.clip(t / pass_T, 0, 1)
    ar = np.cumsum(rng.standard_normal(n_v // 256 + 2)) * 0.0006
    ar = np.interp(t, np.arange(len(ar)) * 256 / FS_V, ar)
    droop = 0.02 * (Tq_mean / 83.0)
    in_pass = (t <= pass_T * 1.02)
    n_t = v['n0'] * (1.0 + gamma * (s - 0.5) - droop * in_pass + fluct * np.sin(2 * np.pi * f_s * t + phi_s) + ar)
    theta = 2 * np.pi * np.cumsum(n_t / 60.0) / FS_V
    rev_idx = np.floor(theta / (2 * np.pi)).astype(int)
    t_rev_end = np.searchsorted(theta, 2 * np.pi * np.arange(1, R_REV + 1)) / FS_V
    t_pass_end = t_rev_end[-1]
    loading = (rev_idx < R_REV).astype(float)                # dwell after the pass: unloaded
    ri = np.clip(rev_idx, 0, R_REV - 1)
    Fr_t = revF[ri] * loading + 0.05 * F_mean * (1 - loading)
    w_cos = rng.uniform(0, 2 * np.pi, 4)
    Fr_t = Fr_t * (1.0 + 0.06 * (e_dyn / 30.0) * np.cos(theta + w_cos[0])
                   + 0.04 * (0.3 + v['w'] / 15.0) * np.cos(1.5 * theta + w_cos[1]))
    om_t = 2 * np.pi * n_t / 60.0
    om0 = 2 * np.pi * N0_NOM / 60.0
    # ---------- vibration
    A1 = 0.05 * e_dyn * (om_t / om0) ** 2
    a = A1 * np.cos(theta + w_cos[0]) + 0.15 * np.cos(2 * theta + w_cos[2])
    a += 0.35 * (Fr_t / 3544.) * (0.3 + v['w'] / 15.0) * np.cos(1.5 * theta + w_cos[1])
    a += 0.10 * (Fr_t / 3544.) * (0.3 + v['w'] / 15.0) * np.cos(3.0 * theta + w_cos[3])
    # bearing impulses at BPFO order exciting a 2.6 kHz resonance
    nb = np.floor(theta * ORDER_BPFO / (2 * np.pi))
    imp = np.zeros(n_v); idx = np.nonzero(np.diff(nb) > 0)[0] + 1
    idx = np.clip(idx + rng.integers(-3, 4, size=idx.size), 0, n_v - 1)
    imp[idx] = (0.15 + 6.0 * v['b']) * (Fr_t[idx] / 3544.)
    hlen = 128; th = np.arange(hlen) / FS_V
    h = np.exp(-th / 0.002) * np.sin(2 * np.pi * F_RES_B * th)
    a += np.convolve(imp, h)[:n_v]
    # broadband forming noise through structural resonance (friction / stick-slip)
    wn = rng.standard_normal(n_v)
    W = np.fft.rfft(wn); fr = np.fft.rfftfreq(n_v, 1 / FS_V)
    W *= 1.0 / np.sqrt(1 + ((fr - F_RES_N) / 120.0) ** 2)
    band = np.fft.irfft(W, n_v); band /= band.std() + 1e-12
    a += 0.25 * (Fr_t / 3544.) * (mu / 0.0935) ** 1.5 * band
    # feed-induced chatter at a fixed structural frequency (not order-locked)
    chat = 0.6 * np.clip((v['f'] - 0.83) / 0.03, 0, None) ** 1.5 + 0.02
    a += chat * (Fr_t / 3544.) * np.sin(2 * np.pi * (F_CHAT + 5 * rng.standard_normal()) * t + rng.uniform(0, 6.3))
    a += 0.05 * rng.standard_normal(n_v)
    # ---------- spindle current (anti-aliased decimation to 256 Hz)
    Tq_t = (0.30 + mu) * Fr_t * R_W
    i_hf = I0 + Tq_t / KT + 0.25 * rng.standard_normal(n_v)
    dec = FS_V // FS_I
    i_s = i_hf[: (n_v // dec) * dec].reshape(-1, dec).mean(1) + 0.15 * rng.standard_normal(n_v // dec)
    # ---------- temperature (contact -> housing thermocouple, lag 1.5 s, 2 Hz, 0.1 C quantisation)
    T_cont = np.interp(t, np.concatenate([[0], t_rev_end]), np.concatenate([[T_start], revT]))
    T_cont[t > t_pass_end] = revT[-1] + (T_start - revT[-1]) * 0.0
    T_sens = np.empty(n_v); y = T_start
    alpha = 1 - np.exp(-1 / (FS_V * 1.5))
    # fast recursive lag (decimated for speed)
    stp = 64; Ts_c = T_cont[::stp]; out = np.empty_like(Ts_c); y = T_start
    al = 1 - np.exp(-stp / (FS_V * 1.5))
    for j in range(len(Ts_c)):
        y += al * (Ts_c[j] - y); out[j] = y
    T_sens = np.interp(t, t[::stp], out)
    ph = rng.uniform(0, 1 / FS_T)
    t_T = np.arange(-2.0 + ph, REC_DUR, 1 / FS_T)           # includes pre-pass samples
    T_meas = np.where(t_T < 0, T_start, np.interp(t_T, t, T_sens))
    T_meas = np.round(T_meas + 0.2 * rng.standard_normal(t_T.size), 1)
    # ---------- quality (ground truth) + CMM noise
    T_bar = revT.mean(); sig_bar = revSig.mean()
    t_w = (2.40 + v['dc'] + (F_mean - 3544.) / 25000. + 0.0012 * (e_dyn - 12.) + 0.25 * (v['f'] - 0.80)
           - 0.004 * (v['p'] - 12.) + 0.0006 * (T_bar - 80.) + 0.045 * (v['t0'] - 3.0))
    Pi = ((v['p'] / 12.) ** 1.2 * (sig_bar / 300.) ** -1.5 * (v['f'] / 0.8) ** -(1.0 + v['w'] / 40.)
          * (v['t0'] / 3.) ** 2.0 * np.exp(-2.5 * (mu - 0.0935)) * (1 - 0.12 * v['b']) * (r_eff / 8.) ** -0.5
          * (1 - 0.02 * (e_dyn - 12.) / 10.))
    eta = 100. - 3.0 * np.exp(-5.0 * (Pi - 1.0))
    eta = min(eta, 99.9)
    q_true = np.array([t_w, eta])
    q_meas = q_true + np.array([0.002, 0.15]) * rng.standard_normal(2)
    states = dict(e_dyn=e_dyn, mu=mu, F_mean=F_mean, T_bar=T_bar, sig_bar=sig_bar, Pi=Pi,
                  t_pass=t_pass_end)
    return dict(vib=a.astype(np.float32), cur=i_s.astype(np.float32), tT=t_T, T=T_meas.astype(np.float32),
                theta=theta, n_t=n_t, t_rev_end=t_rev_end, q_true=q_true, q_meas=q_meas,
                states=states, T_end=revT[-1])


def logged_vars(v, st, lot_mean, rng):
    """PLC / certificate / condition-monitoring logs available to root-cause analysis."""
    z = rng.standard_normal(10)
    return np.array([v['t0'] + 0.003 * z[0], lot_mean + 0.004 * z[1], v['f'] + 0.002 * z[2],
                     v['dc'] + 0.001 * z[3], v['n0'] + 1.0 * z[4], v['p'] + 0.02 * z[5],
                     v['ql'] + 0.03 * z[6], v['w'] + 1.5 * z[7], st['e_dyn'] + 0.5 * z[8],
                     v['b'] + 0.02 * z[9]])


def stream(n_parts, seed, anom_rate=0.10, gamma_max=0.16, fluct=0.015, schedule=None,
           k_offset=0, lot_size=60, callback=None):
    """Simulate a production stream. schedule: optional list of root-cause tuples per part."""
    rng = np.random.default_rng(seed)
    T_prev = 45.0
    lot_mean = 1.0 + 0.02 * rng.standard_normal()
    for i in range(n_parts):
        k = i + k_offset
        if k % lot_size == 0:
            lot_mean = 1.0 + 0.02 * rng.standard_normal()
        v = _exog(rng, k, lot_mean)
        if schedule is not None:
            roots = schedule[i]
        else:
            roots = (str(rng.choice(ROOTS)),) if rng.random() < anom_rate else ()
        for r in roots:
            v = _apply_anomaly(v, r, rng)
        T_start = T_AMB + (T_prev - T_AMB) * np.exp(-20.0 / 60.0) + 0.5 * rng.standard_normal() + \
            (40.0 * (1 - np.exp(-20.0 / 60.0)))
        gamma = rng.uniform(-gamma_max, gamma_max)
        out = simulate_part(v, rng, T_start, gamma, fluct)
        T_prev = out['T_end']
        out['log'] = logged_vars(v, out['states'], lot_mean, rng)
        out['roots'] = roots
        out['k'] = k
        out['exog'] = v
        out['gamma'] = gamma
        yield callback(out) if callback else out
