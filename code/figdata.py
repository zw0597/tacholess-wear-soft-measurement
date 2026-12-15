import numpy as np, pandas as pd
FS, F0 = 50000.0, 10400/60
x = pd.read_csv('../data/phm2010/c1/c1/c_1_150.csv', header=None, dtype=np.float32).values.astype(np.float64)
n = len(x); a = n//2 - 9231; s = x[a:a+18462]
def bp(v, lo, hi):
    X = np.fft.rfft(v); f = np.fft.rfftfreq(len(v), 1/FS); X[(f<lo)|(f>hi)] = 0; return np.fft.irfft(X, len(v))
def an(v):
    X = np.fft.fft(v); m = len(v); h = np.zeros(m); h[0] = 1; h[1:(m+1)//2] = 2; return np.fft.ifft(X*h)
tb = bp(s[:,0], 3*F0-90, 3*F0+90); ph = np.unwrap(np.angle(an(tb))); th = ph/3
inst = np.gradient(th)*FS/(2*np.pi)*60
NA = 256; nrev = int((th[-1]-th[0])//(2*np.pi))-1; ang = th[0]+2*np.pi*np.arange(nrev*NA)/NA
ti = np.interp(ang, th, np.arange(len(s))); Y = np.interp(ti, np.arange(len(s)), s[:,0]); Y -= Y.mean()
Srs = np.abs(np.fft.rfft(Y*np.hanning(len(Y))))*4/len(Y); ords = np.arange(len(Srs))/nrev
tt = np.arange(len(s))/FS; Tn = 2*np.pi*F0*tt; Yt = np.interp(2*np.pi*np.arange(nrev*NA)/NA, Tn, s[:,0]); Yt -= Yt.mean()
Sts = np.abs(np.fft.rfft(Yt*np.hanning(len(Yt))))*4/len(Yt)
k = ords <= 12.5
np.savez_compressed('figdata.npz', fx=s[:4000,0].astype('f4'), tb=tb[:4000].astype('f4'), inst=inst[::25].astype('f4'),
    ords=ords[k].astype('f4'), srs=Srs[k].astype('f4'), sts=Sts[k].astype('f4'), nrev=nrev)
print('ok', nrev, inst[2000:-2000].mean(), inst[2000:-2000].std())
