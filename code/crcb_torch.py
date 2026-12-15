"""PyTorch cross-check of the CNN-ResNet-CBAM-BiGRU reimplementation (Sun et al., Sensors 2026) on PHM 2010.

Same protocol as crcb.py (NumPy engine): leave-one-tool-out over C1/C4/C6, the 238 multi-domain features of
feat2.py arranged as a 1x7x34 map, chronological 80/20 train/validation split of the labelled cuts of each
development tool, Adam (lr 1e-3), batch 100, MSE loss, best validation epoch kept, 500 epochs as published.

usage: python crcb_torch.py [--frac 1.0] [--seeds 0 1 2 3 4] [--epochs 500]
Features are read from ../features/<tool>_feat.npz and ../features/<tool>_feat2.npz (relative to this file).
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
FEAT = os.path.join(HERE, '..', 'features')
OUT = os.path.join(HERE, '..', 'results')
TOOLS = ['c1', 'c4', 'c6']


def load(tool):
    d = np.load(os.path.join(FEAT, f'{tool}_feat.npz')); e = np.load(os.path.join(FEAT, f'{tool}_feat2.npz'))
    a = e['p34'].astype('f8')
    a = np.where(np.abs(a) > 1e3, np.sign(a) * np.log1p(np.abs(a)), a)   # same compression as crcb.py
    return a, d['wear'].mean(1).astype('f8')


class Res(nn.Module):
    def __init__(s, i, o):
        super().__init__()
        s.c1, s.b1 = nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o)
        s.c2, s.b2 = nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o)
        s.sk = nn.Conv2d(i, o, 1) if i != o else nn.Identity()

    def forward(s, x):
        h = torch.relu(s.b1(s.c1(x))); h = s.b2(s.c2(h)); return torch.relu(h + s.sk(x))


class CBAM(nn.Module):
    def __init__(s, c, r=16):
        super().__init__()
        m = max(1, c // r); s.mlp = nn.Sequential(nn.Linear(c, m), nn.ReLU(), nn.Linear(m, c))
        s.sp = nn.Conv2d(2, 1, 7, padding=3)

    def forward(s, x):
        a = torch.sigmoid(s.mlp(x.mean((2, 3))) + s.mlp(x.amax((2, 3))))[:, :, None, None]
        x = x * a
        sm = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)
        return x * torch.sigmoid(s.sp(sm))


class CRCB(nn.Module):
    def __init__(s, hid=64):
        super().__init__()
        s.stem = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU())
        s.r1, s.cb, s.r2 = Res(16, 16), CBAM(16), Res(16, 1)
        s.gru = nn.GRU(7, hid, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        s.fc = nn.Linear(2 * hid, 1)

    def forward(s, X):                                   # X (B, 7, 34)
        h = s.r2(s.cb(s.r1(s.stem(X[:, None]))))        # (B, 1, 7, 34)
        seq = h[:, 0].transpose(1, 2)                    # (B, 34, 7): 34 steps, input size 7
        _, hn = s.gru(seq)                               # hn (4, B, hid)
        return s.fc(torch.cat([hn[-2], hn[-1]], 1))[:, 0]


def run(test, seed, epochs, frac, bs=100, lr=1e-3):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    data = {t: load(t) for t in TOOLS}
    Xtr, Ytr, Xva, Yva = [], [], [], []
    for t in TOOLS:
        if t == test: continue
        X, y = data[t]; nt = int(round(315 * frac)); n = int(round(0.8 * nt))
        Xtr.append(X[:n]); Ytr.append(y[:n]); Xva.append(X[n:nt]); Yva.append(y[n:nt])
    Xtr, Ytr, Xva, Yva = map(np.concatenate, (Xtr, Ytr, Xva, Yva))
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9; ym, ys = Ytr.mean(), Ytr.std()
    f = lambda a: torch.tensor(((a - mu) / sd).reshape(len(a), 7, 34), dtype=torch.float32)
    Xt, Yt, Xv = f(Xtr), torch.tensor((Ytr - ym) / ys, dtype=torch.float32), f(Xva)
    m = CRCB(); opt = torch.optim.Adam(m.parameters(), lr=lr); best = (np.inf, None, -1)
    for e in range(epochs):
        m.train(); perm = rng.permutation(len(Xt))
        for i in range(0, len(Xt), bs):
            idx = torch.tensor(perm[i:i + bs]); opt.zero_grad()
            loss = ((m(Xt[idx]) - Yt[idx]) ** 2).mean(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            v = float(np.sqrt(((m(Xv).numpy() * ys + ym - Yva) ** 2).mean()))
        if v < best[0]: best = (v, {k: w.clone() for k, w in m.state_dict().items()}, e)
    m.load_state_dict(best[1]); m.eval()
    X, y = data[test]
    with torch.no_grad(): p = m(f(X)).numpy() * ys + ym
    return dict(test=test, seed=seed, frac=frac, epochs=epochs, best_epoch=best[2],
                rmse=float(np.sqrt(((p - y) ** 2).mean())), mae=float(np.abs(p - y).mean()),
                n_params=int(sum(q.numel() for q in m.parameters())), pred=p.tolist())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--frac', type=float, default=1.0)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--epochs', type=int, default=500)
    a = ap.parse_args(); torch.set_num_threads(4)
    res = []
    for t in TOOLS:
        for s in a.seeds:
            t0 = time.time(); r = run(t, s, a.epochs, a.frac); r['time_s'] = time.time() - t0; res.append(r)
            print(f"{t} seed {s} f={a.frac}: RMSE {r['rmse']:.2f} MAE {r['mae']:.2f} best_ep {r['best_epoch']} "
                  f"params {r['n_params']} {r['time_s']:.0f}s", flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, f'crcb_torch_f{a.frac}.json'), 'w'))
    per = {t: [r['rmse'] for r in res if r['test'] == t] for t in TOOLS}
    for t in TOOLS: print(t, 'mean %.2f std %.2f' % (np.mean(per[t]), np.std(per[t])))
    print('mean over tools %.2f' % np.mean([np.mean(v) for v in per.values()]))
