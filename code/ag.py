"""Minimal reverse-mode automatic differentiation on numpy (float32)."""
import numpy as np

DT = np.float32


def _unb(g, shape):
    while g.ndim > len(shape):
        g = g.sum(0)
    for i, s in enumerate(shape):
        if s == 1 and g.shape[i] != 1:
            g = g.sum(i, keepdims=True)
    return g


class T:
    __slots__ = ('data', 'grad', 'prev', 'back')

    def __init__(self, data, prev=(), back=None):
        self.data = np.asarray(data, dtype=DT)
        self.grad = None
        self.prev = prev
        self.back = back

    shape = property(lambda s: s.data.shape)

    def _acc(self, g):
        self.grad = g if self.grad is None else self.grad + g

    def backward(self):
        topo, seen = [], set()
        stack = [(self, False)]
        while stack:
            n, done = stack.pop()
            if done:
                topo.append(n); continue
            if id(n) in seen:
                continue
            seen.add(id(n)); stack.append((n, True))
            for p in n.prev:
                if id(p) not in seen:
                    stack.append((p, False))
        self.grad = np.ones_like(self.data)
        for n in reversed(topo):
            if n.back is not None and n.grad is not None:
                n.back(n.grad)
        for n in topo:                     # release the graph (breaks closure reference cycles)
            n.back = None; n.prev = ()

    # ---- arithmetic
    def __add__(a, b):
        b = b if isinstance(b, T) else T(b)
        out = T(a.data + b.data, (a, b))
        def bk(g): a._acc(_unb(g, a.shape)); b._acc(_unb(g, b.shape))
        out.back = bk; return out
    __radd__ = __add__

    def __sub__(a, b):
        b = b if isinstance(b, T) else T(b)
        return a + (-1.0) * b

    def __mul__(a, b):
        b = b if isinstance(b, T) else T(b)
        out = T(a.data * b.data, (a, b))
        def bk(g): a._acc(_unb(g * b.data, a.shape)); b._acc(_unb(g * a.data, b.shape))
        out.back = bk; return out
    __rmul__ = __mul__

    def __neg__(a): return a * (-1.0)

    def __matmul__(a, b):
        out = T(np.matmul(a.data, b.data), (a, b))
        def bk(g):
            ga = np.matmul(g, np.swapaxes(b.data, -1, -2)); gb = np.matmul(np.swapaxes(a.data, -1, -2), g)
            a._acc(_unb(ga, a.shape)); b._acc(_unb(gb, b.shape))
        out.back = bk; return out

    def __getitem__(a, idx):
        out = T(a.data[idx], (a,))
        def bk(g):
            z = np.zeros_like(a.data); np.add.at(z, idx, g); a._acc(z)
        out.back = bk; return out

    def reshape(a, *s):
        out = T(a.data.reshape(*s), (a,))
        out.back = lambda g: a._acc(g.reshape(a.shape)); return out

    def transpose(a, *ax):
        out = T(a.data.transpose(*ax), (a,)); inv = np.argsort(ax)
        out.back = lambda g: a._acc(g.transpose(*inv)); return out

    def sum(a, axis=None, keepdims=False):
        out = T(a.data.sum(axis, keepdims=keepdims), (a,))
        def bk(g):
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            a._acc(np.broadcast_to(g, a.shape).astype(DT))
        out.back = bk; return out

    def mean(a, axis=None, keepdims=False):
        n = a.data.size if axis is None else np.prod([a.shape[i] for i in np.atleast_1d(axis)])
        return a.sum(axis, keepdims) * (1.0 / n)


def exp(a):
    out = T(np.exp(a.data), (a,)); out.back = lambda g: a._acc(g * out.data); return out


def log(a):
    out = T(np.log(a.data), (a,)); out.back = lambda g: a._acc(g / a.data); return out


def sigmoid(a):
    s = 1 / (1 + np.exp(-a.data)); out = T(s, (a,)); out.back = lambda g: a._acc(g * s * (1 - s)); return out


def tanh(a):
    s = np.tanh(a.data); out = T(s, (a,)); out.back = lambda g: a._acc(g * (1 - s * s)); return out


def relu(a):
    m = a.data > 0; out = T(a.data * m, (a,)); out.back = lambda g: a._acc(g * m); return out


def gelu(a):
    x = a.data; c = np.sqrt(2 / np.pi).astype(DT)
    x2 = x * x; u = c * x * (1 + 0.044715 * x2); th = np.tanh(u)
    out = T(0.5 * x * (1 + th), (a,))
    def bk(g):
        du = c * (1 + 0.134145 * x2)
        a._acc(g * (0.5 * (1 + th) + 0.5 * x * (1 - th ** 2) * du))
    out.back = bk; return out


def softmax(a, axis=-1):
    x = a.data - a.data.max(axis, keepdims=True); e = np.exp(x); s = e / e.sum(axis, keepdims=True)
    out = T(s, (a,))
    out.back = lambda g: a._acc(s * (g - (g * s).sum(axis, keepdims=True))); return out


def layernorm(a, gam, bet, eps=1e-5):
    x = a.data; mu = x.mean(-1, keepdims=True); var = x.var(-1, keepdims=True)
    inv = 1 / np.sqrt(var + eps); xh = (x - mu) * inv
    out = T(xh * gam.data + bet.data, (a, gam, bet))
    def bk(g):
        gam._acc(_unb(g * xh, gam.shape)); bet._acc(_unb(g, bet.shape))
        gx = g * gam.data; D = x.shape[-1]
        a._acc(inv / D * (D * gx - gx.sum(-1, keepdims=True) - xh * (gx * xh).sum(-1, keepdims=True)))
    out.back = bk; return out


def concat(ts, axis=-1):
    out = T(np.concatenate([t.data for t in ts], axis), tuple(ts))
    sizes = np.cumsum([t.shape[axis] for t in ts])[:-1]
    def bk(g):
        for t, gg in zip(ts, np.split(g, sizes, axis)): t._acc(gg)
    out.back = bk; return out


# ---------------------------------------------------------------- modules
class Module:
    def params(self):
        ps = []
        for v in self.__dict__.values():
            if isinstance(v, T): ps.append(v)
            elif isinstance(v, Module): ps += v.params()
            elif isinstance(v, (list, tuple)):
                for u in v:
                    if isinstance(u, Module): ps += u.params()
                    elif isinstance(u, T): ps.append(u)
        return ps

    def n_params(self): return int(sum(p.data.size for p in self.params()))


class Linear(Module):
    def __init__(self, i, o, rng, bias=True):
        self.W = T(rng.standard_normal((i, o)) * np.sqrt(1.0 / i))
        self.b = T(np.zeros(o)) if bias else None
    def __call__(self, x):
        y = x @ self.W
        return y + self.b if self.b is not None else y


class LN(Module):
    def __init__(self, d):
        self.g = T(np.ones(d)); self.b = T(np.zeros(d))
    def __call__(self, x): return layernorm(x, self.g, self.b)


class FFN(Module):
    def __init__(self, d, h, rng):
        self.l1 = Linear(d, h, rng); self.l2 = Linear(h, d, rng)
    def __call__(self, x): return self.l2(gelu(self.l1(x)))


class MHA(Module):
    """Multi-head attention with optional additive bias (per head) and mask."""
    def __init__(self, d, nh, rng):
        self.nh, self.dk = nh, d // nh
        self.q = Linear(d, d, rng); self.k = Linear(d, d, rng); self.v = Linear(d, d, rng); self.o = Linear(d, d, rng)
        self.last_att = None
    def __call__(self, x, kv=None, bias=None, mask=None):
        kv = x if kv is None else kv
        B, Lq, D = x.shape; Lk = kv.shape[1]
        sh = lambda t, L: t.reshape(B, L, self.nh, self.dk).transpose(0, 2, 1, 3)
        q, k, v = sh(self.q(x), Lq), sh(self.k(kv), Lk), sh(self.v(kv), Lk)
        s = (q @ k.transpose(0, 1, 3, 2)) * (1.0 / np.sqrt(self.dk))
        if bias is not None: s = s + bias
        if mask is not None: s = s + T(mask)
        a = softmax(s, -1); self.last_att = a.data
        y = (a @ v).transpose(0, 2, 1, 3).reshape(B, Lq, D)
        return self.o(y)


class AdamW:
    def __init__(self, params, lr=1e-3, wd=1e-4, b1=0.9, b2=0.999, clip=1.0):
        self.p = params; self.lr, self.wd, self.b1, self.b2, self.clip = lr, wd, b1, b2, clip
        self.m = [np.zeros_like(p.data) for p in params]; self.v = [np.zeros_like(p.data) for p in params]; self.t = 0
    def step(self, lr=None):
        lr = self.lr if lr is None else lr; self.t += 1
        gn = np.sqrt(sum(float((p.grad ** 2).sum()) for p in self.p if p.grad is not None))
        sc = min(1.0, self.clip / (gn + 1e-12))
        for p, m, v in zip(self.p, self.m, self.v):
            if p.grad is None: continue
            g = p.grad * sc
            m *= self.b1; m += (1 - self.b1) * g; v *= self.b2; v += (1 - self.b2) * g * g
            mh = m / (1 - self.b1 ** self.t); vh = v / (1 - self.b2 ** self.t)
            p.data -= (lr * (mh / (np.sqrt(vh) + 1e-8) + self.wd * p.data * (p.data.ndim > 1))).astype(DT)
            p.grad = None


def take_rows(W, idx):
    """out[..., :] = W[idx[...], :]; gradient accumulated with bincount (fast scatter-add)."""
    out = T(W.data[idx], (W,))
    def bk(g):
        flat = idx.ravel(); G = g.reshape(-1, W.shape[1]); gw = np.empty_like(W.data)
        for h in range(W.shape[1]):
            gw[:, h] = np.bincount(flat, weights=G[:, h], minlength=W.shape[0])
        W._acc(gw)
    out.back = bk; return out


def conv2d(x, W, b, pad=1):
    """x (B,C,H,W) T; W (O,C,k,k) T; stride 1."""
    X = np.pad(x.data, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    B, C, Hp, Wp = X.shape; O, _, k, _ = W.shape; Ho, Wo = Hp - k + 1, Wp - k + 1
    s = X.strides
    cols = np.lib.stride_tricks.as_strided(X, (B, C, k, k, Ho, Wo), (s[0], s[1], s[2], s[3], s[2], s[3]))
    cols2 = cols.reshape(B, C * k * k, Ho * Wo)
    Wm = W.data.reshape(O, -1)
    y = np.einsum('ok,bkn->bon', Wm, cols2).reshape(B, O, Ho, Wo) + b.data[None, :, None, None]
    out = T(y, (x, W, b))
    def bk(g):
        g2 = g.reshape(B, O, -1)
        W._acc(np.einsum('bon,bkn->ok', g2, cols2).reshape(W.shape)); b._acc(g.sum((0, 2, 3)))
        gc = np.einsum('ok,bon->bkn', Wm, g2).reshape(B, C, k, k, Ho, Wo)
        gX = np.zeros_like(X)
        for i in range(k):
            for j in range(k):
                gX[:, :, i:i + Ho, j:j + Wo] += gc[:, :, i, j]
        x._acc(gX[:, :, pad:Hp - pad, pad:Wp - pad])
    out.back = bk; return out


class BN2d:
    def __init__(self, c):
        self.g = T(np.ones(c)); self.b = T(np.zeros(c)); self.rm = np.zeros(c, DT); self.rv = np.ones(c, DT); self.train = True
    def params(self): return [self.g, self.b]
    def __call__(self, x):
        if self.train:
            m = x.data.mean((0, 2, 3)); v = x.data.var((0, 2, 3))
            self.rm = 0.9 * self.rm + 0.1 * m; self.rv = 0.9 * self.rv + 0.1 * v
        else:
            m, v = self.rm, self.rv
        inv = 1 / np.sqrt(v + 1e-5); xh = (x.data - m[None, :, None, None]) * inv[None, :, None, None]
        out = T(xh * self.g.data[None, :, None, None] + self.b.data[None, :, None, None], (x, self.g, self.b))
        train = self.train
        def bk(g):
            self.g._acc((g * xh).sum((0, 2, 3))); self.b._acc(g.sum((0, 2, 3)))
            gx = g * self.g.data[None, :, None, None]
            if train:
                N = g.shape[0] * g.shape[2] * g.shape[3]
                x._acc(inv[None, :, None, None] / N * (N * gx - gx.sum((0, 2, 3), keepdims=True) - xh * (gx * xh).sum((0, 2, 3), keepdims=True)))
            else:
                x._acc(gx * inv[None, :, None, None])
        out.back = bk; return out


def amax(a, axis, keepdims=True):
    m = a.data.max(axis, keepdims=True); mask = (a.data == m); mask = mask / mask.sum(axis, keepdims=True)
    out = T(m if keepdims else m.squeeze(axis), (a,))
    def bk(g):
        gg = g if keepdims else np.expand_dims(g, axis)
        a._acc(mask * gg)
    out.back = bk; return out
