"""
A small value network for sparse board features, written with Numba so that several
self-play games can learn at the same time on a normal CPU (Hogwild SGD).

    sparse input -> H1 (ReLU) -> H2 (ReLU) -> K outputs (sigmoid or linear)

The weights are plain float32 arrays: (W1, b1, W2, b2, W3, b3). W is stored
[from, to], so an active input only touches one row.
"""
import numpy as np
from numba import njit

SPEC = dict(cache=True, fastmath=True, nogil=True)


def init(n_in, h1, h2, k, seed=1, out_bias=0.0):
    r = np.random.default_rng(seed)
    f = np.float32
    return (r.normal(0, 0.12, (n_in, h1)).astype(f), np.zeros(h1, f),
            (r.normal(0, 1, (h1, h2)) * np.sqrt(2 / h1)).astype(f), np.zeros(h2, f),
            (r.normal(0, 0.05, (h2, k))).astype(f), np.full(k, out_bias, f))


@njit(**SPEC)
def forward(w, idx, val, m, h1, h2, out, sig):
    W1, b1, W2, b2, W3, b3 = w
    n1, n2, k = b1.size, b2.size, b3.size
    for j in range(n1):
        h1[j] = b1[j]
    for t in range(m):
        i, v = idx[t], val[t]
        for j in range(n1):
            h1[j] += v * W1[i, j]
    for j in range(n2):
        h2[j] = b2[j]
    for i in range(n1):
        v = h1[i]
        if v > 0:
            for j in range(n2):
                h2[j] += v * W2[i, j]
        else:
            h1[i] = 0
    for j in range(k):
        out[j] = b3[j]
    for i in range(n2):
        v = h2[i]
        if v > 0:
            for j in range(k):
                out[j] += v * W3[i, j]
        else:
            h2[i] = 0
    if sig:
        for j in range(k):
            out[j] = 1 / (1 + np.exp(-out[j]))


@njit(**SPEC)
def update(w, idx, val, m, target, lr, h1, h2, out, d2, d1, sig):
    """One SGD step towards target. Cross-entropy (sigmoid) or squared error (linear): same gradient."""
    forward(w, idx, val, m, h1, h2, out, sig)
    W1, b1, W2, b2, W3, b3 = w
    n1, n2, k = b1.size, b2.size, b3.size
    err = np.float32(0)
    for j in range(k):
        out[j] = target[j] - out[j]
        err += out[j] * out[j]
        out[j] *= lr
    for i in range(n2):
        s = np.float32(0)
        if h2[i] > 0:
            for j in range(k):
                s += W3[i, j] * out[j]
                W3[i, j] += h2[i] * out[j]
        d2[i] = s
    for j in range(k):
        b3[j] += out[j]
    for i in range(n1):
        s = np.float32(0)
        if h1[i] > 0:
            v = h1[i]
            for j in range(n2):
                s += W2[i, j] * d2[j]
                W2[i, j] += v * d2[j]
        d1[i] = s
    for j in range(n2):
        b2[j] += d2[j]
    for t in range(m):
        i, v = idx[t], val[t]
        for j in range(n1):
            W1[i, j] += v * d1[j]
    for j in range(n1):
        b1[j] += d1[j]
    return err


def save_bin(path, w):
    """float32 little-endian, in the order of the tuple (what the web and Android apps read)."""
    np.concatenate([x.ravel() for x in w]).astype('<f4').tofile(path)


def load_bin(path, n_in, h1, h2, k):
    f = np.fromfile(path, '<f4').astype(np.float32)
    out, p = [], 0
    for shape in [(n_in, h1), (h1,), (h1, h2), (h2,), (h2, k), (k,)]:
        n = int(np.prod(shape)); out.append(f[p:p + n].reshape(shape).copy()); p += n
    assert p == f.size
    return tuple(out)
