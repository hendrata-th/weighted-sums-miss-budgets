"""Numerical check of Lemma 53 (stability of fronts, Appendix D.3; used for Theorem 17, part 1) with general slopes.

Random piecewise-linear g with slopes in [-L, -l], L in [1, 3], l in [0.2, 1]: X near the graph plus dominated points;
Y = X with second coordinates moved by +-eps plus extra points each within eps of an X point; hypotheses (a)-(c) are
verified on each instance, then d_H(F(Y), Gamma) is compared with the bound (1 + 2L/l)(delta + eps).
Distances to Gamma are measured on a 2001-point grid. Evidence, not proof.

  python check_stability.py            # about 8 seconds, nothing is written; fixed seed

Expected output:
  Lemma 53: 272 instances (L in [1,3], l in [0.2,1], (a)-(c) verified); ratio d_H(F(Y),Gamma) / bound: max 0.349, median 0.105
"""
import numpy as np
rng = np.random.default_rng(11)
def make_g(L, l, k=10):
    for _ in range(10000):
        x = np.sort(np.r_[0, rng.uniform(0, 1, k - 1), 1]); s = rng.uniform(l, L, k); s = s / (s * np.diff(x)).sum()
        if s.min() >= l and s.max() <= L: return x, np.r_[1, 1 - np.cumsum(s * np.diff(x))]
    raise RuntimeError
def front_min(P):
    P = P[np.lexsort((P[:, 1], P[:, 0]))]; keep = []; best = np.inf
    for p in P:
        if p[1] < best: keep.append(p); best = p[1]
    return np.array(keep)
def dH(F, gx, gy):
    q = np.linspace(0, 1, 2001); G = np.c_[q, np.interp(q, gx, gy)]
    D = np.abs(F[:, None, :] - G[None, :, :]).max(2); return max(D.min(1).max(), D.min(0).max())
ws = []; cnt = 0
for trial in range(300):
    L = rng.uniform(1, 3); l = rng.uniform(0.2, 1)
    try: gx, gy = make_g(L, l)
    except RuntimeError: continue
    n = 200; q = rng.uniform(0, 1, n); d0 = rng.uniform(0, 0.02)
    X = np.clip(np.c_[q, np.interp(q, gx, gy)] + rng.uniform(-d0, d0, (n, 2)), 0, 1)
    X = np.r_[X, np.clip(X[:50] + rng.uniform(0, 0.1, (50, 2)), 0, 1)]
    delta = dH(front_min(X), gx, gy); eps = rng.uniform(0, 0.03)
    if 2 * (delta + eps) >= l: continue
    Y = np.clip(X + np.c_[np.zeros(len(X)), rng.choice([-eps, eps], len(X))], 0, 1)
    Y = np.r_[Y, np.clip(X[rng.integers(0, len(X), 50)] + np.c_[rng.uniform(0, 0.05, 50), -eps * np.ones(50)], 0, 1)]
    okb = np.all(np.any(np.all(X[None] <= Y[:, None] + np.r_[0, eps] + 1e-12, 2), 1))
    okc = np.all(np.any(np.all(Y[None] <= X[:, None] + np.r_[0, eps] + 1e-12, 2), 1))
    if not (okb and okc): continue
    cnt += 1; ws.append(dH(front_min(Y), gx, gy) / ((1 + 2 * L / l) * (delta + eps)))
print(f"Lemma 53: {cnt} instances (L in [1,3], l in [0.2,1], (a)-(c) verified); ratio d_H(F(Y),Gamma) / bound: max {max(ws):.3f}, median {np.median(ws):.3f}")
