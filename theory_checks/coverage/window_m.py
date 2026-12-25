"""Tchebycheff coverage window in m objectives: Monte Carlo share at PMOCO's knapsack geometry and its scaling.

Paper: Proposition 21 (Section 6.2): "PMOCO's two-objective knapsack box (t = 0.77, Delta_i = 0.23) gives a share of
13%, 1.5%, 0.17% and 0.018% for m = 2, 3, 4, 5", and Pr(W) = m!/m^m eps^(m-1) (1 + O(eps)) for equal ranges
(m!/m^m = 0.5, 0.222, 0.094 for m = 2, 3, 4).

Maximisation, reference r = a - t*1 below the box prod [a_i, b_i].
Window (weights whose ray r + s*(1/w) meets the box) = { w : t * max_i w_i <= min_i (t + Delta_i) w_i }.
Monte Carlo share of the window under uniform (flat Dirichlet) weights, 2,000,000 samples; m = 2 is checked against
W(t) of Lemma 20. This script prints four decimals; window_exact.py and check_lemmas.py give five.

  python window_m.py                   # about 2 seconds, nothing is written; fixed seed

Expected output: window share 0.1296, 0.0151, 0.0016, 0.0002 for m = 2, 3, 4, 5, and share / eps^(m-1) approaching
0.5, 0.222, 0.094 as eps falls.
"""
import numpy as np
rng = np.random.default_rng(0); S = 2_000_000
def share(m, t, D):
    w = rng.dirichlet(np.ones(m), S); D = np.broadcast_to(np.asarray(D, float), (m,))
    return float(np.mean(t * w.max(1) <= (np.minimum.reduce([(t + D[i]) * w[:, i] for i in range(m)]))))
W2 = lambda t, d1, d2: (t * (d1 + d2) + d1 * d2) / ((2 * t + d1) * (2 * t + d2))
print("m=2 check:", [(t, round(share(2, t, 0.23), 4), round(W2(t, .23, .23), 4)) for t in (0.1, 0.77, 3.0)])
print("PMOCO-like geometry t = 0.77, Delta = 0.23 (ratio bound 1 + Delta/t = 1.30):")
for m in (2, 3, 4, 5): print(f"  m={m}: window share {share(m, 0.77, 0.23):.4f}")
print("small eps = Delta/t: share / eps^(m-1)")
for m in (2, 3, 4):
    print(" ", m, [(e, round(share(m, 1.0, e) / e ** (m - 1), 3)) for e in (0.2, 0.1, 0.05)])
