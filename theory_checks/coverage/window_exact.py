"""Share of the m-objective Tchebycheff window: integral formula of Lemma 60, Monte Carlo over the definition, and the
first-order term of Proposition 21.

Paper: Proposition 21 and the "Numbers." paragraph of Appendix E.2: "At PMOCO's knapsack geometry (t = 0.77,
Delta_i = 0.23 in units of the LP bound) the exact share is 0.1299, 0.0150, 0.00165 and 0.00018 for m = 2, 3, 4, 5,
and the first-order term overestimates it (0.0198 at m = 3). Both were recomputed by Monte Carlo over the definition
of W."

Window = { w in the simplex : t * max_j w_j <= min_i (t + Delta_i) w_i }   (Lemma 59(3), reference r = a - t 1).
Exact share (Lemma 60): (m-1)! * sum_j int over prod_{i != j} [1/(1+eps_i), 1] of (1 + sum v)^(-m) dv, eps_i = Delta_i / t;
the integral is itself evaluated by Monte Carlo on each box, independently of the sampling of the weights.
First order (Proposition 21): (m-1)! e_{m-1}(eps) / m^m.

  python window_exact.py               # about 4 seconds, nothing is written; fixed seed

Expected output (lines 2-4):
  m=3 t=0.77 Delta=[0.23, 0.23, 0.23]: Monte Carlo 0.01506  integral 0.01504  first order 0.01983
  m=4 ...: Monte Carlo 0.00164  integral 0.00165  first order 0.00250
  m=5 ...: Monte Carlo 0.00018  integral 0.00018  first order 0.00031
(m = 2 is the closed form W(t) of Lemma 20: 0.1299 at this geometry, see kp50_geometry.py and check_lemmas.py.)
"""
import numpy as np, math, itertools
rng = np.random.default_rng(0)

def mc(t, D, S=4_000_000):
    m = len(D); w = rng.dirichlet(np.ones(m), S)
    return float(np.mean(t * w.max(1) <= np.min(w * (t + np.asarray(D))[None, :], 1)))

def exact(t, D, S=4_000_000):
    """the integral by Monte Carlo over each box (independent of the w-sampling)"""
    m = len(D); eps = np.asarray(D) / t; tot = 0.0
    for j in range(m):
        idx = [i for i in range(m) if i != j]; lo = 1 / (1 + eps[idx]); vol = np.prod(1 - lo)
        v = lo + (1 - lo) * rng.random((S // m, m - 1)); tot += vol * np.mean((1 + v.sum(1)) ** (-m))
    return math.factorial(m - 1) * tot

def first(t, D):
    m = len(D); eps = np.asarray(D) / t
    e = sum(np.prod([eps[i] for i in range(m) if i != j]) for j in range(m))
    return math.factorial(m - 1) * e / m ** m

W2 = lambda t, d1, d2: (t * (d1 + d2) + d1 * d2) / ((2 * t + d1) * (2 * t + d2))
print('m=2 closed form vs integral:', [(round(W2(t, .23, .4), 5), round(float(exact(t, [.23, .4])), 5)) for t in (0.1, 0.77, 3.0)])
for t, D in [(0.77, [.23] * 3), (0.77, [.23] * 4), (0.77, [.23] * 5), (0.5, [.1, .3, .5]), (2.0, [.2, .2, .2, .2]), (1.0, [.05] * 3), (1.0, [.05] * 4)]:
    print(f'm={len(D)} t={t} Delta={D}: Monte Carlo {mc(t, D):.5f}  integral {exact(t, D):.5f}  first order {first(t, D):.5f}')
print('c_m = (m-1)!/m^(m-1) (equal Delta, share ~ c_m eps^(m-1)):', [(m, round(math.factorial(m - 1) / m ** (m - 1), 4)) for m in range(2, 7)])
