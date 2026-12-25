"""Remark 4 (other indicators; Section 2.2): the additive epsilon-indicator and the approximation factors.

Paper statements covered: "On the limiting front of K_N the supported set has additive epsilon-indicator
about 0.088 (computed; attained inside the first scallop), about half of its worst stealth regret 1/6", and
"On K_N the factors are 3/2 in connectivity at the worst stealth budget and 16/9 in suspicion at the worst
damage target".

Limiting front (Theorem 12): the curve eta*(q), 0 <= q <= 1. Limiting supported set: the points
beta_k = (1/k, (1 - 1/k)^2), k >= 1, the segment {(q, (1 - q)/2): 1/2 <= q <= 1} and (0, 1).
Additive epsilon-indicator of a set A against the front F (both coordinates minimised):
    eps(A) = sup over z in F of  min over a in A of  max(a_1 - z_1, a_2 - z_2).
  1. Brute force on a grid: 20,001 front points against beta_1..beta_500, (0,1) and 2,001 points of the segment.
  2. Per gap k: for z = (q, eta*(q)) with 1/(k+1) < q < 1/k the two candidates are beta_{k+1} (cost
     (k/(k+1))^2 - eta*(q)) and beta_k (cost 1/k - q); the largest value of their minimum is where they cross,
     found by root finding for k = 2..6. The first scallop (k = 2) gives the indicator.
  3. The same indicator on the exact front of K_200 (normalised coordinates), for comparison.
  4. Approximation factors of the generous sweep: in the limit, gap by gap, (1/k)/(1/(k+1)) in connectivity
     at the worst stealth budget and (k/(k+1))^2/((k-1)/k)^2 in suspicion at the worst damage target (largest
     at k = 2: 3/2 and 16/9); and on the exact fronts of K_N, PC(B2)/(PC(B3)+1) and Susp(B3)/Susp(B2^-).

This check was written for this repository; it recomputes the values from the definitions.

Run:
    python theory_checks/complete_graph/remark4_other_indicators.py        (about 3 s; needs scipy)
Expected output (first two lines):
    grid: additive eps-indicator of the limiting supported set = 0.08785 at q = 0.41215 (eta* = 0.35659), inside (1/3, 1/2)
    gap k=2: eps = 0.087850 at q = 0.412150   (eps / (1/6) = 0.527)
"""
import math, os, sys
import numpy as np
from fractions import Fraction as Fr
from scipy.optimize import brentq
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "exact"))
from kn_dp import kn_best_dp, pareto, classify

def g(q):  # limit curve eta*(q) of Theorem 12
    if q <= 0: return 1.0
    if q >= 0.5: return (1 - q) / 2
    k = int(math.floor(1 / q))
    if abs(1 / q - k) < 1e-12: return (1 - 1 / k) ** 2
    A, B, C = k * (k + 1), -2 * k, 1 - q
    u = (-B + math.sqrt(B * B - 4 * A * C)) / (2 * A); v = 1 - k * u
    return 1 - 2 * q + k * u ** 3 + v ** 3

def eps_indicator(A, F, chunk=2000):
    """sup_z min_a max(a - z); A, F arrays of shape (n, 2). Returns the value and the index of the worst z."""
    best = np.empty(len(F))
    for i in range(0, len(F), chunk):
        z = F[i:i + chunk]
        best[i:i + chunk] = np.maximum(A[None, :, 0] - z[:, None, 0], A[None, :, 1] - z[:, None, 1]).min(1)
    return float(best.max()), int(best.argmax())

# 1. brute force on a grid
qs = np.linspace(0, 1, 20001); F = np.array([(q, g(q)) for q in qs])
seg = np.linspace(0.5, 1, 2001)
A = np.array([(1 / k, (1 - 1 / k) ** 2) for k in range(1, 501)] + [(0.0, 1.0)] + [(q, (1 - q) / 2) for q in seg])
e, i = eps_indicator(A, F)
print(f"grid: additive eps-indicator of the limiting supported set = {e:.5f} at q = {F[i, 0]:.5f} (eta* = {F[i, 1]:.5f}), "
      f"{'inside (1/3, 1/2)' if 1/3 < F[i, 0] < 1/2 else 'NOT in the first scallop'}")

# 2. gap by gap: crossing of the two candidate costs
for k in range(2, 7):
    q = brentq(lambda q: ((k / (k + 1)) ** 2 - g(q)) - (1 / k - q), 1 / (k + 1) + 1e-12, 1 / k - 1e-12, xtol=1e-14)
    print(f"gap k={k}: eps = {1 / k - q:.6f} at q = {q:.6f}" + (f"   (eps / (1/6) = {(1 / k - q) * 6:.3f})" if k == 2 else ""))

# 3. the same indicator on an exact finite front
N = 200; par = pareto(kn_best_dp(N)); sup, ext = classify(par); M = N * (N - 1) // 2; smax = par[0][1]
P = np.array(par, float) / np.array([M, smax]); e, i = eps_indicator(P[np.array(sup)], P)
print(f"K_{N} (exact front): additive eps-indicator of the supported set = {e:.5f} at (p, eta) = ({P[i, 0]:.4f}, {P[i, 1]:.4f})")

# 4. approximation factors
print("limit, gap k: factor in connectivity at the worst stealth budget, in suspicion at the worst damage target")
for k in range(2, 6):
    print(f"   k={k}: {Fr(1, k) / Fr(1, k + 1)}  {Fr(k, k + 1) ** 2 / Fr(k - 1, k) ** 2}")
def nb(N, k): q, r = divmod(N, k); return [q + 1] * r + [q] * (k - r)
def val(N, sizes): return (sum(math.comb(s, 2) for s in sizes), sum(s * math.comb(N - s, 2) for s in sizes))
for N in (50, 100, 200, 400):
    par = pareto(kn_best_dp(N)); pB2, sB2 = val(N, nb(N, 2)); pB3, sB3 = val(N, nb(N, 3))
    i2 = [j for j, (p, s) in enumerate(par) if p == pB2][0]
    print(f"K_{N}: PC(B2)/(PC(B3)+1) = {pB2 / (pB3 + 1):.4f} (-> 3/2),  Susp(B3)/Susp(B2^-) = {sB3 / par[i2 - 1][1]:.4f} (-> 16/9 = 1.7778)")
