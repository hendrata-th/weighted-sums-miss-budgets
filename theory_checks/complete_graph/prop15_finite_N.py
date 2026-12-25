"""Proposition 15 (finite N; Section 4.3, proof in Appendix C.2): the computed claims.

Paper statements covered:
  * Section 4.3: "Computed: N|L_N - L| <= 0.09 for N <= 200; for 15 <= N <= 200, L_N lies between 3.77% and
    3.96%";
  * Appendix C.2, "Computed": for 16 <= N <= 60 and N in {80, 100, 150, 200} the largest observed values are
    0.373 for (g(p) - eta)(N - 2), 0.195 for N|S_N - S|, 0.200 for N|F_N - F| and 0.089 for N|L_N - L|.

For each N the exact front of K_N (f(k) = k) is computed by the dynamic program. In normalised coordinates
with reference point (1,1): F_N = HV(front), S_N = HV(supported set), L_N = 1 - S_N / F_N. The limits are
F = 3/5 + Delta/10, S = 17/16 - Delta and L = 1 - S/F = 0.0382823999750 (Theorem 14). g = eta* is the limit
curve, and (g(p) - eta)(N - 2) is taken over the Pareto points (Lemma 40(c) bounds it by 1).

Per N the script prints rel = L_N, N_excess = N (L_N - L), hv_front = F_N and hv_sup = S_N for a few sizes,
then the extremes over the ranges of N named in the paper.

Run:
    python theory_checks/complete_graph/prop15_finite_N.py        (N = 5..200; about 6 s)
Expected output: see expected_output/prop15_finite_N.txt; the summary lines are
    L_N for 15 <= N <= 200: min 3.7687% (N = 16), max 3.9619% (N = 33)
    max N|L_N - L|: 0.0890 over 16 <= N <= 200 (N = 195); 0.0890 over 15 <= N <= 200 (N = 195); 0.1887 over 5 <= N <= 200 (N = 7)
    N|L_N - L| <= 0.09 for every 11 <= N <= 200; larger at N = [5, 6, 7, 10]
    N in 16..60 and {80, 100, 150, 200}: max (g(p)-eta)(N-2) = 0.373 (N = 200), max N|S_N-S| = 0.195 (N = 17), max N|F_N-F| = 0.200 (N = 16), max N|L_N-L| = 0.089 (N = 200)
(Proposition 15 is stated for N >= 16; the bound 0.09 is not claimed below that.)
"""
import json, os, sys
import numpy as np
from scipy.special import zeta
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "exact"))
from kn_dp import kn_best_dp, pareto, classify

def hvn(points, M, S):
    pts = sorted(points); v = 0.0
    for k, (x, y) in enumerate(pts):
        nxt = pts[k + 1][0] if k + 1 < len(pts) else M
        v += (nxt - x) * (S - y)
    return v / (M * S)
def hstar(qq):       # h(q) of Theorem 12, vectorised; eta*(q) = 1 - 2q + h(q)
    qq = np.clip(qq, 1e-15, 1); kk = np.floor(1/qq + 1e-12); uu = (kk + np.sqrt(np.maximum(kk*((kk+1)*qq - 1), 0)))/(kk*(kk+1))
    return kk*uu**3 + (1 - kk*uu)**3

L = 0.0382823999750
Delta = zeta(2.0) - zeta(3.0); F = 3/5 + Delta/10; S_ = 17/16 - Delta
print(f"Delta = {Delta:.10f}, F = {F:.10f}, S = {S_:.10f}, 1 - S/F = {1 - S_/F:.13f} (constant used: L = {L})")

R = {}
for N in range(5, 201):
    par = pareto(kn_best_dp(N)); sup, ext = classify(par)
    M = N * (N - 1) // 2; S = par[0][1]
    a = hvn(par, M, S); s = hvn([p for p, ok in zip(par, sup) if ok], M, S); rel = 1 - s / a
    P = np.array(par, float); p = P[:, 0] / M; e = P[:, 1] / S
    R[N] = dict(N=N, rel=rel, N_excess=N * (rel - L), hv_front=a, hv_sup=s, below=float(((1 - 2*p + hstar(p)) - e).max() * (N - 2)))
    if N in (16, 20, 30, 40, 60, 80, 100, 150, 200):
        print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in R[N].items() if k != "below"}), flush=True)

def arg(f, Ns, pick=max): n = pick(Ns, key=f); return f(n), n
v, n = arg(lambda n: R[n]["rel"], range(15, 201), min); w, m = arg(lambda n: R[n]["rel"], range(15, 201))
print(f"L_N for 15 <= N <= 200: min {100*v:.4f}% (N = {n}), max {100*w:.4f}% (N = {m})")
ex = lambda n: abs(R[n]["N_excess"])
print("max N|L_N - L|: " + "; ".join("%.4f over %d <= N <= 200 (N = %d)" % (arg(ex, range(lo, 201))[0], lo, arg(ex, range(lo, 201))[1]) for lo in (16, 15, 5)))
N0 = max(n for n in range(5, 201) if ex(n) > 0.09) + 1
print(f"N|L_N - L| <= 0.09 for every {N0} <= N <= 200; larger at N = {[n for n in range(5, 201) if ex(n) > 0.09]}")
Ns = list(range(16, 61)) + [80, 100, 150, 200]
c = [arg(lambda n: R[n]["below"], Ns), arg(lambda n: n * abs(R[n]["hv_sup"] - S_), Ns), arg(lambda n: n * abs(R[n]["hv_front"] - F), Ns), arg(ex, Ns)]
print("N in 16..60 and {80, 100, 150, 200}: " + ", ".join("max %s = %.3f (N = %d)" % (name, v, n) for name, (v, n) in
      zip(("(g(p)-eta)(N-2)", "N|S_N-S|", "N|F_N-F|", "N|L_N-L|"), c)))
