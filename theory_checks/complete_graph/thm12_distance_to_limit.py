"""Theorem 12, part 3 (distance of the Pareto set of K_N from the limit curve; Section 4.3, Appendix B.5).

Paper statement covered: "Computed: N(eta - eta*(p)) over the Pareto points lies in [-0.385, 0.488] at
N = 30 and [-0.376, 0.673] at N = 300, so the proved constants have the right order but are loose."

For each N the script computes the exact front of K_N (f(k) = k), evaluates the limit curve
eta*(p) = 1 - 2p + h(p) at each Pareto point's p, and prints the range of N(eta - eta*(p)). It also prints
the relative hypervolume loss of the supported set, with reference point (1,1) in normalised coordinates
(the L_N of Proposition 15).

Run:
    python theory_checks/complete_graph/thm12_distance_to_limit.py [N ...]      (default 30 60 300; about 1 s)
Expected output:
    N=30: N*(eta - eta*(p)) in [-0.385, 0.488];  relative HV loss 0.03948
    N=60: N*(eta - eta*(p)) in [-0.380, 0.575];  relative HV loss 0.03935
    N=300: N*(eta - eta*(p)) in [-0.376, 0.673];  relative HV loss 0.03860
"""
import os, sys
import numpy as np
from math import comb
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "exact"))
from kn_dp import kn_best_dp

def hstar(qq):
    qq = np.clip(qq, 1e-15, 1); kk = np.floor(1/qq + 1e-12); uu = (kk + np.sqrt(np.maximum(kk*((kk+1)*qq - 1), 0)))/(kk*(kk+1))
    return kk*uu**3 + (1 - kk*uu)**3
for N in [int(a) for a in sys.argv[1:]] or [30, 60, 300]:
    bst = kn_best_dp(N); M = comb(N, 2); Smax = 3*comb(N, 3)
    pts = []; cur = None
    for PCv in range(M+1):
        sv = bst[PCv]
        if sv >= (1 << 61): continue
        if cur is None or sv < cur: pts.append((PCv, int(sv))); cur = sv
    P = np.array(pts, float); p = P[:, 0]/M; e = P[:, 1]/Smax
    dev = N*(e - (1 - 2*p + hstar(p)))
    # supported = on the lower hull, collinear included (exact integers)
    hl = []
    for i, (X, Y) in enumerate(pts):
        while len(hl) >= 2:
            (x1, y1), (x2, y2) = pts[hl[-2]], pts[hl[-1]]
            if (x2-x1)*(Y-y1) - (y2-y1)*(X-x1) <= 0: hl.pop()
            else: break
        hl.append(i)
    sup = set(hl)
    for a_, b_ in zip(hl[:-1], hl[1:]):
        (x1, y1), (x2, y2) = pts[a_], pts[b_]
        for i in range(a_+1, b_):
            X, Y = pts[i]
            if (x2-x1)*(Y-y1) - (y2-y1)*(X-x1) == 0: sup.add(i)
    def hv(idx):   # minimisation, reference (1,1), normalised coordinates
        Q = sorted((p[i], e[i]) for i in idx); v = 0; best = 1.0
        for j, (pp, ee) in enumerate(Q):
            nxt = Q[j+1][0] if j+1 < len(Q) else 1.0; best = min(best, ee); v += (nxt - pp)*(1 - best)
        return v
    print(f"N={N}: N*(eta - eta*(p)) in [{dev.min():.3f}, {dev.max():.3f}];  relative HV loss {1 - hv(sup)/hv(range(len(pts))):.5f}", flush=True)
