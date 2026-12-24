"""Exact stealth-damage frontier on K_N for the linear detector f = k, by dynamic programming over block sizes.
In K_N a partition into blocks of sizes s_1..s_t has (Lemma 6.2, red degree of a vertex in a block of size s is N-s)
    Susp = sum_i s_i * C(N - s_i, 2),     PC = sum_i C(s_i, 2),
so both objectives are separable over blocks. best[c] = min Susp over partitions with PC = c is an unbounded-knapsack
DP over (vertices used, PC): O(N * C(N,2) * N) time. Every Pareto point (supported or not) is recovered exactly.
Supported / extreme supported are decided with exact integer arithmetic on the lower convex hull."""
import sys, json, time, numpy as np
from numba import njit

@njit(cache=True)
def kn_best_dp(N):
    M = N * (N - 1) // 2
    INF = np.int64(1) << 62
    D = np.full((N + 1, M + 1), INF, np.int64); D[0, 0] = 0
    for s in range(1, N + 1):
        g = s * ((N - s) * (N - s - 1) // 2); c = s * (s - 1) // 2
        for n in range(s, N + 1):
            src = D[n - s]; dst = D[n]
            for pc in range(c, M + 1):
                v = src[pc - c]
                if v < INF:
                    v += g
                    if v < dst[pc]: dst[pc] = v
    return D[N]

def pareto(best):
    """Pareto points (pc, susp), both minimised, pc ascending."""
    par = []; cur = None
    INF = np.int64(1) << 62
    for pc in range(len(best)):
        s = int(best[pc])
        if s >= INF: continue
        if cur is None or s < cur: par.append((pc, s)); cur = s
    return par

def classify(par):
    """Exact lower convex hull of the Pareto staircase. Returns (supported mask, extreme mask)."""
    hull = []                                   # indices of hull vertices (strictly convex, collinear removed)
    for i, (x, y) in enumerate(par):
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = par[hull[-2]], par[hull[-1]]
            if (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1) <= 0: hull.pop()   # not a strict left turn
            else: break
        hull.append(i)
    ext = np.zeros(len(par), bool); ext[hull] = True
    sup = ext.copy()
    for a, b in zip(hull[:-1], hull[1:]):          # points on a hull edge (collinear) are supported, not extreme
        (x1, y1), (x2, y2) = par[a], par[b]
        for i in range(a + 1, b):
            x, y = par[i]
            if (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1) == 0: sup[i] = True
    return sup, ext

def hv(points, ref):
    pts = sorted(points); v = 0.0; best_s = ref[1]
    nd = [(x, y) for x, y in pts]
    for k, (x, y) in enumerate(nd):
        nxt = nd[k + 1][0] if k + 1 < len(nd) else ref[0]
        v += (nxt - x) * (ref[1] - y)
    return v

def stats(N):
    t = time.time(); best = kn_best_dp(N); par = pareto(best); sup, ext = classify(par)
    M = N * (N - 1) // 2; smax = par[0][1]
    ref = (M + 1, smax + 1)
    hv_all = hv(par, ref); hv_sup = hv([p for p, ok in zip(par, sup) if ok], ref)
    return dict(N=N, n=len(par), n_sup=int(sup.sum()), n_ext=int(ext.sum()), n_uns=int((~sup).sum()),
                frac_uns=float((~sup).mean()), hv_loss_rel=1 - hv_sup / hv_all, secs=time.time() - t), par, sup, ext

if __name__ == "__main__":
    Ns = [int(x) for x in sys.argv[1:]] or [10, 20, 40, 60, 80, 100, 140, 200, 280, 400]
    out = []
    for N in Ns:
        st, par, sup, ext = stats(N); out.append(st); print(json.dumps(st), flush=True)
        json.dump(dict(par=par, sup=sup.tolist(), ext=ext.tolist()), open(f"front_N{N}.json", "w"))
    json.dump(out, open("kn_dp_stats.json", "w"), indent=1)
