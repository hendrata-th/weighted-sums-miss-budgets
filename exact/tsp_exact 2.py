"""Exact bi-objective TSP Pareto front by enumeration (city 0 fixed, Heap's algorithm, each undirected tour once),
with a streaming staircase filter. Distances: D1, D2 (n x n). Returns the Pareto set sorted by len1 ascending."""
import numpy as np
from numba import njit

@njit(cache=True)
def _front(D1, D2, cap=200000):
    n = D1.shape[0]; m = n - 1
    perm = np.arange(1, n); c = np.zeros(m, np.int64)
    SA = np.empty(cap); SB = np.empty(cap); K = 0
    i = 0; first = True
    while True:
        if first:
            first = False
        else:
            while i < m and c[i] >= i:
                c[i] = 0; i += 1
            if i >= m: break
            if i % 2 == 0:
                t = perm[0]; perm[0] = perm[i]; perm[i] = t
            else:
                t = perm[c[i]]; perm[c[i]] = perm[i]; perm[i] = t
            c[i] += 1; i = 0
        if perm[0] > perm[m - 1]: continue
        a = D1[0, perm[0]] + D1[perm[m - 1], 0]; b = D2[0, perm[0]] + D2[perm[m - 1], 0]
        for k in range(m - 1):
            a += D1[perm[k], perm[k + 1]]; b += D2[perm[k], perm[k + 1]]
        # staircase: SA ascending, SB strictly descending. dominated if the last s with SA[s] <= a has SB[s] <= b
        lo = 0; hi = K
        while lo < hi:
            mid = (lo + hi) // 2
            if SA[mid] <= a: lo = mid + 1
            else: hi = mid
        p = lo - 1
        if p >= 0 and SB[p] <= b: continue
        # insert at position lo; remove points q >= lo with SB[q] >= b (dominated by (a, b))
        q = lo
        while q < K and SB[q] >= b: q += 1
        rem = q - lo
        if rem == 0:
            for r in range(K, lo, -1):
                SA[r] = SA[r - 1]; SB[r] = SB[r - 1]
            K += 1
        else:
            for r in range(lo + 1, K - rem + 1):
                SA[r] = SA[r + rem - 1]; SB[r] = SB[r + rem - 1]
            K = K - rem + 1
        SA[lo] = a; SB[lo] = b
    return SA[:K].copy(), SB[:K].copy()

def tsp_front(X):
    """X: (n, 4) coordinates in [0,1] (objective 1 uses columns 0-1, objective 2 columns 2-3), as in PMOCO."""
    X = np.asarray(X, np.float64)
    D1 = np.sqrt(((X[:, None, :2] - X[None, :, :2]) ** 2).sum(-1)); D2 = np.sqrt(((X[:, None, 2:] - X[None, :, 2:]) ** 2).sum(-1))
    A, B = _front(D1, D2)
    return [(float(x), float(y)) for x, y in zip(A, B)]
