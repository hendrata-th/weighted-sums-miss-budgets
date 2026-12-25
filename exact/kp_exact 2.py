"""Exact bi-objective 0/1 knapsack Pareto front by dynamic programming over (weight, value1, value2) states with
3-D dominance pruning (Nemhauser-Ullmann style). Returns the 2-D front (max v1, max v2)."""
import numpy as np
from numba import njit

@njit(cache=True)
def _prune(o, A, B):
    """o: order by W asc, then A desc, then B desc. Keep states not dominated (W <=, A >=, B >=)."""
    n = len(o); keep = np.zeros(n, np.bool_)
    sa = np.empty(n); sb = np.empty(n); h = 0          # staircase: A ascending, B descending
    for t in range(n):
        k = o[t]; a = A[k]; b = B[k]
        lo, hi = 0, h                                   # first index with sa >= a
        while lo < hi:
            m = (lo + hi) // 2
            if sa[m] < a: lo = m + 1
            else: hi = m
        if lo < h and sb[lo] >= b: continue             # dominated (lower-or-equal weight seen earlier)
        keep[k] = True
        # remove staircase points with sa <= a and sb <= b (just before position lo, plus an equal-a one at lo)
        r = lo
        if r < h and sa[r] == a: r += 1
        l = lo
        while l > 0 and sb[l - 1] <= b: l -= 1
        # replace sa[l:r] by (a, b)
        shift = 1 - (r - l)
        if shift > 0:
            for i in range(h - 1, r - 1, -1): sa[i + shift] = sa[i]; sb[i + shift] = sb[i]
        elif shift < 0:
            for i in range(r, h): sa[i + shift] = sa[i]; sb[i + shift] = sb[i]
        sa[l] = a; sb[l] = b; h += shift
    return keep

def kp_front(w, v1, v2, cap):
    W = np.zeros(1); A = np.zeros(1); B = np.zeros(1)
    for j in np.argsort(-((v1 + v2) / w)):              # item order only affects speed
        m = W + w[j] <= cap + 1e-12
        W = np.concatenate([W, W[m] + w[j]]); A = np.concatenate([A, A[m] + v1[j]]); B = np.concatenate([B, B[m] + v2[j]])
        k = _prune(np.lexsort((-B, -A, W)), A, B); W, A, B = W[k], A[k], B[k]
    o = np.lexsort((-B, -A)); P = []; best = -np.inf     # 2-D front: max A, max B -> as minimisation (-A, -B)
    for i in o:
        if B[i] > best + 1e-12: P.append((-float(A[i]), -float(B[i]))); best = B[i]
    return sorted(P), len(W)

