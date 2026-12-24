"""Exact stealth-damage front of a small host by enumerating every vertex (set) partition.

Host: graph on V = {0..N-1} with adjacency matrix A (uint8, symmetric, zero diagonal).
Attack: red = host edges between different blocks of a vertex partition (Lemma 6: partition attacks suffice).
  Susp_f = sum over vertex pairs of f(red codegree),     PC_lab = sum over blocks of C(|block|, 2).
PC_lab is at least the true number of blue-connected pairs, with equality once every block induces a
connected subgraph; refining a block into its components changes no red edge, so the minimum of Susp at
each value of PC is the same for both.

exact_frontier_partitions(A, F) visits every set partition once (restricted growth strings) and returns
best[pc] = min Susp over partitions with PC_lab = pc. Practical up to N = 13 (27.6 million partitions,
about a minute per host and detector).

The four functions below are the detector table and the exact enumeration of the public solver
stealthsolve (https://github.com/hendrata-th/stealthsolve, MIT licence; identical in commit
25eb73e7a7918c1f57f8d3c4bc5fa7f494fc2ce5), copied unchanged so that this tool runs on its own.

How to run (self-test on the complete graph K_8, f(k) = k, against the block-size formulas):
    python exact/partitions/set_partitions.py
Expected output:
    K_8: 16 Pareto points, agrees with the integer-partition enumeration: True
"""
import numpy as np
from numba import njit
from math import comb


def ftable(kind, N):
    """f as a lookup table on 0..N.  'lin': k; 'sq': k^2; 'cB': C(k,B) (red K_{2,B} count)."""
    k = np.arange(N + 1, dtype=np.float64)
    if kind == "lin": return k.copy()
    if kind == "sq":  return k ** 2
    if kind[0] == "c":
        b = int(kind[1:]); return np.array([comb(int(x), b) for x in k], dtype=np.float64)
    raise ValueError(kind)


@njit(cache=True)
def build(A, lab):
    """Red matrix R (host edges between different blocks) and red codegree matrix C = R R."""
    N = A.shape[0]
    R = np.zeros((N, N), np.int8)
    for i in range(N):
        for j in range(N):
            if A[i, j] and lab[i] != lab[j]: R[i, j] = 1
    C = np.zeros((N, N), np.int32)
    for i in range(N):
        for w in range(N):
            if R[i, w]:
                for j in range(N):
                    if R[w, j]: C[i, j] += 1
    return R, C


@njit(cache=True)
def susp_pc(A, lab, F):
    """(Susp, PC_lab) of a labelling, from scratch: O(N^3)."""
    N = A.shape[0]
    R, C = build(A, lab)
    s = 0.0
    for i in range(N):
        for j in range(i + 1, N): s += F[C[i, j]]
    sizes = np.zeros(N + 1, np.int64)
    for i in range(N): sizes[lab[i]] += 1
    pc = 0
    for t in range(N + 1): pc += sizes[t] * (sizes[t] - 1) // 2
    return s, pc


@njit(cache=True)
def exact_frontier_partitions(A, F):
    """Enumerate every set partition once (restricted growth strings) and return
    best[pc] = min Susp over partitions with PC_lab = pc. The exact frontier is the running minimum."""
    N = A.shape[0]; M = N * (N - 1) // 2
    best = np.full(M + 1, np.inf)
    lab = np.zeros(N, np.int64); mx = np.zeros(N, np.int64)
    while True:
        s, pc = susp_pc(A, lab, F)
        if s < best[pc]: best[pc] = s
        i = N - 1
        while i > 0 and lab[i] == mx[i - 1] + 1: i -= 1
        if i == 0: break
        lab[i] += 1; mx[i] = max(mx[i - 1], lab[i])
        for j in range(i + 1, N):
            lab[j] = 0; mx[j] = mx[i]
    return best


if __name__ == "__main__":
    import os, sys
    HERE = os.path.dirname(os.path.abspath(__file__))
    sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "src", "graph")]
    from kn_frontier import kn_best
    from common import pareto_from_best
    N = 8
    A = (np.ones((N, N)) - np.eye(N)).astype(np.uint8)
    a = exact_frontier_partitions(A, ftable("lin", N)); b = kn_best(N, "lin")
    print(f"K_{N}: {len(pareto_from_best(a))} Pareto points, agrees with the integer-partition enumeration: {bool(np.array_equal(a, b))}")
