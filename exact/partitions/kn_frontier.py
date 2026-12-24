"""Exact stealth-damage front of the complete host K_N by enumerating integer partitions (block sizes only).

In K_N a pair inside a block of size s has red codegree N - s, and a pair across blocks of sizes s, t has
N - s - t. Blocks are cliques, so PC = sum C(s,2), and Susp_f depends only on the multiset of block sizes.
Enumerating the integer partitions of N therefore gives the exact front for any detector f; here f(k) = k
("lin"), k^2 ("sq") and C(k,3) ("c3"). (For f(k) = k the dynamic program exact/kn_dp.py reaches far larger N.)

For each detector and each N the script prints one JSON line: the number of Pareto points n, the number and
share of unsupported points, and the hypervolume lost by keeping only the supported points, relative to the
full hypervolume (hv_loss_rel) and to the bounding box (hv_loss_box), reference point (C(N,2)+1, Susp_max+1).
Supported points are decided in exact rational arithmetic. data/kn/kn_notch.json is the output for N_max = 56.

Run:
    python exact/partitions/kn_frontier.py [N_max] [--out file.json]      (N = 6, 8, ..., 24, 28, 32, ..., N_max;
                                                    default N_max = 56: about 35 s; N_max = 40: about 5 s)
Expected output (the line for f(k) = k, N = 56):
    {"n": 623, "n_uns": 540, "frac_uns": 0.8667736757624398, "hv_loss_rel": 0.03932801173329903, "hv_loss_box": 0.025173385048544623, "N": 56, "kind": "lin"}
"""
import sys, json, numpy as np
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "graph"))
from common import pareto_from_best, supported_mask, staircase_hv
from math import comb

def fval(kind, k):
    if kind == "lin": return k
    if kind == "sq": return k * k
    return comb(k, int(kind[1:]))

def partitions(n, maxp=None):
    if maxp is None: maxp = n
    if n == 0: yield (); return
    for p in range(min(n, maxp), 0, -1):
        for rest in partitions(n - p, p): yield (p,) + rest

def kn_best(N, kind):
    M = N * (N - 1) // 2; best = np.full(M + 1, np.inf)
    f = [fval(kind, k) for k in range(N + 1)]
    for P in partitions(N):
        pc = sum(s * (s - 1) // 2 for s in P)
        sus = sum(s * (s - 1) // 2 * f[N - s] for s in P)
        k = len(P)
        for i in range(k):
            for j in range(i + 1, k): sus += P[i] * P[j] * f[N - P[i] - P[j]]
        if sus < best[pc]: best[pc] = sus
    return best

def notch_stats(par, sup, M, smax):
    """par sorted by pc ascending. Returns unsupported fraction and hypervolume loss of the supported subset,
    normalised by the bounding box M*smax and by the full hypervolume."""
    sup = np.array(sup); ref = (M + 1, smax + 1)
    hv_all = staircase_hv(par, *ref); hv_sup = staircase_hv([p for p, ok in zip(par, sup) if ok], *ref)
    return dict(n=len(par), n_uns=int((~sup).sum()), frac_uns=float((~sup).mean()),
                hv_loss_rel=1 - hv_sup / hv_all, hv_loss_box=(hv_all - hv_sup) / (ref[0] * ref[1]))

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("N_max", type=int, nargs="?", default=56); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = []
    for kind in ["lin", "sq", "c3"]:
        for N in list(range(6, min(a.N_max, 24) + 1, 2)) + list(range(28, a.N_max + 1, 4)):
            best = kn_best(N, kind); M = N * (N - 1) // 2
            par = pareto_from_best(best); sup = supported_mask(par)
            st = notch_stats(par, sup, M, float(best[0])); st.update(N=N, kind=kind); out.append(st)
            print(json.dumps(st), flush=True)
    if a.out: json.dump(out, open(a.out, "w"), indent=1)
