"""Theorem 8 by brute force at one N: which partitions are supported; Section 4.1 (also Lemma 28).

Enumerates every integer partition of N, checks the triangle identity Susp = S_max - 2(N-2) PC + 3T on each
(Lemma 28), builds best[PC] = min Susp with all minimising partitions, and classifies the Pareto points with
the exact hull test. Prints the number of Pareto, supported and extreme points, the supported points by
family (matchings 2^j 1^(N-2j), two-block partitions, other), and then every supported point that is
extreme or in the family "other", as (PC/M, Susp/S_max, extreme?, partitions). All of them are
near-balanced, or (1, 3, ..., 3) when N = 1 mod 3.

Run:
    python theory_checks/complete_graph/thm8_enumeration.py [N]      (default N = 24; about 0.2 s; N = 40 takes 4 s)
Expected output for N = 24 (first three lines):
    identity violations: 0
    Pareto 123 supported 35 extreme 9
    Counter({'matching': 13, 'two-block': 13, 'other': 9})
"""
import os, sys
import numpy as np
from math import comb
from fractions import Fraction
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "exact"))
from kn_dp import pareto, classify
def parts(n, m=None):
    if m is None: m = n
    if n == 0: yield (); return
    for k in range(min(n, m), 0, -1):
        for p in parts(n - k, k): yield (k,) + p
N = int(sys.argv[1]) if len(sys.argv) > 1 else 24; M = comb(N, 2); Smax = N * comb(N - 1, 2)
best = {}
bad = 0
for p in parts(N):
    pc = sum(comb(s, 2) for s in p); su = sum(s * comb(N - s, 2) for s in p); T = sum(comb(s, 3) for s in p)
    if su != Smax - 2 * (N - 2) * pc + 3 * T: bad += 1
    if pc not in best or su < best[pc][0]: best[pc] = (su, [p])
    elif su == best[pc][0]: best[pc][1].append(p)
print("identity violations:", bad)
arr = np.full(M + 1, -1, np.int64)
for pc, (su, _) in best.items(): arr[pc] = su
arr[arr < 0] = np.iinfo(np.int64).max >> 2
par = pareto(arr); sup, ext = classify(par)
print("Pareto", len(par), "supported", int(np.sum(sup)), "extreme", int(np.sum(ext)))
def fam(p):
    if all(s <= 2 for s in p): return "matching"
    if len(p) <= 2: return "two-block"
    return "other"
from collections import Counter
c = Counter(); others = []
for (pc, su), s, e in zip(par, sup, ext):
    if s:
        ps = best[pc][1]; f = fam(ps[0]); c[f] += 1
        if f == "other" or e: others.append((round(pc / M, 3), round(su / Smax, 3), bool(e), ps[:2]))
print(c)
for o in others: print(o)
