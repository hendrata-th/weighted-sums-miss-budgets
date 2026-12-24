"""Shared helpers: hosts, exact frontiers, Pareto/supported classification, hypervolume."""
import numpy as np
from fractions import Fraction

def host(N, p, rng):
    A = np.triu(rng.random((N, N)) < p, 1); return (A | A.T).astype(np.uint8)

def pareto_from_best(best):
    """best[pc] = min Susp with PC = pc (exact). Return Pareto list [(pc, susp)] sorted by pc ascending
    (min pc, min susp both)."""
    pts = [(pc, float(best[pc])) for pc in range(len(best)) if np.isfinite(best[pc])]
    par = []
    for pc, s in sorted(pts, key=lambda t: (t[0], t[1])):
        # scanning pc ascending, keep a point only if its susp is below all with smaller pc
        pass
    # standard: sort by susp ascending, keep if pc strictly smaller than last kept
    par = []
    for pc, s in sorted(pts, key=lambda t: (t[1], t[0])):
        if not par or pc < par[-1][0]: par.append((pc, s))
    return sorted(par)

def supported_mask(par):
    """Exact (rational) test: point i is supported iff some lam >= 0 makes it a minimiser of lam*s + pc
    (ties allowed). Unsupported = no lam at all."""
    P = [(Fraction(pc), Fraction(s).limit_denominator(10**6)) for pc, s in par]
    out = []
    for i, (pi, si) in enumerate(P):
        lo, hi, ok = Fraction(0), None, True
        for j, (pj, sj) in enumerate(P):
            if j == i: continue
            a, b = si - sj, pi - pj           # need lam*a + b <= 0
            if a == 0:
                if b > 0: ok = False; break
                continue
            bd = -b / a
            if a > 0: hi = bd if hi is None else min(hi, bd)
            else: lo = max(lo, bd)
        if ok and hi is not None and lo > hi: ok = False
        out.append(ok)
    return np.array(out, bool)

def staircase_hv(points, ref_pc, ref_s):
    """Hypervolume (area) dominated by a set of (pc, susp) points, both minimised, w.r.t. reference
    (ref_pc, ref_s). Points beyond the reference are clipped out."""
    pts = sorted(set((pc, s) for pc, s in points if pc < ref_pc and s < ref_s))
    hv, best_s = 0.0, ref_s
    # sweep pc ascending; region between consecutive pc values bounded by running min susp
    nd = []
    for pc, s in pts:
        if s < best_s: nd.append((pc, s)); best_s = s
    for k, (pc, s) in enumerate(nd):
        nxt = nd[k + 1][0] if k + 1 < len(nd) else ref_pc
        hv += (nxt - pc) * (ref_s - s)
    return hv

def recall(par, found, tol=1e-9):
    """For each exact Pareto point (pc*, s*), was some found point with pc <= pc* and s <= s* + tol?"""
    F = np.array(found, float) if len(found) else np.zeros((0, 2))
    hit = []
    for pc, s in par:
        hit.append(bool(len(F)) and bool(np.any((F[:, 0] <= pc) & (F[:, 1] <= s + tol))))
    return np.array(hit, bool)
