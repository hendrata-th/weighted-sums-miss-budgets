"""Proposition 2 in the general form used by the knapsack and TSP tables (Appendix A.1, "Other reference
points"), and Lemma 23 (the worst budget is a Pareto budget).

Box [0,rho]^2, values truncated at rho, empty minima charged rho:
    HV_rho(F) - HV_rho(A) = int_0^rho r_1 = int_0^rho r_2
for any finite A whose values are weakly dominated by values of F. Exact rational arithmetic.
Instances: the 40 knapsack test instances with 50 items and their exact fronts (data/kp/kp50_fronts.json),
maximisation turned into minimisation and normalised by the front's ideal and nadir. Test sets A per
instance: the supported set, 5 random subsets of the front, and 5 random sets of dominated points (front
values pushed away by random amounts, some beyond the box); rho in {1, 1.1}.

Run:
    python theory_checks/complete_graph/prop2_hv_identity_knapsack.py [fronts.json]     (about 6 s)
Expected output:
    40 instances, 880 (instance, set, rho) cases, rho in {1, 1.1}: identity exact in every case (max |diff| = 0);
    worst regret over all budgets = max over Pareto budgets in every case
"""
import json, os, random, sys
from fractions import Fraction as Fr
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "kp", "kp50_fronts.json")
D = json.load(open(path))

def clip(p, rho): return (min(p[0], rho), min(p[1], rho))
def t(B, b, rho):  # min z1 over B with z2 <= b, else rho
    v = [x for x, y in B if y <= b]; return min(v) if v else rho
def s(B, a, rho):  # min z2 over B with z1 <= a, else rho
    v = [y for x, y in B if x <= a]; return min(v) if v else rho
def integral(f, A, F, coord, rho):
    cuts = sorted(set([Fr(0), rho] + [p[coord] for p in A + F if p[coord] < rho]))
    return sum((f(A, lo, rho) - f(F, lo, rho)) * (hi - lo) for lo, hi in zip(cuts[:-1], cuts[1:]))
def hv(B, rho):
    cuts = sorted(set([Fr(0), rho] + [x for x, y in B if x < rho]))
    return sum((rho - s(B, lo, rho)) * (hi - lo) for lo, hi in zip(cuts[:-1], cuts[1:]))

rng = random.Random(0); worst = Fr(0); n_sets = 0
for k, inst in enumerate(D):
    P = [(-Fr(a), -Fr(b)) for a, b in inst["pareto"]]           # maximisation -> minimisation, exact
    lo = (min(p[0] for p in P), min(p[1] for p in P)); hi = (max(p[0] for p in P), max(p[1] for p in P))
    P = [((x - lo[0]) / (hi[0] - lo[0]), (y - lo[1]) / (hi[1] - lo[1])) for x, y in P]
    sup = inst["supported"]
    sets = [[p for p, q in zip(P, sup) if q]]
    sets += [rng.sample(P, rng.randint(1, len(P))) for _ in range(5)]
    sets += [[(x + Fr(rng.randint(0, 30), 100), y + Fr(rng.randint(0, 30), 100)) for x, y in rng.sample(P, rng.randint(1, len(P)))] for _ in range(5)]
    for rho in (Fr(1), Fr(11, 10)):
        F = [clip(p, rho) for p in P]
        for A in sets:
            A = [clip(p, rho) for p in A]
            d = hv(F, rho) - hv(A, rho); i1 = integral(t, A, F, 1, rho); i2 = integral(s, A, F, 0, rho)
            worst = max(worst, abs(d - i1), abs(d - i2)); n_sets += 1
            assert d == i1 == i2, (k, float(d), float(i1), float(i2))
            # sup over all budgets in [0, rho] equals the max over budgets at Pareto values (Lemma 23)
            cuts = sorted(set([Fr(0), rho] + [p[1] for p in A + F if p[1] <= rho]))
            sup_all = max(t(A, b, rho) - t(F, b, rho) for b in cuts)
            sup_par = max(t(A, y, rho) - t(F, y, rho) for x, y in F)
            assert sup_all == sup_par, (k, float(sup_all), float(sup_par))
print(f"{len(D)} instances, {n_sets} (instance, set, rho) cases, rho in {{1, 1.1}}: identity exact in every case (max |diff| = {worst}); worst regret over all budgets = max over Pareto budgets in every case")
