"""Karate club: certified lower bounds on the generous sweep's stealth regret at every budget Susp <= 11, from the
two exact pieces of the front (f(k) = k).

Paper: Section 7.6 and Table 12 ("exact MIP pieces for Susp <= 11 and Susp >= 56"; 23.0% at Susp <= 10), Appendix G.2
("The sweep's regret on the karate club is already 15% at Susp <= 7 and 20% at Susp <= 9"). The self-contained proof
of the 23.0% (Proposition 24) is karate_onesolve.py; this script is the longer route through the exact walks.

F_lo = every Pareto value with Susp <= 11 (karate_low.json, from karate_low.py --full) and F_hi = every Pareto value
with Susp >= 56 (karate_high.json, from exact/grid_exact.py); every solve behind both was proved optimal. A value that
is supported in the true front is supported in every subset of the front that contains it (Lemma 5). So the sweep's
best answer at a budget b <= 11 is at least the smallest PC over the values of F_lo with Susp <= b that are supported
in F_hi u F_lo, while the optimum at b is exact from F_lo.

  python karate_cert.py                # under a second, nothing is written
  python karate_cert.py --low my_karate_low.json

Expected output: regret >= 86/561 = 15.3% at Susp <= 7, 113/561 = 20.1% at Susp <= 9, 129/561 = 23.0% at Susp <= 10,
and "certified lower bound on worst stealth regret: 23.0% at budget 10".
"""
import os, sys, json, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "exact"))
DATA = os.path.join(ROOT, "data")
from kn_dp import classify

ap = argparse.ArgumentParser()
ap.add_argument("--low", default=os.path.join(HERE, "karate_low.json"), help="output of karate_low.py --full")
ap.add_argument("--high", default=os.path.join(HERE, "karate_high.json"), help="the piece with Susp >= 56")
a = ap.parse_args()

low = json.load(open(a.low)); high = json.load(open(a.high))["front"]
hi = [(p["pc"], float(p["susp"])) for p in high]
lo = [(p["pc"], float(p["susp"])) for p in low]
assert all(s >= 56 for _, s in hi) and all(s <= 11 for _, s in lo) and all(p["proved"] for p in low)

# the stored partitions of the high piece, re-evaluated on the host
g = json.load(open(os.path.join(DATA, "graph", "hosts7.json")))["karate"]; N = g["N"]; E = [tuple(e) for e in g["edges"]]
for p in high:
    lab = p["labels"]; size = {}
    for v in lab: size[v] = size.get(v, 0) + 1
    deg = [0] * N
    for u, v in E:
        if lab[u] != lab[v]: deg[u] += 1; deg[v] += 1
    assert sum(c * (c - 1) // 2 for c in size.values()) == p["pc"] and sum(d * (d - 1) // 2 for d in deg) == p["susp"]
print(f"high piece: {len(hi)} Pareto values with Susp >= 56, stored partitions re-evaluated on the host: ok")

U = sorted(set(hi + lo)); sup, ext = classify(U); M = N * (N - 1) // 2
S = {U[i] for i in range(len(U)) if sup[i]}
print("exact low piece:", lo); print("supported among low piece:", sorted(p for p in lo if p in S))
worst = max(((min(q[0] for q in S if q[1] <= b) - min(pc for pc, s in lo if s <= b)) / M, b) for b in range(0, 12))
for b in range(0, 12):
    opt = min(pc for pc, s in lo if s <= b); sw = min(q[0] for q in S if q[1] <= b)
    print(f"budget Susp<={b:2d}: optimum PC {opt}, sweep PC >= {sw}, regret >= {sw-opt}/{M} = {100*(sw-opt)/M:.1f}%")
print("certified lower bound on worst stealth regret: %.1f%% at budget %d" % (100 * worst[0], worst[1]))
