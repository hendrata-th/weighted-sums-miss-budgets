"""Exact walk of the karate-club front at low suspicion: every Pareto value with Susp <= sigma, f(k) = k.

Paper: Section 7.6 ("exact MIP pieces for Susp <= 11 and Susp >= 56"), Appendix A.3 ("The exact walk of all Pareto
values with Susp <= 11 (20 further solves) agrees: the optimum within Susp <= 10 is 336") and Appendix G.2.

Lexicographic epsilon-constraint on the model of exact/grid_exact.py: (1) minimise PC subject to Susp <= sigma, giving
pc; (2) minimise Susp subject to PC <= pc, giving s; (pc, s) is a Pareto value; set sigma = s - 1 and repeat. Every
solve is run to proved optimality (HiGHS through scipy.optimize.milp, relative gap 0).

  python karate_low.py                    # quick check: the walk from Susp <= 2 (3 Pareto values, 6 solves, 1.5 minutes)
  python karate_low.py --full             # the whole walk from Susp <= 11 (10 Pareto values, 20 solves, about 35 minutes)
  python karate_low.py --full --out x.json    # also write the points (nothing is written without --out)

The result is compared with the stored output karate_low.json (next to this script). Expected with --full:
  (272, 11) (336, 10) (352, 9) (379, 7) (406, 6) (407, 5) (435, 4) (465, 2) (496, 1) (528, 0), all proved,
and "agrees with karate_low.json: True".
"""
import os, sys, json, time, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "exact"))
DATA = os.path.join(ROOT, "data")
import grid_exact as G
from scipy.optimize import milp, LinearConstraint, Bounds

ap = argparse.ArgumentParser()
ap.add_argument("--sigma", type=int, default=2, help="start of the walk: the budget Susp <= sigma (default 2)")
ap.add_argument("--full", action="store_true", help="start at Susp <= 11, as in the paper (about 35 minutes)")
ap.add_argument("--time_limit", type=float, default=3600, help="time limit per solve in seconds")
ap.add_argument("--out", default=None, help="write the points to this JSON file")
a = ap.parse_args()
sigma = 11 if a.full else a.sigma; sigma0 = sigma; tl = a.time_limit

g = json.load(open(os.path.join(DATA, "graph", "hosts7.json")))["karate"]; N, E = g["N"], [tuple(e) for e in g["edges"]]
pid, P, pairs, ey, nv, base = G.build(N, E)
integ = np.zeros(nv); integ[:P] = 1; bnd = Bounds(0, 1)
cy = np.zeros(nv); cy[:P] = 1; cp = np.zeros(nv); cp[P:] = 1
opts = dict(time_limit=tl, mip_rel_gap=0); pts = []; t0 = time.time()
while sigma >= 0:
    r1 = milp(cy, constraints=[base, LinearConstraint(cp[None], -np.inf, sigma)], integrality=integ, bounds=bnd, options=opts)
    pc = int(round(r1.fun)); ok1 = r1.status == 0
    r2 = milp(cp, constraints=[base, LinearConstraint(cy[None], -np.inf, pc)], integrality=integ, bounds=bnd, options=opts)
    y = np.round(r2.x[:P]); red = 1 - y[ey]; s = int(round(sum(red[e] * red[f] for e, f in pairs))); pcv = int(y.sum())
    pts.append(dict(pc=pcv, susp=s, proved=bool(ok1 and r2.status == 0), lb=float(getattr(r1, "mip_dual_bound", np.nan) or np.nan)))
    print(f"sigma<={sigma}: PC={pcv} Susp={s} proved={ok1 and r2.status==0} ({time.time()-t0:.0f}s)", flush=True)
    sigma = s - 1
if a.out: json.dump(pts, open(a.out, "w"))
print("done", f"{time.time() - t0:.0f}s", flush=True)

stored = [(p["pc"], p["susp"]) for p in json.load(open(os.path.join(HERE, "karate_low.json"))) if p["susp"] <= sigma0]
print("Pareto values with Susp <=", sigma0, ":", [(p["pc"], p["susp"]) for p in pts], "all proved:", all(p["proved"] for p in pts))
print("agrees with karate_low.json:", [(p["pc"], p["susp"]) for p in pts] == stored)
