"""Chung-Lu hosts with two degree classes (a rank-1 two-block model): front of the expected objectives, f(k) = k.

Paper: Section 9, Limitations (degree heterogeneity shrinks the sweep's worst regret while most of the front stays
unsupported; expected-objective model). See clm.py for more than two classes.

Hub fraction phi, degree ratio kappa: W11 = c kappa^2, W12 = c kappa, W22 = c (c = 1/kappa^2 so W <= 1).
Scaling all W by c scales E Susp by c^2 up to the lower-order variance term, so only (phi, kappa) matter in the limit.
kappa = 1 is the homogeneous host.

  python cl2.py                              # n = 60, phi = 0.1 and 0.3, kappa = 1 ... 4: a few seconds
  python cl2.py 120 0.1,0.3 1.1,1.5,3        # n, hub fractions, degree ratios: about 30 seconds
  python cl2.py 60 0.3 2 --out cl2.json      # write the full records

Expected output (n = 60), generous worst stealth regret in %:
  phi 0.1: 16.9, 16.7, 16.4, 15.8, 14.4, 11.7, 8.2, 2.0   and   phi 0.3: 16.9, 16.3, 15.4, 13.9, 11.1, 4.2, 3.4, 2.5
  for kappa = 1, 1.05, 1.1, 1.25, 1.5, 2, 3, 4; the unsupported share stays between 86% and 93%.
"""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sbm_front import run

ap = argparse.ArgumentParser()
ap.add_argument("n", type=int, nargs="?", default=60, help="number of vertices")
ap.add_argument("phis", nargs="?", default="0.1,0.3", help="comma-separated hub fractions")
ap.add_argument("kappas", nargs="?", default="1,1.05,1.1,1.25,1.5,2,3,4", help="comma-separated degree ratios")
ap.add_argument("--out", default=None, help="write the records to this JSON file")
a = ap.parse_args()
n = a.n; out = []
phis = [float(x) for x in a.phis.split(",")]; kappas = [float(x) for x in a.kappas.split(",")]
for phi in phis:
    for k in kappas:
        n1 = round(phi * n); n2 = n - n1; c = 1 / k ** 2
        r = run(n1, n2, c * k * k, c, c * k); r.update(phi=phi, kappa=k); out.append(r)
        print(f"n={n} phi={phi:.2f} kappa={k:.2f} pareto {r['n_pareto']:5d} uns {100*r['frac_uns']:5.1f}%  generous st {100*r['st']:5.1f} dm {100*r['dm']:5.1f}  practical st {100*r['st_ext']:5.1f} dm {100*r['dm_ext']:5.1f}  HV {100*r['hv_loss']:.2f}%  ({r['secs']:.0f}s)", flush=True)
        print(f"     worst st budget: opt {r['worst_gap']['budget_point'][:4]} sweep {r['worst_gap']['sweep_answer'][:4]}", flush=True)
if a.out: json.dump(out, open(a.out, "w"), default=str)
