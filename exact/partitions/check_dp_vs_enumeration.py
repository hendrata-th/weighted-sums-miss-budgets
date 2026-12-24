"""Cross-check of the two exact methods for K_N with f(k) = k: the block-size dynamic program (exact/kn_dp.py)
against the enumeration of integer partitions (kn_frontier.py).

  1. For N = 6..N_max: best[PC] = min Susp at every PC value from both methods must be identical, and the
     supported flags of the two classifiers (the integer hull test of kn_dp.py and the rational test of
     src/graph/common.py) must agree.
  2. If data/kn/kn_notch.json is present: for every N in it (up to 56), the number of Pareto points, the
     number of unsupported points and the relative hypervolume loss from the dynamic program must match the
     stored enumeration results.

Run:
    python exact/partitions/check_dp_vs_enumeration.py [N_max]      (default N_max = 30; about 3 s)
Expected output:
    N = 6..30: fronts identical: True, supported flags identical: True
    kn_notch.json (f = k, 18 sizes up to N = 56): counts identical: True, largest difference in hypervolume loss: 0.0e+00
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [HERE, os.path.join(ROOT, "exact"), os.path.join(ROOT, "src", "graph")]
from kn_dp import kn_best_dp, pareto, classify, stats
from kn_frontier import kn_best
from common import pareto_from_best, supported_mask

N_max = int(sys.argv[1]) if len(sys.argv) > 1 else 30
same_front = same_sup = True
for N in range(6, N_max + 1):
    dp = kn_best_dp(N); en = kn_best(N, "lin"); INF = np.int64(1) << 62
    a = np.where(dp >= INF, np.inf, dp.astype(float))
    same_front &= bool(np.array_equal(a, en))
    par = pareto(dp); sup, ext = classify(par)
    par2 = pareto_from_best(en); sup2 = supported_mask(par2)
    same_sup &= [(int(p), float(s)) for p, s in par] == [(int(p), float(s)) for p, s in par2] and bool(np.array_equal(sup, sup2))
print(f"N = 6..{N_max}: fronts identical: {same_front}, supported flags identical: {same_sup}")

path = os.path.join(ROOT, "data", "kn", "kn_notch.json")
if os.path.exists(path):
    rows = [r for r in json.load(open(path)) if r["kind"] == "lin"]; ok = True; worst = 0.0
    for r in rows:
        st = stats(r["N"])[0]
        ok &= (st["n"], st["n_uns"]) == (r["n"], r["n_uns"]); worst = max(worst, abs(st["hv_loss_rel"] - r["hv_loss_rel"]))
    print(f"kn_notch.json (f = k, {len(rows)} sizes up to N = {max(r['N'] for r in rows)}): counts identical: {ok}, largest difference in hypervolume loss: {worst:.1e}")
