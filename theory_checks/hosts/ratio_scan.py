"""Symmetric two-block SBM: the sweep's worst regret as a function of the contrast r = b/a (a within, b across).

Paper: Section 5, "Community structure (computed)": "The generous sweep's worst stealth regret is 1/6 for r >= 1,
rises to 28-50% for weak communities (0.55 <= r < 1) [...] and falls to about 4% for strong communities (r <= 0.2)";
Section 7.2 quotes the same 28-50%.

W11 = W22 = a, W12 = r a, equal communities n1 = n2 = h. In the dense limit only the ratio matters (E Susp scales by
c^2 when all W scale by c, up to the O(N^2) variance term), so this one-dimensional scan covers every symmetric
equal-size two-block SBM. r < 1 assortative, r = 1 Erdos-Renyi, r > 1 disassortative. The front is the front of the
expected objectives (sbm_front.py).

  python ratio_scan.py                 # h = 30 and 40 (n = 60 and 80), 39 contrasts each: about 1 minute
  python ratio_scan.py 40 --out ratio_scan_h40.json     # one size; write the full records
  python ratio_scan.py 20 50 60        # n = 40, 100, 120: about 9 minutes

Expected output: one line per contrast, then for each n a summary such as (n = 80)
  r >= 1: 16.8-16.8 | 0.55 <= r < 1: 27.6-50.1 | r <= 0.2: 4.2-5.0 | r <= 0.15: 4.2-4.2   (generous worst stealth regret, %).
"""
import sys, os, json, argparse, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sbm_front import run

ap = argparse.ArgumentParser()
ap.add_argument("sizes", type=int, nargs="*", help="community sizes h (n1 = n2 = h); default 30 40")
ap.add_argument("--out", default=None, help="write the records to this JSON file (one size) or <out>_h<h>.json (several)")
a = ap.parse_args()
sizes = a.sizes or [30, 40]

rs = [round(x, 3) for x in np.concatenate([np.arange(0.0, 1.0, 0.05), [0.62, 0.64, 0.66, 0.68, 0.72, 0.74, 0.76, 0.78],
                                            np.arange(1.0, 2.01, 0.1)])]
rs = sorted(set(rs)); summary = []
for h in sizes:
    out = []
    for r in rs:
        a_ = 0.8 if r <= 1 else 0.8 / r
        res = run(h, h, a_, a_, a_ * r); res["r"] = r; out.append(res)
        g = res["worst_gap"]
        print(f"h={h} r={r:5.2f} st {100*res['st']:5.1f}% dm {100*res['dm']:5.1f}% | ext-only st {100*res['st_ext']:5.1f}% dm {100*res['dm_ext']:5.1f}% | HV {100*res['hv_loss']:5.2f}% uns {100*res['frac_uns']:5.1f}%"
              f"  opt {g['budget_point'][:3]}{'...' if len(g['budget_point'])>3 else ''} sweep {g['sweep_answer'][:3]}", flush=True)
    if a.out:
        name = a.out if len(sizes) == 1 else f"{os.path.splitext(a.out)[0]}_h{h}.json"
        json.dump(out, open(name, "w"), indent=1, default=str)
    rng = lambda sel: "%.1f-%.1f" % (100 * min(x["st"] for x in out if sel(x["r"])), 100 * max(x["st"] for x in out if sel(x["r"])))
    summary.append(f"n={2*h}: generous worst stealth regret (%): r >= 1: {rng(lambda r: r >= 1)} | 0.55 <= r < 1: {rng(lambda r: 0.55 <= r < 1)} | "
                   f"r <= 0.2: {rng(lambda r: r <= 0.2)} | r <= 0.15: {rng(lambda r: r <= 0.15)}   (1/6 = 16.7)")
print(); print("\n".join(summary))
