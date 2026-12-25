"""Size of the exact front of K_N: Pareto, supported and extreme points; Section 4.1, Section 1 and Table 2.

Paper statements covered:
  * Section 4.1: "at N = 1000 the exact front (a block-size dynamic program) has 158,546 Pareto points, of
    which 1,500 are supported, as Theorem 8 predicts, and 81 extreme";
  * Section 1 and Table 2 (top): 99.1% of the Pareto points of K_1000 are unsupported;
  * Figure 1: K_200 has 7,013 Pareto points, 96% unsupported.

For each N the script runs the dynamic program of exact/kn_dp.py and prints the number of Pareto points, of
supported points (next to the count N + floor(N/2) - 1 + [N = 1 mod 3, N >= 7] of Theorem 8), of extreme
points, the unsupported share, and the relative hypervolume loss of the supported set with reference point
(C(N,2) + 1, S_max + 1) in raw units. With --out the rows are saved as JSON; data/kn/kn_dp_stats.json is
this file for the default sizes. If that file is present the rows are compared with it.

Run:
    python theory_checks/complete_graph/kn_front_counts.py                 (default sizes 10 ... 1000; about
                                                                            2 minutes and 4 GB of memory, almost all of it N >= 560)
    python theory_checks/complete_graph/kn_front_counts.py 40 200          (about 1 s)
    python theory_checks/complete_graph/kn_front_counts.py --out stats.json
Expected output (the lines for N = 200 and N = 1000):
     200     7013      299 (Thm 8:  299)     33     95.74%   3.8722%
    1000   158546     1500 (Thm 8: 1500)     81     99.05%   3.8386%
"""
import argparse, json, os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "exact"))
from kn_dp import stats

ap = argparse.ArgumentParser()
ap.add_argument("N", type=int, nargs="*", default=[10, 14, 20, 28, 40, 56, 80, 100, 140, 200, 280, 400, 560, 800, 1000])
ap.add_argument("--out", default=None, help="write the rows to this JSON file")
a = ap.parse_args()

rows = []
print("   N   Pareto  supported             extreme  unsupported  HV loss")
for N in a.N:
    st = stats(N)[0]; st.pop("secs")                       # drop the run time: the rest is exact and reproducible
    thm8 = N + N // 2 - 1 + (N % 3 == 1 and N >= 7)
    rows.append(st)
    print(f"{N:5d} {st['n']:8d} {st['n_sup']:8d} (Thm 8: {thm8:4d}) {st['n_ext']:6d} {100 * st['frac_uns']:9.2f}% {100 * st['hv_loss_rel']:8.4f}%", flush=True)
if a.out: json.dump(rows, open(a.out, "w"), indent=1)

ref_path = os.path.join(ROOT, "data", "kn", "kn_dp_stats.json")
if os.path.exists(ref_path):
    ref = {r["N"]: r for r in json.load(open(ref_path))}
    common = [r for r in rows if r["N"] in ref]
    same = all(all(r[k] == ref[r["N"]][k] for k in ("n", "n_sup", "n_ext", "n_uns")) and abs(r["hv_loss_rel"] - ref[r["N"]]["hv_loss_rel"]) < 1e-12 for r in common)
    print(f"agrees with data/kn/kn_dp_stats.json on {len(common)} of {len(rows)} sizes computed: {same}")
