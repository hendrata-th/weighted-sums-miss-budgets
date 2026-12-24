"""Appendix F.5, paragraph 'Exact solvers': the four scalarisations of the 2 x 2 design solved exactly, with two and with
three objectives; and the sentence of Section 7.4 and of Table 10's caption on the other two exact scalarisations.

  Two objectives   "the window of Lemma 20 holds 12.6% of the preferences from the origin with raw values and 12.7% with
                   rescaled ones, and 95.6% from the ideal point either way. The exact answers reach 18.9% and 19.6% of
                   the unsupported points from the origin and 80.6% and 80.1% from the ideal point; their worst regrets
                   are 10.0/9.7% and 9.9/9.6% against 3.6/2.9% and 3.3/2.9%. No exact answer from outside its window is
                   off the endpoints."
  Three objectives "another 88,400 exact programs ...; the estimated windows hold 2.31% and 2.32% of the simplex from the
                   origin and 94.2% from the ideal point, and the exact interior-answer shares are 0.32% and 0.31%
                   against 27.2% (raw) and 27.1% (rescaled). Again no exact interior answer comes from outside its
                   estimated window."
  Sec 7.4          "from the origin the estimated window holds 2.3% of the simplex and the exact interior share is 0.31%
                   with rescaled objectives, against 0.32% with raw ones"
  Table 10 caption "the other two give 0.31% and 27.2%"

Two objectives: the exact Tchebycheff answers of the four scalarisations on PMOCO's 40 KP50 instances at its 101
preferences are computed by tables/summarise/summarise11.py from the exact fronts data/kp/kp50_fronts.json and stored
in results/summaries/round11_summary11.json (part2, 'exact'); this script reads them there.
Three objectives: recomputed here from the exact files. Interior-answer share = share of the 1,000 random preferences
whose exact answer is off the boundary of the front; window share = Monte Carlo, 200,000 uniform weights per instance.

Reads: results/summaries/round11_summary11.json, data/kp3/kp3_exact.json, data/kp3/kp3_exact11.json.
Run:   python tables/text_appF5_exact_solvers.py          (about 10 seconds)
"""
import sys
import numpy as np
from _check import Check
from _kp3 import exact, in_window, window_share, summary, add

c = Check("Appendix F.5, 'Exact solvers'")
E = summary("round11_summary11.json")["part2"]["exact"]             # two objectives; keys tch, tchS (origin), tchU, tchI (ideal)
add(c, "m = 2: window, origin, raw values", "12.6%", E["tch"]["window"], 1, "%", 100)
add(c, "m = 2: window, origin, rescaled", "12.7%", E["tchS"]["window"], 1, "%", 100)
add(c, "m = 2: window, ideal point (raw, rescaled)", "95.6% / 95.6%", (E["tchU"]["window"], E["tchI"]["window"]), 1, "%", 100, sep="% / ",
    note="the paper prints one number, 95.6% 'either way'")
add(c, "m = 2: unsupported points reached, origin (raw, rescaled)", "18.9% and 19.6%", (E["tch"]["uns_recall"], E["tchS"]["uns_recall"]), 1, "%", 100, sep="% and ")
add(c, "m = 2: unsupported points reached, ideal point (raw, rescaled)", "80.6% and 80.1%", (E["tchU"]["uns_recall"], E["tchI"]["uns_recall"]), 1, "%", 100, sep="% and ")
add(c, "m = 2: worst regrets, origin, raw", "10.0/9.7%", (E["tch"]["r1"], E["tch"]["r2"]), 1, "%", sep="/")
add(c, "m = 2: worst regrets, origin, rescaled", "9.9/9.6%", (E["tchS"]["r1"], E["tchS"]["r2"]), 1, "%", sep="/")
add(c, "m = 2: worst regrets, ideal point, raw", "3.6/2.9%", (E["tchU"]["r1"], E["tchU"]["r2"]), 1, "%", sep="/")
add(c, "m = 2: worst regrets, ideal point, rescaled", "3.3/2.9%", (E["tchI"]["r1"], E["tchI"]["r2"]), 1, "%", sep="/")
c.add("m = 2: exact answers off the endpoints from outside the window", "No", "No" if sum(E[m]["violations"] for m in E) == 0 else str(sum(E[m]["violations"] for m in E)))

P, G, rows = exact()
open_simplex = (P > 0).all(1)
c.add("m = 3: exact programs for the two new scalarisations", "88,400", f"{sum(len(r['answers'][k]) for r in rows for k in ('farS', 'idealR')):,}")
share, pw, outside = {}, {}, {}
for kind in ("far", "farS", "idealR", "ideal"):
    off = np.array([[x is False for x in r["boundary"][kind]] for r in rows])                # interior = off the boundary
    share[kind] = off[:, G:].mean()
    pw[kind] = np.mean([window_share(kind, r) for r in rows])
    outside[kind] = int(sum((off[i] & ~in_window(kind, P, r) & open_simplex).sum() + (off[i] & ~open_simplex).sum() for i, r in enumerate(rows)))
add(c, "m = 3: estimated window, origin (raw, rescaled)", "2.31% and 2.32%", (pw["far"], pw["farS"]), 2, "%", 100, sep="% and ")
add(c, "m = 3: estimated window, ideal point (raw, rescaled)", "94.2% / 94.2%", (pw["idealR"], pw["ideal"]), 1, "%", 100, sep="% / ",
    note="the paper prints one number, 94.2%")
add(c, "m = 3: exact interior-answer share, origin (raw, rescaled)", "0.32% and 0.31%", (share["far"], share["farS"]), 2, "%", 100, sep="% and ")
add(c, "m = 3: exact interior-answer share, ideal point, raw", "27.2%", share["idealR"], 1, "%", 100)
add(c, "m = 3: exact interior-answer share, ideal point, rescaled", "27.1%", share["ideal"], 1, "%", 100)
c.add("m = 3: exact interior answers from outside the estimated window (four scalarisations)", "no",
      "no" if sum(outside.values()) == 0 else str(outside))
add(c, "Sec 7.4: estimated window from the origin, rescaled objectives", "2.3%", pw["farS"], 1, "%", 100)
add(c, "Table 10 caption: the other two exact solvers (ours from the origin, PMOCO's from the LP ideal)", "0.31% and 27.2%",
    (share["farS"], share["idealR"]), (2, 1), "%", 100, sep="% and ")
S = summary("round11_summary11.json")["part3"]
print("   stored in round11_summary11.json (window share, interior share): "
      + "; ".join(f"{k} {S['ex_' + k]['pw']:.6f}, {S['ex_' + k]['share_rand']:.6f}" for k in share))
print("   recomputed here:                                                  "
      + "; ".join(f"{k} {pw[k]:.6f}, {share[k]:.6f}" for k in share))
sys.exit(c.done())
