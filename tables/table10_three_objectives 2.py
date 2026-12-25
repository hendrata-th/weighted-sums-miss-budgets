"""Table 10 (Section 7.4): a three-objective version of PMOCO's KP50 benchmark, 40 instances, 1,105 preferences.

Rows: the exact solver from the origin (PMOCO's scalarisation) and from the LP-estimated ideal point (ours), and five
trained losses in PMOCO's greedy protocol at 30k steps (means over 3 seeds):
  tch   PMOCO's loss, origin (the control)              tchP  PMOCO's loss, its sampler, origin (second control)
  tchS  our loss, origin                                tchU  PMOCO's loss, LP ideal            tchI  our loss, LP ideal
Columns and where each comes from:
  Est. window        Monte Carlo share of the simplex inside the estimated window of Proposition 21 for the row's
                     reference point and scaling (200,000 uniform weights per instance), recomputed here from the
                     box of each instance in data/kp3/kp3_exact.json;
  Interior answers   share of the 1,000 random preferences answered by a Pareto-optimal point off the boundary:
                     exact rows from the boundary flags of data/kp3/; learned rows 'ihit_rand' (greedy) of
                     results/summaries/round11_summary11.json (tch, tchS, tchU, tchI) and round10_summary10.json (tchP);
  Distinct interior  such points per instance over all 1,105 preferences ('hits_all' / 'hits', same files);
  Archive            the same from every sample ('hits' of the arch view);
  HV, origin / nadir hypervolume as a share of the best front's. The caption says 'All rows are scored against one best
                     front': the Pareto envelope of every exact answer and every learned archive of rounds 10 and 11
                     together, results/summaries/rounds10_11_pooled_summary.json (made by
                     tables/summarise/summarise11.py --with-round10; see tableF4_all_views.py).
The caption's numbers for the other two exact scalarisations (0.31% and 27.2%) are in text_appF5_exact_solvers.py.

Run:   python tables/table10_three_objectives.py          (about 5 seconds)
"""
import sys
import numpy as np
from _check import Check
from _kp3 import exact, window_share, summary, pooled, add

c = Check("Table 10: three-objective knapsack (greedy protocol, 30k steps, means over 3 seeds)")
P, G, rows = exact()
S11 = summary("round11_summary11.json")["part3"]; S10 = summary("round10_summary10.json")["summary"]; T = pooled()["part3"]
pw = {kind: float(np.mean([window_share(kind, r) for r in rows])) for kind in ("far", "farS", "idealR", "ideal")}

# exact rows: (scalarisation, est. window, interior answers, distinct interior, HV origin / nadir)
for kind, name, win, ans, distinct, hv in (("far", "Exact, origin", "2.3%", "0.32%", "3.8", "0.9987 / 0.937"),
                                           ("ideal", "Exact, LP ideal", "94%", "27.1%", "144.0", "0.9999 / 0.998")):
    off = np.array([[x is False for x in r["boundary"][kind]] for r in rows])
    pts = np.mean([len(np.unique(np.round(np.array(r["answers"][kind])[off[i]], 9), axis=0)) for i, r in enumerate(rows)])
    add(c, f"{name}: est. window", win, pw[kind], 1 if kind == "far" else 0, "%", 100)
    add(c, f"{name}: interior answers", ans, off[:, G:].mean(), 2 if kind == "far" else 1, "%", 100)
    add(c, f"{name}: distinct interior", distinct, pts, 1)
    c.add(f"{name}: archive", "–", "–")
    add(c, f"{name}: HV, origin / nadir", hv, (T[f"ex_{kind}"]["hv_origin"], T[f"ex_{kind}"]["hv_nadir"]), (4, 3))

# learned rows: (loss, its exact scalarisation, est. window, interior answers, distinct interior, archive, HV origin / nadir)
learned = (("tch", "far", "PMOCO's loss, origin", "2.3%", "3.6%", "9.1", "50.4", "0.9930 / 0.902"),
           ("tchP", "far", "PMOCO's loss, its sampler, origin", "2.3%", "3.3%", "8.6", "56.5", "0.9944 / 0.907"),
           ("tchS", "farS", "Our loss, origin", "2.3%", "5.5%", "9.6", "59.9", "0.9927 / 0.904"),
           ("tchU", "idealR", "PMOCO's loss, LP ideal", "94%", "30.1%", "37.2", "109.1", "0.9897 / 0.965"),
           ("tchI", "ideal", "Our loss (tchI), LP ideal", "94%", "27.8%", "37.3", "109.1", "0.9910 / 0.967"))
for mode, kind, name, win, ans, distinct, arch, hv in learned:
    A = (S10 if mode == "tchP" else S11)["by_mode_final"][mode]; H = T["by_mode_final"][mode]["greedy"]
    add(c, f"{name}: est. window", win, pw[kind], 1 if kind.startswith("far") else 0, "%", 100)
    add(c, f"{name}: interior answers", ans, A["greedy"]["ihit_rand"], 1, "%", 100)
    add(c, f"{name}: distinct interior", distinct, A["greedy"]["hits"], 1)
    add(c, f"{name}: archive", arch, A["arch"]["hits"], 1)
    add(c, f"{name}: HV, origin / nadir", hv, (H["hv_origin"], H["hv_nadir"]), (4, 3))
sys.exit(c.done())
