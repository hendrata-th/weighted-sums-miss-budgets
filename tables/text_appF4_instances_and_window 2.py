"""Appendix F.4, paragraphs 'Exact answers' and 'Boundary and window': the numbers about the instances, the preferences,
the count of exact programs, the box and the estimated window shares. The same numbers are restated, with fewer
digits, in Section 7.4 (second paragraph), Section 6 (after Proposition 21), the introduction and Appendix E.2.

  F.4      "it exceeds the exact optimum b_i by 0.03 to 0.77% (mean 0.3%)"; "39 of the 105 lattice weights have a zero
           component, and the 1,000 random weights have none"; "These are 88,400 programs"; "the 85,280 solves at the
           other weights"; "2.31% from the origin and 94.2% from the LP bound"; "a = (0.727, 0.716, 0.734) and the
           ranges are (0.270, 0.281, 0.263)"
  Sec 7.4  "the front starts at 0.72-0.73 in each objective and spans 0.26-0.28"; "it exceeds the exact optimum by
           0.03-0.8%"; "the 85,280 exact solves"; "The other 3,120 solves are at the 39 lattice weights"
  Sec 6    "the estimated window from PMOCO's reference point is 2.3% of the simplex, and from the LP-estimated ideal
           point 94%"; "PMOCO's 105-weight grid has 2 weights per instance inside the estimated window"
  App E.2  "offsets 0.72-0.73 and ranges 0.26-0.28 of the LP bound"; "0.023 from the origin and 0.94 from the LP bound"
  Compute  "each set of 88,400 exact three-objective Tchebycheff programs ... takes about an hour on four cores"
           (appendix on compute; from the solve times recorded per instance in the two exact files)

Everything is recomputed from the exact file: U = LP bounds, b = exact single-objective optima ('ideal'), a = estimated
nadir ('nadir_est'). The window shares are the Monte Carlo estimates of the summaries (200,000 uniform weights per
instance, seed 1000 + instance index), recomputed here and compared with the stored values of
results/summaries/round11_summary11.json (part3, ex_far / ex_ideal, 'pw').

Reads: data/kp3/kp3_exact.json, data/kp3/kp3_exact11.json, results/summaries/round11_summary11.json.
Run:   python tables/text_appF4_instances_and_window.py          (about 5 seconds)
"""
import sys
import numpy as np
from _check import Check
from _kp3 import exact, box, in_window, window_share, summary, add, claim

c = Check("Appendix F.4 / Section 7.4: instances, exact programs, box and estimated window")
P, G, rows = exact()
U, b, a = (np.array(x) for x in zip(*[box(r) for r in rows]))

excess = (U - b) / b                                     # LP bound above the exact optimum, per instance and objective
add(c, "F.4: LP bound exceeds the exact optimum by, min", "0.03", excess.min(), 2, "", 100)
add(c, "F.4: ... max", "0.77%", excess.max(), 2, "%", 100)
add(c, "F.4: ... mean", "0.3%", excess.mean(), 1, "%", 100)
add(c, "Sec 7.4: ... range", "0.03–0.8%", (excess.min(), excess.max()), (2, 1), "%", 100, sep="–")

zero = ~(P > 0).all(1)
c.add("F.4: lattice weights with a zero component", "39 of the 105", f"{int(zero[:G].sum())} of the {G}")
c.add("F.4: random weights with a zero component", "none", "none" if not zero[G:].any() else str(int(zero[G:].sum())))
n_inst = len(rows)
c.add("F.4: exact programs per pair of scalarisations", "88,400", f"{2 * n_inst * len(P):,}")
c.add("F.4 / Sec 7.4: solves at weights in the open simplex", "85,280", f"{2 * n_inst * int((~zero).sum()):,}")
c.add("Sec 7.4: solves at the 39 lattice weights with a zero component", "3,120", f"{2 * n_inst * int(zero.sum()):,}")
unsolved = sum(z is None for r in rows for k in r["answers"] for z in r["answers"][k])
print(f"   programs the solver could not solve (all four scalarisations): {unsolved}")
smallest = min(v for r in rows for v in r["tvalue"]["far"])
claim(c, "F.4: smallest exact Tchebycheff value from the origin", "as small as 10−4", 1e-4 <= smallest < 1e-3, note=f"smallest value {smallest:.1e}")

far = np.mean([window_share("far", r) for r in rows]); ideal = np.mean([window_share("ideal", r) for r in rows])
add(c, "F.4: estimated window share from the origin (Monte Carlo)", "2.31%", far, 2, "%", 100)
add(c, "F.4: ... from the LP bound", "94.2%", ideal, 1, "%", 100)
add(c, "Sec 6 / Sec 7.4 / introduction: the same, origin", "2.3%", far, 1, "%", 100)
add(c, "Sec 6 / introduction: the same, LP-estimated ideal point", "94%", ideal, 0, "%", 100)
add(c, "App E.2: the same as shares", "0.023 / 0.94", (far, ideal), (3, 2))
S = summary("round11_summary11.json")["part3"]
print(f"   stored in round11_summary11.json: far {S['ex_far']['pw']:.6f}, ideal {S['ex_ideal']['pw']:.6f}; recomputed here: far {far:.6f}, ideal {ideal:.6f}")

t, D = (a / U).mean(0), ((b - a) / U).mean(0)            # offsets and ranges in units of the LP bound, mean over instances
add(c, "F.4: a, in units of the LP bound", "(0.727, 0.716, 0.734)", tuple(t), 3, ")", sep=", ", prefix="(")
add(c, "F.4: ranges", "(0.270, 0.281, 0.263)", tuple(D), 3, ")", sep=", ", prefix="(")
add(c, "Sec 7.4 / App E.2: the front starts at", "0.72–0.73", (t.min(), t.max()), 2, sep="–")
add(c, "Sec 7.4 / App E.2: and spans", "0.26–0.28", (D.min(), D.max()), 2, sep="–")

grid_in = np.mean([in_window("far", P[:G], r).sum() for r in rows])
add(c, "Sec 6: lattice weights per instance inside the estimated window, origin", "2", grid_in, 0)

# Appendix on compute: the solve times recorded in the two exact files (seconds per instance, summed; four cores were used)
for name, kinds in (("far and ideal", ("far", "ideal")), ("farS and idealR", ("farS", "idealR"))):
    secs = sum(r["secs11" if "farS" in kinds else "secs"] for r in rows)
    claim(c, f"App. (compute): the 88,400 programs of {name}, on four cores", "about an hour", 0.75 <= secs / 4 / 3600 <= 1.25,
          note=f"{secs / 3600:.2f} CPU-hours recorded, {secs / 4 / 3600:.2f} hours on four cores")
sys.exit(c.done())
