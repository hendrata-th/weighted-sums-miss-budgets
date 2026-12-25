"""Appendix F.4, 'Boundary and window', last sentence: the first-order term of Proposition 21 at three objectives.

  "The first-order term of Proposition 21, with eps_i the range over the offset a_i, gives 3.4% from the origin
   averaged over instances (3.1% at the average box above); the offsets differ, so it is only indicative."

For each of the 40 instances the term is (m-1)!/m^m * e_{m-1}(eps) = (2/27) * e_2(eps) at m = 3, with
eps_i = (b_i - a_i) / a_i, b the instance's exact ideal point and a its estimated nadir (fields 'ideal' and 'nadir_est'
of data/kp3/kp3_exact.json), and e_2 the second elementary symmetric polynomial. 'At the average box' evaluates the same
term once, at the mean offset a/U and the mean range (b - a)/U over the instances (the box printed two sentences
earlier: a = (0.727, 0.716, 0.734), ranges (0.270, 0.281, 0.263)). Computed after the run from the exact file; the
per-instance mean is also stored as 'first_order_far' in results/summaries/round10_summary10.json.

Reads: data/kp3/kp3_exact.json, data/kp3/kp3_exact11.json (through _kp3.exact), results/summaries/round10_summary10.json.
Run:   python tables/text_appF4_first_order_window.py
"""
import itertools, math, sys
import numpy as np
from _check import Check
from _kp3 import M, exact, box, summary, add


def first_order(eps):
    return math.factorial(M - 1) / M ** M * sum(float(np.prod(c)) for c in itertools.combinations(eps, M - 1))


c = Check("Appendix F.4: first-order window term from the origin (m = 3)")
_, _, rows = exact()
U, b, a = (np.array(x) for x in zip(*[box(r) for r in rows]))
per_instance = [first_order(e) for e in (b - a) / a]
add(c, "mean over the 40 instances", "3.4%", np.mean(per_instance), 1, "%", 100, note=f"{100 * np.mean(per_instance):.2f}% to two decimals")
t, D = (a / U).mean(0), ((b - a) / U).mean(0)                                   # the average box, in units of the LP bound
add(c, "at the average box", "3.1%", first_order(D / t), 1, "%", 100, note=f"{100 * first_order(D / t):.2f}% to two decimals")
t3, D3 = np.round(t, 3), np.round(D, 3)
add(c, "at the average box as printed (three decimals)", "3.1%", first_order(D3 / t3), 1, "%", 100, note=f"{100 * first_order(D3 / t3):.2f}% to two decimals")
stored = summary("round10_summary10.json")["summary"]["first_order_far"]
print(f"   per-instance mean stored in round10_summary10.json: {stored:.6f}; recomputed here: {np.mean(per_instance):.6f}")
sys.exit(c.done())
