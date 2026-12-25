"""Appendix F.4, paragraph 'The controls' interior answers', and the same statements in Section 7.4 (fifth paragraph).

  F.4      "The controls' greedy answers are interior for about 30% of the random preferences inside the estimated
           window and for about 3% of those outside it, and since almost all preferences lie outside, 86-88% of their
           interior answers come from there. ... their median Tchebycheff value is 0.9-1.0% below the exact optimum,
           against 0.21-0.26% for the controls' other answers, and none of them is exactly optimal (the closest is
           0.018% below). The 11 interior answers that are exactly optimal, of about 8,300, all come from preferences
           inside the estimated window"
  Sec 7.4  "86-88% of these answers come from preferences outside the estimated window"; "a median Tchebycheff value
           0.9-1.0% below the exact optimum for the same preference, against 0.2-0.3% for the controls' other answers,
           and none of them is optimal"

The controls are the two far-reference fine-tunes of round 10: tch (PMOCO's loss, uniform preferences) and tchP (PMOCO's
loss, PMOCO's sampler); greedy decoding, 30k steps, 3 seeds, 40 instances, the 1,000 random preferences (120,000
answers per control). For each answer:
  interior   = Pareto optimal and off the boundary of the front. Pareto optimality was decided by an exact program
               when the rounds were scored; the Pareto-optimal interior points found by anything are listed per
               instance in results/summaries/rounds10_11_pooled_summary.json ('interior_points'), and an answer is
               interior exactly if it is in that list;
  window     = the estimated window of PMOCO's reference point (Proposition 21, far side), from the instance's box;
  gap        = (v* - v) / v*, with v = min_i p_i z_i the answer's Tchebycheff value and v* that of the exact answer for
               the same preference (data/kp3/kp3_exact.json, scalarisation 'far'); 'exactly optimal' means gap < 1e-9.
These numbers were computed after the run from the result files. With more digits: tch 4,367 interior answers, 3,827
(87.6%) from outside the estimated window; tchP 3,933 and 3,366 (85.6%); median gap of the outside ones 1.025% and
0.913%, none exactly optimal, the closest 1.84e-4; exactly optimal inside the window 3 and 8; median gap of the
non-interior answers 0.259% and 0.205%. The script checks these as well.

Reads: results/knapsack_three_objectives/round10/ev10_p10_{tch,tchP}_s{0,1,2}_t30000.json, data/kp3/kp3_exact.json,
       kp3_exact11.json, results/summaries/rounds10_11_pooled_summary.json (per_instance / interior_points).
Run:   python tables/text_appF4_controls_interior_answers.py          (about 5 seconds)
"""
import sys
import numpy as np
from _check import Check, half_up, load
from _kp3 import R10, exact, in_window, values, tcheb, pooled, add, claim

c = Check("Appendix F.4 / Section 7.4: the controls' interior answers (round 10, greedy, 30k steps, random preferences)")
P, G, rows = exact(); Pr = P[G:]
interior_points = {x["i"]: set(map(tuple, x["interior_points"])) for x in pooled()["per_instance"]}

res = {}
for mode in ("tch", "tchP"):
    interior, inside, gap = [], [], []
    for seed in range(3):
        net = load(*R10, f"ev10_p10_{mode}_s{seed}_t30000.json")["nets"][f"{mode}-t30000_s{seed}"]
        for k, r in enumerate(rows):
            X = np.array(r["X"]); Z = values(net["greedy"][k], X)[G:]                       # answers to the random preferences
            interior.append(np.array([tuple(np.round(z, 9)) in interior_points[r["i"]] for z in Z]))
            inside.append(in_window("far", Pr, r))
            v, _ = tcheb("far", Pr, Z, r); vx, _ = tcheb("far", Pr, np.array(r["answers"]["far"])[G:], r)
            gap.append((vx - v) / vx)
    res[mode] = tuple(np.concatenate(x) for x in (interior, inside, gap))

for mode, name, n_int, n_out, pct, med, n_opt_in, med_other in (("tch", "control", "4,367", "3,827", "87.6%", "1.025%", "3", "0.259%"),
                                                                 ("tchP", "control, PMOCO's sampler", "3,933", "3,366", "85.6%", "0.913%", "8", "0.205%")):
    it, ins, gap = res[mode]; out = it & ~ins
    c.add(f"{name}: interior answers", n_int, f"{int(it.sum()):,}", note="computed after the run")
    c.add(f"{name}: of these, from preferences outside the estimated window", n_out, f"{int(out.sum()):,}", note="computed after the run")
    add(c, f"{name}: ... as a share", pct, out.sum() / it.sum(), 1, "%", 100, note="computed after the run")
    add(c, f"{name}: median gap to the exact optimum, interior answers from outside", med, np.median(gap[out]), 3, "%", 100, note="computed after the run")
    c.add(f"{name}: exactly optimal among them", "0", str(int((gap[out] < 1e-9).sum())), note="computed after the run")
    c.add(f"{name}: exactly optimal interior answers from inside the estimated window", n_opt_in, str(int((gap[it & ins] < 1e-9).sum())), note="computed after the run")
    add(c, f"{name}: median gap, non-interior answers", med_other, np.median(gap[~it]), 3, "%", 100, note="computed after the run")

T, Q = res["tch"], res["tchP"]
out_gaps = np.concatenate([T[2][T[0] & ~T[1]], Q[2][Q[0] & ~Q[1]]])
c.add("closest interior answer from outside the window (relative gap)", "1.84e-4", f"{out_gaps.min():.2e}".replace("e-04", "e-4"), note="computed after the run")

# ---- the sentences as printed ----
for mode, name in (("tch", "control"), ("tchP", "control, PMOCO's sampler")):
    it, ins, gap = res[mode]
    add(c, f"F.4: {name}, interior among the preferences inside the estimated window", "30%", it[ins].mean(), 0, "%", 100, note="the paper says 'about 30%'")
    add(c, f"F.4: {name}, interior among the preferences outside it", "3%", it[~ins].mean(), 0, "%", 100, note="the paper says 'about 3%'")
sh = sorted((res[m][0] & ~res[m][1]).sum() / res[m][0].sum() for m in res)
add(c, "F.4 / Sec 7.4: share of the controls' interior answers from outside the estimated window", "86–88%", sh, 0, "%", 100, sep="–")
md = sorted(np.median(res[m][2][res[m][0] & ~res[m][1]]) for m in res)
add(c, "F.4 / Sec 7.4: their median gap to the exact optimum", "0.9–1.0%", md, 1, "%", 100, sep="–")
mo = sorted(np.median(res[m][2][~res[m][0]]) for m in res)
add(c, "F.4: median gap of the controls' other answers", "0.21–0.26%", mo, 2, "%", 100, sep="–")
add(c, "Sec 7.4: median gap of the controls' other answers", "0.2–0.3%", mo, 1, "%", 100, sep="–")
claim(c, "F.4 / Sec 7.4: interior answers from outside the window that are exactly optimal", "none", int((out_gaps < 1e-9).sum()) == 0)
add(c, "F.4: the closest is below the exact optimum by", "0.018%", out_gaps.min(), 3, "%", 100)
n_opt = sum(int((res[m][2][res[m][0]] < 1e-9).sum()) for m in res); n_opt_out = int((out_gaps < 1e-9).sum())
c.add("F.4: interior answers that are exactly optimal (all from inside the window)", "11", str(n_opt) if n_opt_out == 0 else f"{n_opt}, {n_opt_out} of them from outside")
total = sum(int(res[m][0].sum()) for m in res)
c.add("F.4: interior answers of both controls, to the nearest hundred", "8,300", f"{100 * int(half_up(total / 100, 0)):,}", note=f"the paper says 'about 8,300'; exactly {total:,}")
sys.exit(c.done())
