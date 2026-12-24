"""Section 7.4 (three objectives): the in-text numbers that are not in Table 10, and their restatements in the abstract,
the introduction, Section 6, Section 7 (opening), Section 7.7 and the conclusion.

Exact solvers (third paragraph; recomputed from data/kp3/):
  "None of them returns an interior point from outside its estimated window"; "Of the 1,000 random preferences, 15 per
  instance fall inside the estimated window of PMOCO's reference, and 3.2 of those return an interior point (0.32% of
  all preferences). From the LP-estimated ideal point, 930 fall inside its estimated window and 271 return an interior
  point (27%). On PMOCO's 105-weight grid, solved exactly, that is 0.6 distinct interior points per instance from
  PMOCO's reference and 22.9 from the LP-estimated ideal point."
Trained networks (fourth and fifth paragraphs; from the stored summaries of rounds 10 and 11):
  "On every seed, tchI answers at least five times as many preferences with an interior point as either control
  (26-29% against 2-5%). That is about the exact solver's rate ..., and tchI reaches it within 10k steps."
  "The controls answer 3.3-3.6% of preferences with an interior point, ten to eleven times as often as the exact
  solver"; "it returns 4.1 times as many"; "(303 per instance against 295), but these answers fall on 37 distinct
  points rather than 144, about eight answers per point. Keeping the archive recovers 109. The controls' archives
  likewise hold 50-57 distinct interior points against about 9 in their greedy answers"
Hypervolume (last paragraph; from the pooled scoring of rounds 10 and 11, one best front for all rows):
  "With the origin as reference, the exact answers from the two reference points differ by 0.0012, and the controls
  score slightly higher than tchI. With the estimated nadir as reference, the LP-estimated ideal point leads by about
  0.06, for the exact solver and for the networks alike."
Restatements: abstract / introduction / conclusion "0.3% ... and 27%"; introduction and Section 7 "from 3-4% to 28%";
Section 6 "0.32% ... 27%", "0.6 ... against 22.9"; Section 7.7 "4.1 rather than at least 5 times".

The sentences on the matched losses (30.1% against 3.6%, 22.3 and 26.5 points) are in
text_sec7_4_reference_point_gain.py; those on the controls' answers from outside the window (86-88%, medians) in
text_appF4_controls_interior_answers.py; the box and the window shares in text_appF4_instances_and_window.py.

An 'interior answer' is a Pareto-optimal answer off the boundary of the front; the trained networks' numbers are for
greedy decoding at 30k steps, means over 3 seeds, unless a step is named. tch = control (PMOCO's loss, uniform
preferences), tchP = control with PMOCO's sampler, tchI = our loss from the LP-estimated ideal point.

Reads: data/kp3/kp3_exact.json, kp3_exact11.json; results/summaries/round10_summary10.json (summary / learned,
       by_mode_final), results/summaries/rounds10_11_pooled_summary.json (hypervolume against the one best front).
Run:   python tables/text_sec7_4_three_objectives.py
"""
import sys
import numpy as np
from _check import Check, half_up
from _kp3 import exact, in_window, summary, pooled, add, claim

c = Check("Section 7.4: three objectives, in-text numbers")

# ---- exact solvers ----
P, G, rows = exact()
st = {}
for kind in ("far", "ideal"):
    inside, interior, grid_pts, all_int, outside = [], [], [], [], 0
    for r in rows:
        off = np.array([x is False for x in r["boundary"][kind]]); inw = in_window(kind, P, r); Z = np.array(r["answers"][kind])
        inside.append(inw[G:].sum()); interior.append((inw & off)[G:].sum()); all_int.append(off.sum())
        grid_pts.append(len(np.unique(np.round(Z[:G][off[:G]], 9), axis=0)))
        outside += int((off & ~inw).sum())
    st[kind] = dict(inside=np.mean(inside), interior=np.mean(interior), grid_pts=np.mean(grid_pts), all_int=np.mean(all_int), outside=outside)
claim(c, "exact interior answers from outside the estimated window (both references, all 88,400 solves)", "None",
      st["far"]["outside"] + st["ideal"]["outside"] == 0, note=f"origin {st['far']['outside']}, LP ideal {st['ideal']['outside']}")
add(c, "origin: random preferences per instance inside the estimated window", "15", st["far"]["inside"], 0)
add(c, "origin: of those, returning an interior point", "3.2", st["far"]["interior"], 1)
add(c, "origin: share of all random preferences", "0.32%", st["far"]["interior"] / (len(P) - G), 2, "%", 100)
add(c, "LP ideal: random preferences per instance inside the estimated window", "930", st["ideal"]["inside"], 0)
add(c, "LP ideal: of those, returning an interior point", "271", st["ideal"]["interior"], 0)
add(c, "LP ideal: share of all random preferences", "27%", st["ideal"]["interior"] / (len(P) - G), 0, "%", 100)
add(c, "105-weight grid, distinct interior points per instance, origin (also Sec 6)", "0.6", st["far"]["grid_pts"], 1)
add(c, "105-weight grid, distinct interior points per instance, LP ideal (also Sec 6)", "22.9", st["ideal"]["grid_pts"], 1)
add(c, "abstract / introduction / conclusion: exact interior share, origin", "0.3%", st["far"]["interior"] / (len(P) - G), 1, "%", 100)

# ---- trained networks ----
S10 = summary("round10_summary10.json")["summary"]; L = S10["learned"]; A = S10["by_mode_final"]
g = lambda mode, key: A[mode]["greedy"][key]
seeds = lambda mode, step, key: [L[f"{mode}-t{step}_s{k}"]["greedy"][key] for k in range(3)]
ti = seeds("tchI", 30000, "ihit_rand"); ctl = seeds("tch", 30000, "ihit_rand") + seeds("tchP", 30000, "ihit_rand")
add(c, "tchI, interior-answer share over seeds", "26–29%", (min(ti), max(ti)), 0, "%", 100, sep="–")
add(c, "both controls, interior-answer share over seeds", "2–5%", (min(ctl), max(ctl)), 0, "%", 100, sep="–")
claim(c, "on every seed tchI answers ... as many preferences with an interior point as either control", "at least five times", min(ti) >= 5 * max(ctl),
      note=f"smallest tchI seed / largest control seed = {min(ti) / max(ctl):.2f}")
exact_rate = st["ideal"]["interior"] / (len(P) - G); at10k = float(np.mean(seeds("tchI", 10000, "ihit_rand")))
claim(c, "tchI and the exact solver's rate from the same reference point", "tchI reaches it within 10k steps", at10k >= exact_rate,
      note=f"tchI at 10k steps {100 * at10k:.1f}%, at 30k {100 * g('tchI', 'ihit_rand'):.1f}%; exact solver {100 * exact_rate:.1f}%")
lo, hi = sorted((g("tch", "ihit_rand"), g("tchP", "ihit_rand")))
add(c, "controls, interior-answer share (means over seeds)", "3.3–3.6%", (lo, hi), 1, "%", 100, sep="–")
far_rate = st["far"]["interior"] / (len(P) - G)
word = {9: "nine", 10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen"}
ratio = (lo / far_rate, hi / far_rate)
c.add("controls' share over the exact solver's from the origin", "ten to eleven times",
      " to ".join(word.get(int(half_up(x, 0)), f"{x:.0f}") for x in ratio) + " times", note="ratios of the unrounded shares")
c.items[-1]["raw"] = f"{ratio[0]:.4g}, {ratio[1]:.4g}"
add(c, "introduction / Section 7: from the controls to tchI", "from 3–4% to 28%", (lo, hi, g("tchI", "ihit_rand")), 0, "%", 100, sep=("–", "% to "), prefix="from ")
best = max(g("tch", "hits"), g("tchP", "hits"))
add(c, "distinct interior points, tchI over the better control (also Sec 7.7)", "4.1", g("tchI", "hits") / best, 1)
n_tchI = (len(P) - G) * g("tchI", "ihit_rand") + G * g("tchI", "ihit_grid")           # over all 1,105 preferences, per instance
add(c, "preferences answered with an interior point per instance: tchI against the exact solver", "303 per instance against 295",
    (n_tchI, st["ideal"]["all_int"]), 0, sep=" per instance against ")
add(c, "tchI: distinct interior points", "37", g("tchI", "hits"), 0)
add(c, "exact solver from the LP ideal: distinct interior points", "144", S10["ex_ideal"]["hits_all"], 0)
claim(c, "tchI: answers per distinct point", "about eight answers per point", 7.5 <= n_tchI / g("tchI", "hits") < 8.5, note=f"{n_tchI / g('tchI', 'hits'):.2f}")
add(c, "tchI: distinct interior points in the archive", "109", A["tchI"]["arch"]["hits"], 0)
al, ah = sorted((A["tch"]["arch"]["hits"], A["tchP"]["arch"]["hits"]))
add(c, "controls: distinct interior points in the archive", "50–57", (al, ah), 0, sep="–")
add(c, "control: distinct interior points in the greedy answers", "9", g("tch", "hits"), 0, note="the paper says 'about 9'")
add(c, "control, PMOCO's sampler: distinct interior points in the greedy answers", "9", g("tchP", "hits"), 0)

# ---- hypervolume, against the one best front of rounds 10 and 11 ----
T = pooled()["part3"]; B = T["by_mode_final"]
add(c, "HV, origin as reference: exact LP ideal minus exact origin", "0.0012", T["ex_ideal"]["hv_origin"] - T["ex_far"]["hv_origin"], 4)
hv0 = {m: B[m]["greedy"]["hv_origin"] for m in ("tch", "tchP", "tchI")}
claim(c, "HV, origin as reference", "the controls score slightly higher than tchI", min(hv0["tch"], hv0["tchP"]) > hv0["tchI"],
      note=", ".join(f"{m} {v:.4f}" for m, v in hv0.items()))
hvn = {m: B[m]["greedy"]["hv_nadir"] for m in B}
add(c, "HV, nadir as reference: exact LP ideal minus exact origin", "0.06", T["ex_ideal"]["hv_nadir"] - T["ex_far"]["hv_nadir"], 2, note="the paper says 'about 0.06'")
add(c, "HV, nadir as reference: tchI minus the control", "0.06", hvn["tchI"] - hvn["tch"], 2, note="the paper says 'about 0.06'")
add(c, "HV, nadir as reference: tchI minus the control with PMOCO's sampler", "0.06", hvn["tchI"] - hvn["tchP"], 2)
add(c, "HV, nadir as reference: PMOCO's loss, LP ideal minus origin", "0.06", hvn["tchU"] - hvn["tch"], 2)
add(c, "HV, nadir as reference: our loss, LP ideal minus origin", "0.06", hvn["tchI"] - hvn["tchS"], 2)
sys.exit(c.done())
