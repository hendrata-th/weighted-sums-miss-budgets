"""Appendix F.4, paragraph 'Checks': the checks of the exact three-objective answers.

  "No exact interior answer comes from a preference outside its estimated window, from either reference point, and the
   ideal side's exact interior share is 86 times the far side's. One check of the exact solver failed. For 2 of the
   88,400 programs (one instance, two ideal-side preferences), a point in a learned archive has a better Tchebycheff
   value than the exact answer, by 1.8e-7 relative. ... Both points are on the boundary. We re-solved the first stage of
   all 88,400 programs: no other answer moved, and no boundary flag changes ... We solved the 88,400 programs of the
   matched losses' two scalarisations with this guard; none of their answers is beaten by any point found, and none of
   their interior answers comes from outside its estimated window."

What is recomputed here, from the exact files and the learned archives:
  * interior (off-boundary) exact answers at preferences outside the estimated window, for all four scalarisations;
  * the ratio of the exact interior-answer shares (1,000 random preferences), ideal side over far side;
  * 'beaten': for every exact program, the best Tchebycheff value over every point found by anything (the exact answers
    of the four scalarisations and every learned archive of rounds 10 and 11) is compared with the exact answer's
    value; the answer is beaten if the best is better by more than 1e-8 relative (the test of the summaries). For the
    beaten ones the script reports the instance, the preference, the relative difference, whether a learned archive
    of round 10 (where the check first failed) holds a better point, and the boundary flags of both points.
The re-solve of stage 1 of all 88,400 programs is a separate, slow job (tables/summarise/stage1_scan.py, about an hour
of CPU time); its output is stored as results/summaries/round10_stage1_scan.json and read here.

Reads: data/kp3/kp3_exact.json, kp3_exact11.json; the archives ('arch') of every
       results/knapsack_three_objectives/round10/ev10_*.json and results/matched_controls/round11/ev11m3_*.json;
       results/summaries/round10_stage1_scan.json.
Run:   python tables/text_appF4_checks.py          (about 20 seconds)
"""
import glob, json, os, sys
import numpy as np
from _check import Check, options
from _kp3 import R10, R11, KINDS, exact, in_window, values, tcheb, on_boundary, stage1_scan, add, claim

c = Check("Appendix F.4, 'Checks'")
P, G, rows = exact(); results = options()[0]

# ---- window and interior shares of the exact answers ----
outside, share = {}, {}
for kind in KINDS:
    off = np.array([[x is False for x in r["boundary"][kind]] for r in rows])
    outside[kind] = int(sum((off[i] & ~in_window(kind, P, r)).sum() for i, r in enumerate(rows))); share[kind] = off[:, G:].mean()
claim(c, "exact interior answers from outside the estimated window, either reference point", "No",
      outside["far"] + outside["ideal"] == 0, note=f"far {outside['far']}, ideal {outside['ideal']}")
add(c, "exact interior share, ideal side over far side", "86", share["ideal"] / share["far"], 0)

# ---- every archive point of both rounds, per instance (item sets as bit masks) ----
arch10 = [set() for _ in rows]; arch = [set() for _ in rows]
for exp, pattern, sets in ((R10, "ev10_*.json", (arch10, arch)), (R11, "ev11m3_*.json", (arch,))):
    for f in sorted(glob.glob(os.path.join(results, *exp, pattern))):
        with open(f) as fh: nets = json.load(fh)["nets"]
        for net in nets.values():
            for k, masks in enumerate(net["arch"]):
                for s in sets: s[k].update(masks)

beaten = {kind: [] for kind in KINDS}; n_programs = 0
for k, r in enumerate(rows):
    X = np.array(r["X"]); masks = np.array(sorted(arch[k]), np.int64); in10 = np.array([m in arch10[k] for m in masks.tolist()])
    E = np.unique(np.concatenate([np.array(r["answers"][kind]) for kind in KINDS]), axis=0)
    A = values(masks, X)
    # a point dominated by an exact answer cannot have the best value of any scalarisation: drop those to save time
    keep = np.ones(len(A), bool)
    for lo in range(0, len(A), 2000):
        a = A[lo:lo + 2000]
        keep[lo:lo + 2000] = ~((E[None] >= a[:, None]).all(2) & (E[None] > a[:, None]).any(2)).any(1)
    pool = np.concatenate([E, A[keep]]); A10 = A[in10]                       # A10: the archive points of round 10
    for kind in KINDS:
        Z = np.array(r["answers"][kind]); v, sense = tcheb(kind, P, Z, r); n_programs += len(Z) if kind in ("far", "ideal") else 0
        for lo in range(0, len(P), 64):
            Pb = P[lo:lo + 64]
            val = tcheb(kind, Pb, pool, r, pairs=True)[0] * sense                      # (preferences, points); larger is better
            j = val.argmax(1); best = val[np.arange(len(Pb)), j] * sense; vb = v[lo:lo + 64]
            for t in np.where(sense * (best - vb) > 1e-8 * np.abs(vb) + 1e-12)[0]:
                best10 = (tcheb(kind, Pb[t], A10, r, pairs=True)[0] * sense).max() * sense       # the best value among round 10's archives
                beaten[kind].append(dict(instance=r["i"], pref=lo + int(t), rel=abs(best[t] - vb[t]) / abs(vb[t]),
                                         archive10=bool(sense * (best10 - vb[t]) > 1e-8 * abs(vb[t]) + 1e-12),
                                         exact_on_boundary=bool(r["boundary"][kind][lo + t]), better_on_boundary=on_boundary(pool[j[t]], r["pair_fronts"])))

b = beaten["far"] + beaten["ideal"]
c.add("exact answers beaten by a point found, origin and LP ideal", "2 of the 88,400", f"{len(b)} of the {n_programs:,}")
where = f"{len({x['instance'] for x in b})} instance(s), {len(beaten['ideal'])} ideal-side and {len(beaten['far'])} far-side preferences"
c.add("where", "one instance, two ideal-side preferences",
      "one instance, two ideal-side preferences" if len({x["instance"] for x in b}) == 1 and len(beaten["ideal"]) == 2 and not beaten["far"] else where,
      note="; ".join(f"instance {x['instance']}, preference {x['pref']}" for x in b))
claim(c, "a learned archive of round 10 holds a point with a better value, for each beaten program", "a point in a learned archive",
      all(x["archive10"] for x in b) and len(b) > 0)
for x in b:
    m, e = f"{x['rel']:.1e}".split("e")
    c.add(f"relative difference, instance {x['instance']}, preference {x['pref']}", "1.8·10−7", f"{m}·10−{abs(int(e))}" if int(e) < 0 else f"{m}·10{int(e)}")
    c.items[-1]["raw"] = f"{x['rel']:.6g}"
claim(c, "exact answer and better point on the boundary, for each beaten program", "Both points are on the boundary",
      all(x["exact_on_boundary"] and x["better_on_boundary"] for x in b) and len(b) > 0)
claim(c, "matched losses' two scalarisations: answers beaten by any point found", "none", not beaten["farS"] and not beaten["idealR"],
      note=f"farS {len(beaten['farS'])}, idealR {len(beaten['idealR'])}")
claim(c, "matched losses' two scalarisations: interior answers from outside the estimated window", "none", outside["farS"] + outside["idealR"] == 0,
      note=f"farS {outside['farS']}, idealR {outside['idealR']}")

# ---- the re-solve of stage 1 (stored output of tables/summarise/stage1_scan.py) ----
drifts = stage1_scan()
if drifts is None:
    print("   results/summaries/round10_stage1_scan.json is missing: run tables/summarise/stage1_scan.py (about an hour of CPU time)")
else:
    known = {(x["instance"], kind, x["pref"]) for kind in ("far", "ideal") for x in beaten[kind]}
    other = [x for x in drifts if (x[0], x[1], x[2]) not in known]
    claim(c, "stage 1 re-solved for all 88,400 programs: answers that moved, besides the beaten ones", "no other answer moved", not other,
          note=f"{len(drifts)} stored answers are worse than their stage-1 value" + ("" if not other else f"; others: {other[:5]}"))
    claim(c, "stage 1 re-solved: boundary flags that change", "no boundary flag changes", all(x[5] == x[6] for x in drifts))
sys.exit(c.done())
