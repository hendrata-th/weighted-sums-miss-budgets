"""Section 7.3, paragraph "At 100 and 200 items", and the sentences of Section 7.7 about the same experiments.

In-text numbers regenerated:
  Section 7.3
    - n = 100, 10k steps: budgets "beat the exact sweep in both directions on 5 of 5 seeds in the sel view, while
      PMOCO's own loss ... beats it on none"
    - n = 200: "no fix beats the sweep on most seeds in the sel view with those 101 uniform conditions, even after
      30k steps"; "over the first 95% of the range tchI is far better than the sweep (4.2/3.7% against 8.6/8.5%)"
    - "Scored with conditions packed near the ends, or with its whole archive kept, the 30k-step budget model beats
      the sweep on 3 of 3 seeds, although NHDE-P's returned set (3.7/4.3%) remains the best result at this size"
  Section 7.7
    - "They did at n = 100 for budgets (5 of 5) but not for tchI (3 of 5 ...), and not at all at n = 200 after 5k steps"
    - tchI's archive "trails by 1.1-1.4 points at n = 100 and by more at n = 200" (against NHDE-P's returned set)
    - "Of the 15 predictions stated before the 30k-step follow-up (Appendix G.1), 10 held, including the end
      diagnosis and both capacity predictions. The 5 that failed are these: ... (1 and 0 of 3); training on
      end-packed conditions did not lower the worst regret of either at n = 200; and tchI's archive stayed about
      5 points behind NHDE-P in r1"

Reads
    results/knapsack_100_200/round08/ev8_pm{100,200}_orig.json, ev8_pm100_ft_t10000.json, ev8_pm200_ft_t5000.json
                                                             the 10k / 5k-step fine-tunes (`summary` blocks, as Table 13)
    results/knapsack_100_200/round09/ev9_p9_200_t30000_{u101,a101}.json   the 30k-step models (answers, as Table 14)
    results/knapsack_100_200/round08/ and round09/, every file scored against data/kp/kp200_fronts.json (`summary`
                                                             blocks): only for "remains the best result at this size"
    results/published_solvers/round08/pub8_nhde_kp{100,200}.json          NHDE-P's returned set (`summary` block)
    results/knapsack_100_200/round09/, every file            the 15 predictions stated before the 30k-step follow-up: their
                                                             HELD / NOT HELD verdicts are defined by the round's summariser,
                                                             tables/summarise/summarise09.py, which is run here on the result
                                                             files (its printed summary is discarded; the stored copy of its
                                                             output is results/summaries/round09_summary9.txt)
    data/kp/kp{100,200}_fronts.json, kp100c12.5_fronts.json, kp200c50_fronts.json   the exact fronts
The first-95% regrets are recomputed from the stored answers with the functions of tables/summarise/summarise09.py.

    python tables/text_sec7_3_kp100_kp200.py [--results DIR] [--json FILE]
Needs torch to be installed, because summarise09.py imports src/kp/kp_learn.py.
"""
import contextlib, glob, io, json, os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "summarise")]
from _check import Check, options, load
import summarise09 as S9
S9.RES = options()[0]
EXP = "knapsack_100_200"


def cell(s): return dict(r1=100 * s["r1_anc_max"], r2=100 * s["r2_anc_max"])
def beats(v, sw): return v["r1"] < sw["r1"] and v["r2"] < sw["r2"]


def group(summary, grp, view, sw):
    """One model group in one view: mean r1, mean r2, seeds beating the sweep, seeds."""
    pat = re.compile(rf"{re.escape(grp)}-t\d+_s\d+_{view}$")
    vs = [cell(v) for k, v in summary.items() if pat.match(k)]
    return float(np.mean([v["r1"] for v in vs])), float(np.mean([v["r2"] for v in vs])), sum(beats(v, sw) for v in vs), len(vs)


c = Check("Section 7.3 (At 100 and 200 items) and Section 7.7")
sw1 = cell(load(EXP, "round08", "ev8_pm100_orig.json")["summary"]["oracle_ws"]); f1 = load(EXP, "round08", "ev8_pm100_ft_t10000.json")["summary"]
sw2 = cell(load(EXP, "round08", "ev8_pm200_orig.json")["summary"]["oracle_ws"]); f2 = load(EXP, "round08", "ev8_pm200_ft_t5000.json")["summary"]
of = lambda g: f"{g[2]} of {g[3]}"

# ---------------------------------------------------------------- Section 7.3
b1 = group(f1, "budR-ft", "sel", sw1); t1 = group(f1, "tchI-ft", "sel", sw1); k1 = group(f1, "tch-ft", "sel", sw1)
c.add("7.3: n=100, 10k steps, sel: budgets, seeds beating the sweep", "5 of 5", of(b1))
c.add("7.3: n=100, 10k steps, sel: PMOCO's own loss (control), seeds beating the sweep", "none", "none" if k1[2] == 0 else str(k1[2]))
s200 = S9.sweep("200"); FIX = ("tchI-ftL", "tchIe-ftL", "budR-ftL", "budRe-ftL")
U = {(k[0], k[2]): S9.agg(vs, s200) for k, vs in S9.load_eval("ev9_p9_200_t30000_u101.json", "200", views=("sel", "arch")).items()}
A = {(k[0], k[2]): S9.agg(vs, s200) for k, vs in S9.load_eval("ev9_p9_200_t30000_a101.json", "200", views=("sel",)).items()}
most = [g for g in FIX if 2 * U[(g, "sel")]["nb"] > U[(g, "sel")]["ns"]] + [g for g in ("tchI-ft", "budR-ft") if 2 * group(f2, g, "sel", sw2)[2] > group(f2, g, "sel", sw2)[3]]
c.add("7.3: n=200, sel, 101 uniform conditions: fixes that beat the sweep on most seeds (5k and 30k steps)", "no", "no" if not most else ", ".join(most),
      note="30k steps: " + ", ".join(f"{g} {U[(g, 'sel')]['nb']}/{U[(g, 'sel')]['ns']}" for g in FIX))
t = U[("tchI-ftL", "sel")]
c.add("7.3: n=200, first 95% of the range: tchI (30k steps, sel)", "4.2/3.7", f"{t['i1']:.1f}/{t['i2']:.1f}", note=f"unrounded {t['i1']:.4g}/{t['i2']:.4g}")
c.add("7.3: n=200, first 95% of the range: exact sweep", "8.6/8.5", f"{s200['i1']:.1f}/{s200['i2']:.1f}", note=f"unrounded {s200['i1']:.4g}/{s200['i2']:.4g}")
c.add("7.3: n=200, 30k-step budget model, sel, end-packed conditions: seeds beating the sweep", "3 of 3", f"{A[('budR-ftL', 'sel')]['nb']} of {A[('budR-ftL', 'sel')]['ns']}")
c.add("7.3: n=200, 30k-step budget model, whole archive (uniform conditions): seeds beating the sweep", "3 of 3", f"{U[('budR-ftL', 'arch')]['nb']} of {U[('budR-ftL', 'arch')]['ns']}")
nh = {n: cell(load("published_solvers", "round08", f"pub8_nhde_kp{n}.json")["summary"]["NHDE-P_sel"]) for n in ("100", "200")}
c.add("7.3: n=200, NHDE-P's returned set: worst r1 / r2", "3.7/4.3", f"{nh['200']['r1']:.1f}/{nh['200']['r2']:.1f}",
      note=f"unrounded {nh['200']['r1']:.4g}/{nh['200']['r2']:.4g}")
ours = {}                                              # every model, view, checkpoint and condition set scored on the KP200 test instances
for f in sorted(glob.glob(os.path.join(options()[0], EXP, "round0[89]", "ev[89]_*.json"))):
    with open(f) as fh: d = json.load(fh)
    if os.path.basename(d["args"]["fronts"] or "") != "kp200_fronts.json": continue      # other size, or the capacity test (other fronts)
    s = d["summary"]
    for k, v in s.items():
        if k.startswith("oracle"): continue
        m = re.match(r"(.+)_s\d+_(greedy|sel|arch)$", k) or re.match(r"(.+)_(greedy|sel|arch)$", k)
        ours.setdefault((os.path.basename(f), m.group(1), m.group(2)), []).append(cell(v))
ours = {k: (float(np.mean([v["r1"] for v in vs])), float(np.mean([v["r2"] for v in vs]))) for k, vs in ours.items()}      # means over seeds
both = [k for k, v in ours.items() if v[0] < nh["200"]["r1"] and v[1] < nh["200"]["r2"]]
lo1 = min(ours, key=lambda k: ours[k][0]); lo2 = min(ours, key=lambda k: ours[k][1])
c.add("7.3: n=200, NHDE-P's returned set against every model, view, checkpoint and condition set of these experiments", "best",
      "best" if not both else "beaten in both regrets by " + ", ".join(" ".join(k) for k in both),
      note=f"{len(ours)} results (means over seeds), none lower in both regrets; lowest r1 {ours[lo1][0]:.2f} ({lo1[1]} {lo1[2]}, {lo1[0]}), "
           f"lowest r2 {ours[lo2][1]:.2f} with r1 {ours[lo2][0]:.2f} ({lo2[1]} {lo2[2]}, {lo2[0]})")

# ---------------------------------------------------------------- Section 7.7
c.add("7.7: n=100, sel: budgets, seeds beating the sweep", "5 of 5", of(b1))
c.add("7.7: n=100, sel: tchI, seeds beating the sweep", "3 of 5", of(t1))
n2 = group(f2, "tchI-ft", "sel", sw2)[2] + group(f2, "budR-ft", "sel", sw2)[2]
c.add("7.7: n=200, 5k steps, sel: seeds of tchI and budgets beating the sweep", "not at all", "not at all" if n2 == 0 else str(n2))
a1 = group(f1, "tchI-ft", "arch", sw1); d = sorted([a1[0] - nh["100"]["r1"], a1[1] - nh["100"]["r2"]])
c.add("7.7: n=100, tchI's archive behind NHDE-P's returned set (points, r1 and r2)", "1.1–1.4", f"{d[0]:.1f}–{d[1]:.1f}",
      note=f"r1 {a1[0]:.2f} - {nh['100']['r1']:.2f}, r2 {a1[1]:.2f} - {nh['100']['r2']:.2f}")
a2 = group(f2, "tchI-ft", "arch", sw2); d2 = [a2[0] - nh["200"]["r1"], a2[1] - nh["200"]["r2"]]
c.add("7.7: n=200, tchI's archive behind NHDE-P's returned set", "more", "more" if min(d2) > d[1] else "not more", note=f"{d2[0]:.1f} and {d2[1]:.1f} points")
with contextlib.redirect_stdout(io.StringIO()):               # the summariser prints its whole summary; only the verdicts are used
    pred = {p["tag"]: p["status"] for p in S9.main(["--results", options()[0]])["predictions"]}
c.add("7.7: predictions stated before the 30k-step follow-up", "15", str(len(pred)))
c.add("7.7: of which held", "10", str(sum(s == "HELD" for s in pred.values())))
c.add("7.7: held: the end diagnosis (M1) and both capacity predictions (Z2a, Z2b)", "held", "held" if all(pred[k] == "HELD" for k in ("M1", "Z2a", "Z2b")) else "not all held")
failed = sorted(k for k, s in pred.items() if s == "NOT HELD")
c.add("7.7: predictions that failed", "5", str(len(failed)), note=" ".join(failed))
c.add("7.7: the 5 that failed are L1, L2 (sel wins), L4, L4b (end-packed training), L6 (archive)", "L1 L2 L4 L4b L6", " ".join(failed))
c.add("7.7: n=200, 30k steps, sel, uniform conditions: seeds beating the sweep, tchI and budgets", "1 and 0 of 3",
      f"{U[('tchI-ftL', 'sel')]['nb']} and {U[('budR-ftL', 'sel')]['nb']} of {U[('budR-ftL', 'sel')]['ns']}")
low = [g for g, e in (("tchI-ftL", "tchIe-ftL"), ("budR-ftL", "budRe-ftL")) if U[(e, "sel")]["r1"] < U[(g, "sel")]["r1"] or U[(e, "sel")]["r2"] < U[(g, "sel")]["r2"]]
c.add("7.7: n=200, training on end-packed conditions: lowered a worst regret of tchI or budgets", "did not", "did not" if not low else "did for " + ", ".join(low),
      note="; ".join(f"{g} {U[(g, 'sel')]['r1']:.1f}/{U[(g, 'sel')]['r2']:.1f}" for g in FIX))
gap = U[("tchI-ftL", "arch")]["r1"] - nh["200"]["r1"]
c.add("7.7: n=200, tchI's 30k-step archive behind NHDE-P in r1 (points)", "5", gap, "{:.0f}", note=f"{U[('tchI-ftL', 'arch')]['r1']:.2f} - {nh['200']['r1']:.2f}")
sys.exit(c.done())
