"""In-text numbers of Section 7.5 (bi-objective TSP with exact fronts, n = 13).

Reads every evaluation of the TSP experiment:
    results/tsp13/round06/ev_tsp6_orig.json                       published TSP20 model, zero-shot
    results/tsp13/round06/ev_tsp6_ft_<loss>_t{10000,30000}.json   fine-tunes at 10k and 30k steps
    results/tsp13/round06/ev_tsp6_sc_<loss>_t{30000,100000}.json  from scratch at 30k and 100k steps
with loss = ws, tch, tchI, bud, pen and five seeds each.

Not checked here: the Tchebycheff windows of 34% (TSP) and 13% (knapsack), which belong to Lemma 20 / Proposition 21.

How the sentences are read:
  * "A weighted-sum loss stays at the sweep's level, with 7-10% unsupported recall and 23-26% worst regret":
    the range over every weighted-sum checkpoint (fine-tuned 10k and 30k, from scratch 30k and 100k) in the greedy
    and sel views, seed means; the worst regret range runs over r1 and r2.
  * "its from-scratch 'wins' are within one point of the sweep": the seed means of ws from scratch (100k, sel) are
    below the sweep's by less than one point in both directions (the note also gives the per-seed margins).
  * "10k steps of weighted-sum fine-tuning bring its recall down to 8%": greedy view, the protocol in which the
    published model scores 20.4%.
  * "31% -> 37% recall": tch and tchI fine-tuned 30k steps, sel view.
  * "Keeping every rollout again gives 7-9% worst regret for every fine-tuned loss": archive view of the five
    30k-step fine-tunes, range over r1 and r2 of the seed means.
Statements made in words are compared as words. Rounding as Python formats.

    python tables/text_sec7_5_tsp.py [--results DIR] [--json FILE]
"""
import glob, json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _check import Check, options

RES = options()[0]
LOSSES = ("ws", "tch", "tchI", "bud", "pen")


def pool(rows, k):
    """One method over the instances: recall from the summed hit counts, the other scores averaged over instances."""
    n = sum(r[k]["n"] for r in rows); nu = sum(r[k]["n_uns"] for r in rows)
    out = dict(uns=sum(r[k]["hit_uns"] for r in rows) / max(nu, 1), sup=sum(r[k]["hit_sup"] for r in rows) / max(n - nu, 1), n=n, n_uns=nu)
    for m in ("hv_ratio", "r1_anc_max", "r2_anc_max"): out[m] = float(np.mean([r[k][m] for r in rows]))
    return out


res = {}                                                     # same 40 instances in every file: merge the methods
for f in sorted(glob.glob(os.path.join(RES, "tsp13", "round06", "ev_tsp6_*.json"))):
    rows = json.load(open(f))["rows"]
    res.update({k: pool(rows, k) for k in rows[0] if isinstance(rows[0][k], dict)})
o, ext = res["oracle_ws"], res["oracle_ext"]


def seeds(name, view):
    return [res[k] for k in sorted(res) if re.fullmatch(re.escape(name) + r"(_s\d+)?_" + view, k)]


def mean(vs, m, scale=100.0): return scale * float(np.mean([v[m] for v in vs]))


def wins(vs): return sum(v["r1_anc_max"] < o["r1_anc_max"] and v["r2_anc_max"] < o["r2_anc_max"] for v in vs)


c = Check("Section 7.5 in-text numbers (bi-objective TSP, n = 13)")
c.add("share of unsupported Pareto points", "75%", 100 * o["n_uns"] / o["n"], "{:.0f}%")
c.add("exact sweep r1/r2", "24.6/22.8%", f"{100 * o['r1_anc_max']:.1f}/{100 * o['r2_anc_max']:.1f}%")
c.add("exact sweep HV", "0.959", o["hv_ratio"], "{:.3f}")
same = all(ext[m] == o[m] for m in ("r1_anc_max", "r2_anc_max"))
c.add("generous and practical sweep", "coincide", "coincide" if same else "differ",
      note=f"practical sweep {100 * ext['r1_anc_max']:.1f}/{100 * ext['r2_anc_max']:.1f}")

ws = [seeds(f"ws-{a}", v) for a in ("ft-t10000", "ft-t30000", "sc-t30000", "sc-t100000") for v in ("greedy", "sel")]
u = [mean(s, "uns") for s in ws]; r = [mean(s, m) for s in ws for m in ("r1_anc_max", "r2_anc_max")]
c.add("weighted-sum loss, greedy and sel, all checkpoints: unsupported recall", "7–10%", f"{min(u):.0f}–{max(u):.0f}%", note=f"{min(u):.2f} to {max(u):.2f}")
c.add("weighted-sum loss, greedy and sel, all checkpoints: worst regret", "23–26%", f"{min(r):.0f}–{max(r):.0f}%",
      note=f"{min(r):.2f} to {max(r):.2f}; the lowest is r2 of ws from scratch at 100k, sel, 22.5 in Table 11")
s = seeds("ws-sc-t100000", "sel"); m1 = 100 * o["r1_anc_max"] - mean(s, "r1_anc_max"); m2 = 100 * o["r2_anc_max"] - mean(s, "r2_anc_max")
w = [v for v in s if v["r1_anc_max"] < o["r1_anc_max"] and v["r2_anc_max"] < o["r2_anc_max"]]
p1 = [100 * (o["r1_anc_max"] - v["r1_anc_max"]) for v in w]; p2 = [100 * (o["r2_anc_max"] - v["r2_anc_max"]) for v in w]
c.add("ws from scratch (100k, sel): its wins against the sweep", "within one point", "within one point" if 0 < max(m1, m2) < 1 else "not within one point",
      note=f"seed means below the sweep by {m1:.1f} / {m2:.1f}; the {len(w)} winning seeds by {min(p1):.1f}-{max(p1):.1f} in r1 and {min(p2):.1f}-{max(p2):.1f} in r2")
for loss in ("tch", "tchI", "bud", "pen"):
    s = seeds(f"{loss}-ft-t30000", "sel")
    c.add(f"{loss} fine-tuned (30k, sel): seeds beating the sweep in both directions", "5 of 5", f"{wins(s)} of {len(s)}")
for view in ("greedy", "sel"):
    c.add(f"published TSP20 model, zero-shot, {view}", "beats the sweep", "beats the sweep" if wins(seeds("orig", view)) else "does not beat the sweep")
c.add("ws fine-tuned for 10k steps: unsupported recall (greedy)", "8%", mean(seeds("ws-ft-t10000", "greedy"), "uns"), "{:.0f}%",
      note=f"sel view: {mean(seeds('ws-ft-t10000', 'sel'), 'uns'):.1f}%; published model {mean(seeds('orig', 'greedy'), 'uns'):.1f}% greedy, {mean(seeds('orig', 'sel'), 'uns'):.1f}% sel")
a, b = mean(seeds("tch-ft-t30000", "sel"), "uns"), mean(seeds("tchI-ft-t30000", "sel"), "uns")
c.add("moving the reference point: unsupported recall, tch -> tchI (fine-tuned, sel)", "31% → 37%", f"{a:.0f}% → {b:.0f}%")
ar = [mean(seeds(f"{loss}-ft-t30000", "arch"), m) for loss in LOSSES for m in ("r1_anc_max", "r2_anc_max")]
a10 = [mean(seeds(f"{loss}-ft-t10000", "arch"), m) for loss in LOSSES for m in ("r1_anc_max", "r2_anc_max")]
z = seeds("orig", "arch")
c.add("archive view, every fine-tuned loss (30k): worst regret", "7–9%", f"{min(ar):.0f}–{max(ar):.0f}%",
      note=f"{min(ar):.2f} to {max(ar):.2f}; 10k checkpoints {min(a10):.2f} to {max(a10):.2f}; zero-shot published model {mean(z, 'r1_anc_max'):.1f} / {mean(z, 'r2_anc_max'):.1f}")
t = seeds("tchI-ft-t30000", "sel")
c.add("hypervolume: exact sweep", "0.959", o["hv_ratio"], "{:.3f}")
c.add("hypervolume: tchI fine-tuned, sel", "0.988", mean(t, "hv_ratio", 1.0), "{:.3f}")
q1 = mean(t, "r1_anc_max") / (100 * o["r1_anc_max"]); q2 = mean(t, "r2_anc_max") / (100 * o["r2_anc_max"])
c.add("worst regret, tchI fine-tuned (sel) against the sweep", "halves", "halves" if round(q1, 1) == 0.5 and round(q2, 1) == 0.5 else f"x{q1:.2f} / x{q2:.2f}",
      note=f"ratios {q1:.2f} / {q2:.2f}")
sys.exit(c.done())
