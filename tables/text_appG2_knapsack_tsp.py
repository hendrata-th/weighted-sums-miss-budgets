"""In-text numbers of Appendix G.2 that concern knapsack (n <= 50) and TSP, and the sentence of Section 7.7 on
archive thinning.

Paragraph -> files (all under results/):
  "The two sweeps" (KP50, TSP13 and the knapsack law of Section 7.3 only)
      knapsack_pmoco_kp50/round06/ev_pm6_parity.json, tsp13/round06/ev_tsp6_*.json      (identical sweeps)
      knapsack_own_model/round04/ev_kp4_*.json                                          (17.4% against 17.8%)
      knapsack_own_model/round02/ev_kp_*.json      Table 8's policies, for "every beat count ... is the same under
                                                   either definition" (on KP50 and TSP13 the two sweeps are identical)
  "Published checkpoints in three views" (the table: KP50 and TSP13 rows)
      knapsack_pmoco_kp50/round04/ev_pm4_sc_tch_t40000.json     the published KP50 model ('orig'), three views
      tsp13/round06/ev_tsp6_orig.json                           the published TSP20 model at n = 13
      knapsack_pmoco_kp50/round06/ev_pm6_parity.json            Table 9's samples, for "by under one point"
  "Training length and archive thinning" (knapsack part) and Section 7.7, "the share of distinct samples falls
  from 0.46 to 0.26"
      knapsack_own_model/round03/ev_kp3_*.json                  archive recall at 1,500 and 15,000 steps
      <any experiment>/round03/diag3.json                       distinct-sample fraction, no bonus and bonus 0.01
      knapsack_own_model/round04/diag4.json                     distinct-sample fraction, bonus 0.1 and 0.3
      knapsack_own_model/round02_long/ev_kp_*.json              only for the note (round02 against the 5x longer run)
    The printed "70% -> 57%" is the pen archive between 1,500 and 15,000 steps; "0.46" is bud at 1,500 steps
    without bonus and "0.26-0.28" the range of bud at 15,000 steps over the entropy bonuses 0, 0.01, 0.1, 0.3.
  "Anchoring"
      knapsack_own_model/round02/ev_kp_*.json                   budgets with no feasible answer (r1_fail)
    "about 1.4% of budgets" is the number of budgets (exact Pareto values) at which a budget policy returns no
    feasible answer in the r1 direction, per seed, over the 1,670 Pareto values of the 60 instances, mean of bud
    and pen. The size of the misses, "0.06-1.3%", was measured on the policies' answers, which are not stored in
    the result files: it is not recomputed here.
  "Budget range on PMOCO"
      knapsack_pmoco_kp50/round05/ev_pm5_A_*.json               old checkpoints scored on [0, U2] ('bud') and over
                                                                the front range ('bud+R'), without retraining
      knapsack_pmoco_kp50/round05/ev_pm5_B_pRsc_{bud,pen}_t160000.json   retrained over the front range
      knapsack_own_model/round05/ev_kp5_*.json                  "does no harm" on the law of Section 7.3
  "TSP from scratch"
      tsp13/round06/ev_tsp6_sc_*.json, ev_tsp6_ft_{tch,tchI}_t30000.json
    "Two pre-stated TSP predictions failed": the four TSP predictions T1-T4 written down before the run are
    evaluated here with the criteria of tables/summarise/summarise06.py (item 2).

Statements made in words are compared as words (the note gives the numbers). Rounding as Python formats.

    python tables/text_appG2_knapsack_tsp.py [--results DIR] [--json FILE]
"""
import glob, json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _check import Check, options

RES = options()[0]


def pool(rows, k):
    """One method over the instances: recall from the summed hit counts, failures summed, the other scores averaged."""
    n = sum(r[k]["n"] for r in rows); nu = sum(r[k]["n_uns"] for r in rows)
    out = dict(uns=sum(r[k]["hit_uns"] for r in rows) / max(nu, 1), sup=sum(r[k]["hit_sup"] for r in rows) / max(n - nu, 1), n=n, n_uns=nu)
    for m in ("hv_ratio", "r1_anc_max", "r2_anc_max"): out[m] = float(np.mean([r[k][m] for r in rows]))
    for m in ("r1_fail", "r2_fail"): out[m] = float(np.sum([r[k][m] for r in rows]))
    return out


def load_sizes(*parts):
    """Files of our instance law (one size per file; round05 has two files per size, with different methods):
    merge the rows of the same instance (n, i), then pool every method."""
    by = {}
    for f in sorted(glob.glob(os.path.join(RES, *parts))):
        for r in json.load(open(f))["rows"]: by.setdefault((r["n"], r["i"]), {}).update(r)
    rows = list(by.values())
    return {k: pool(rows, k) for k in set.intersection(*[{k for k in r if isinstance(r[k], dict)} for r in rows])}


def load_merged(*parts):
    """Files on the same instances (PMOCO's 40, the 40 TSP instances): pool each file, merge the methods."""
    res = {}
    for f in sorted(glob.glob(os.path.join(RES, *parts))):
        rows = json.load(open(f))["rows"]
        res.update({k: pool(rows, k) for k in rows[0] if isinstance(rows[0][k], dict)})
    return res


def seeds(res, name, view):
    return [res[k] for k in sorted(res) if re.fullmatch(re.escape(name) + r"(_s\d+)?_" + view, k)]


def mean(vs, m, scale=100.0): return scale * float(np.mean([v[m] for v in vs]))


def wins(vs, o): return sum(v["r1_anc_max"] < o["r1_anc_max"] and v["r2_anc_max"] < o["r2_anc_max"] for v in vs)


c = Check("Appendix G.2 in-text numbers (knapsack n <= 50 and TSP)")

# ------------------------------------------------------------------ The two sweeps
kp50 = load_merged("knapsack_pmoco_kp50", "round06", "ev_pm6_parity.json")
tsp = load_merged("tsp13", "round06", "ev_tsp6_*.json")
for name, r in (("KP50", kp50), ("TSP13", tsp)):
    g, p = r["oracle_ws"], r["oracle_ext"]
    c.add(f"two sweeps, {name}: worst regrets", "identical", "identical" if all(g[m] == p[m] for m in ("r1_anc_max", "r2_anc_max")) else "different",
          note=f"generous {100 * g['r1_anc_max']:.1f} / {100 * g['r2_anc_max']:.1f}, practical {100 * p['r1_anc_max']:.1f} / {100 * p['r2_anc_max']:.1f}")
own4 = load_sizes("knapsack_own_model", "round04", "ev_kp4_*.json")
c.add("two sweeps, knapsack law of Section 7.3: generous, r1", "17.4%", 100 * own4["oracle_ws"]["r1_anc_max"], "{:.1f}%")
c.add("two sweeps, knapsack law of Section 7.3: practical, r1", "17.8%", 100 * own4["oracle_ext"]["r1_anc_max"], "{:.1f}%",
      note=f"r2: {100 * own4['oracle_ws']['r2_anc_max']:.1f} against {100 * own4['oracle_ext']['r2_anc_max']:.1f}")
# "every beat count except those on K_N is the same under either definition": Table 8's counts (round02 policies)
# against the practical sweep, which was scored on the same 60 instances in round04
short = load_sizes("knapsack_own_model", "round02", "ev_kp_*.json"); gen, prac = short["oracle_ws"], own4["oracle_ext"]; changed = []
for mode in ("ws", "tch", "tchI", "bud", "pen"):
    for view in ("sel", "arch"):
        s = seeds(short, mode, view)
        for d in ("r1", "r2"):
            a = sum(v[d + "_anc_max"] < gen[d + "_anc_max"] for v in s); b = sum(v[d + "_anc_max"] < prac[d + "_anc_max"] for v in s)
            if a != b: changed.append(f"{mode}, {view}, {d}: {a}/{len(s)} against the generous sweep, {b}/{len(s)} against the practical one")
c.add("knapsack law of Section 7.3: Table 8's beat counts under the practical sweep", "the same", "the same" if not changed else "not the same",
      note="; ".join(changed))

# ------------------------------------------------------------------ Published checkpoints in three views
pub = load_merged("knapsack_pmoco_kp50", "round04", "ev_pm4_sc_tch_t40000.json")
PAPER = {("KP50", "greedy"): ("0.949", "24.3 / 22.7"), ("KP50", "sel"): ("0.964", "21.2 / 19.1"), ("KP50", "arch"): ("0.978", "17.4 / 14.2"),
         ("TSP13", "greedy"): ("0.978", "16.0 / 15.4"), ("TSP13", "sel"): ("0.986", "11.7 / 11.8"), ("TSP13", "arch"): ("0.995", "8.2 / 7.0")}
for (name, view), (p_hv, p_reg) in PAPER.items():
    v = seeds(pub if name == "KP50" else tsp, "orig", view)
    c.add(f"published checkpoint, {name}, {view}: HV ratio", p_hv, mean(v, "hv_ratio", 1.0), "{:.3f}")
    c.add(f"published checkpoint, {name}, {view}: worst r1 / r2", p_reg, (mean(v, "r1_anc_max"), mean(v, "r2_anc_max")))
for name, r, p_reg, p_hv in (("KP50", pub, "18.5 / 20.1", "0.973"), ("TSP13", tsp, "24.6 / 22.8", "0.959")):
    g = r["oracle_ws"]
    c.add(f"published checkpoint table, {name}: exact sweep r1 / r2", p_reg, (100 * g["r1_anc_max"], 100 * g["r2_anc_max"]))
    c.add(f"published checkpoint table, {name}: exact sweep HV", p_hv, g["hv_ratio"], "{:.3f}")
d = {(v, m[:2]): abs(mean(seeds(pub, "orig", v), m) - mean(seeds(kp50, "orig", v), m)) for v in ("greedy", "sel") for m in ("r1_anc_max", "r2_anc_max")}
top = max(d, key=d.get)
c.add("published KP50 checkpoint: this evaluation against Table 9's samples", "by under one point", "by under one point" if d[top] < 1 else f"by up to {d[top]:.1f} points",
      note=f"largest difference in worst regret {d[top]:.2f} points ({top[0]}, {top[1]})")

# ------------------------------------------------------------------ Training length and archive thinning
own3 = load_sizes("knapsack_own_model", "round03", "ev_kp3_*.json")
ar = lambda res, name: mean(seeds(res, name, "arch"), "uns")
long_ = load_sizes("knapsack_own_model", "round02_long", "ev_kp_*.json")
c.add("archive recall of the pen policy, 1,500 -> 15,000 steps", "70% → 57%", f"{ar(own3, 'pen-t1500'):.0f}% → {ar(own3, 'pen-t15000'):.0f}%",
      note=f"bud: {ar(own3, 'bud-t1500'):.0f}% → {ar(own3, 'bud-t15000'):.0f}%; default length against the five times longer run: "
           f"pen {ar(short, 'pen'):.0f}% → {ar(long_, 'pen'):.0f}%, bud {ar(short, 'bud'):.0f}% → {ar(long_, 'bud'):.0f}%")
diag = {}
for f in sorted(glob.glob(os.path.join(RES, "*", "round03", "diag3.json"))) + [os.path.join(RES, "knapsack_own_model", "round04", "diag4.json")]:
    diag.update(json.load(open(f)))
dist = lambda run, step: float(np.mean([v["distinct"] for k, v in diag.items() if re.fullmatch(re.escape(run) + rf"_s\d+_t{step}", k)]))
d0 = dist("k3_bud", 1500); late = {b: dist(run, 15000) for b, run in (("0", "k3_bud"), ("0.01", "k3_budE"), ("0.1", "k4_budE0.1"), ("0.3", "k4_budE0.3"))}
c.add("fraction of distinct samples, bud at 1,500 steps", "0.46", d0, "{:.2f}")
c.add("fraction of distinct samples, bud at 15,000 steps, over the entropy bonuses", "0.26–0.28", f"{min(late.values()):.2f}–{max(late.values()):.2f}",
      note=", ".join(f"bonus {b}: {v:.3f}" for b, v in late.items()))
c.add("Section 7.7: 'falls from 0.46 to 0.26' (lowest of the four)", "0.26", min(late.values()), "{:.2f}")

# ------------------------------------------------------------------ Anchoring
npts = short["oracle_ws"]["n"]
fails = {m: float(np.mean([v["r1_fail"] for v in seeds(short, m, "sel")])) for m in ("bud", "pen", "penX")}
c.add("budgets with no feasible answer, bud and pen (sel), share of all budgets", "1.4%", 100 * (fails["bud"] + fails["pen"]) / 2 / npts, "{:.1f}%",
      note=f"per seed: bud {fails['bud']:.1f}, pen {fails['pen']:.1f} of {npts}")
c.add("training mass pushed to the ends of the budget range (penX against pen)", "only partly reduces these misses",
      "only partly reduces these misses" if 0 < fails["penX"] < fails["pen"] else "does not reduce these misses", note=f"{fails['pen']:.1f} → {fails['penX']:.1f} per seed")

# ------------------------------------------------------------------ Budget range on PMOCO
old = load_merged("knapsack_pmoco_kp50", "round05", "ev_pm5_A_*.json")
cut = []
for g in sorted({re.sub(r"_s\d+_sel$", "", k) for k in old if "+R" in k and k.endswith("_sel")}):
    cut.append(mean(seeds(old, g.replace("+R", ""), "sel"), "r1_anc_max") - mean(seeds(old, g, "sel"), "r1_anc_max"))
c.add(f"old checkpoints re-scored over the front range ({len(cut)} arms, sel): worst r1 lower by (points)", "3–5", f"{min(cut):.0f}–{max(cut):.0f}",
      note=f"{min(cut):.1f} to {max(cut):.1f}")
for m, paper in (("bud", "39 to 22"), ("pen", "100 to 22")):
    new = load_merged("knapsack_pmoco_kp50", "round05", f"ev_pm5_B_pRsc_{m}_t160000.json")
    f0 = float(np.mean([v["r1_fail"] for v in seeds(old, f"{m}-sc-t160000", "sel")])); fR = float(np.mean([v["r1_fail"] for v in seeds(old, f"{m}+R-sc-t160000", "sel")]))
    f1 = float(np.mean([v["r1_fail"] for v in seeds(new, f"{m}R-sc-t160000", "sel")]))
    c.add(f"budgets with no feasible answer (r1, sel, from scratch), {m}: [0, U2] to retrained over the front range", paper, f"{f0:.0f} to {f1:.0f}",
          note=f"re-scored without retraining: {fR:.0f}")
own5 = load_sizes("knapsack_own_model", "round05", "ev_kp5_*.json"); o5 = own5["oracle_ws"]; ok = []; txt = []
for m in ("bud", "pen"):
    a, b = seeds(own5, f"{m}R-t3000", "sel"), seeds(own5, f"{m}-t3000", "sel")
    wa = max(mean(a, "r1_anc_max"), mean(a, "r2_anc_max")); wb = max(mean(b, "r1_anc_max"), mean(b, "r2_anc_max"))
    ua, ub = ar(own5, f"{m}R-t3000"), ar(own5, f"{m}-t3000")
    ok.append(wins(a, o5) == len(a) and wa <= wb + 1 and ua >= ub - 3)
    txt.append(f"{m}: beats the sweep {wins(a, o5)}/{len(a)}, worst regret {wa:.1f} against {wb:.1f}, archive recall {ua:.1f}% against {ub:.1f}%")
c.add("front range on the knapsack law of Section 7.3", "does no harm", "does no harm" if all(ok) else "does harm", note="; ".join(txt))

# ------------------------------------------------------------------ TSP from scratch
o = tsp["oracle_ws"]
bad = {t: {m: [100 * v["r2_anc_max"] for v in seeds(tsp, f"{m}-sc-t{t}", "sel") if v["r2_anc_max"] >= o["r2_anc_max"]] for m in ("bud", "pen", "tchI")}
       for t in (30000, 100000)}
n30 = [len(bad[30000][m]) for m in ("bud", "pen", "tchI")]
c.add("from scratch, sel, 30k steps: seeds of bud, pen, tchI with r2 above the sweep's", "one seed each", "one seed each" if n30 == [1, 1, 1] else str(n30),
      note="at 100k steps: " + ", ".join(f"{m} {len(bad[100000][m])}" for m in ("bud", "pen", "tchI")))
allbad = [x for t in bad for m in bad[t] for x in bad[t][m]]
c.add("from scratch, sel: r2 of those seeds, both checkpoints", "26–37%", f"{min(allbad):.0f}–{max(allbad):.0f}%",
      note="; ".join(f"{t // 1000}k: " + ", ".join(f"{m} {'/'.join(f'{x:.2f}' for x in bad[t][m]) or '-'}" for m in bad[t]) for t in bad))
gain = mean(seeds(tsp, "tchI-ft-t30000", "sel"), "uns") - mean(seeds(tsp, "tch-ft-t30000", "sel"), "uns")
c.add("moving the reference point adds (points of unsupported recall, fine-tuned, sel)", "6", gain, "{:.0f}")
# the four TSP predictions written down before the run (their verdicts are also in results/summaries/round06_summary6.txt)
u_ = lambda name, view: mean(seeds(tsp, name, view), "uns") / 100; b_ = lambda name: wins(seeds(tsp, name, "sel"), o)
held = {
    "T1": all(u_(a, v) <= 0.15 and wins(seeds(tsp, a, v), o) <= max(1, len(seeds(tsp, a, v)) // 5)
              for a, v in (("orig", "greedy"), ("orig", "sel"), ("ws-ft-t30000", "sel"), ("ws-sc-t100000", "sel"))),
    "T2": all(b_(f"{m}-ft-t30000") >= 4 for m in ("tchI", "bud", "pen")),
    "T3": u_("tchI-ft-t30000", "sel") - u_("tch-ft-t30000", "sel") >= 0.10,
    "T4": b_("tchI-sc-t100000") >= 4 and b_("bud-sc-t100000") >= 4 and b_("ws-sc-t100000") <= 1,
}
failed = [k for k, v in held.items() if not v]
c.add("pre-stated TSP predictions that failed (T1-T4)", "Two", {0: "None", 1: "One", 2: "Two", 3: "Three", 4: "Four"}[len(failed)],
      note="not held: " + ", ".join(failed) + "; T1: the published model and the ws arms stay at the sweep's level; T3: the reference point adds "
           "at least 10 points; T4: from scratch at 100k, tchI and bud beat the sweep on at least 4 of 5 seeds and ws on at most 1 "
           f"(tchI {b_('tchI-sc-t100000')}/5, bud {b_('bud-sc-t100000')}/5, ws {b_('ws-sc-t100000')}/5)")
sys.exit(c.done())
