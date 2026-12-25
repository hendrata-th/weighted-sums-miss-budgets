"""In-text numbers of Section 7.1 ("Published solvers miss unsupported points"), with the sentences that restate them:
"3 to 11 times" (abstract and Section 1), "the second time at n = 200 by 0.6 and 0.5 points" (Section 7.7), and the
NSGA-II run times of Appendix F.7.

Sentences covered (Section 7.1 unless marked):
  "find supported points 3 to 6 times more often than unsupported ones at n = 50, and 3.5 to 11 times more often at
   n = 100 and 200"; "the supported points alone score 0.973, above PMOCO, while missing 78% of the front";
  "EMNH's own rollouts reach 50% of them, but keeping one answer per weight leaves 13%";
  "Its unsupported recall is 13-17%, and its worst regrets are only 2.5 to 3.7 points below the exact sweep's,
   although its hypervolume is higher on both problems"; "NHDE-P ... beats the sweep in both directions on both
   problems, by 4 to 17 points"; "PMOCO's knapsack model loses to the sweep in its own protocol"; "Every set of
   rollouts beats the sweep"; "NSGA-II ... halves the sweep's worst regret on knapsack";
  "takes 2 seconds per instance at n = 100 and 20-50 seconds at n = 200";
  "the ratio of supported to unsupported recall rises from 6 to 9 for PMOCO and from 6 to 11 for EMNH. It stays
   between 3 and 4 for NHDE-P, and between 1.0 and 1.3 for NSGA-II. More of the front is unsupported (87% and 91%),
   yet the exact sweep's worst regret falls, from 18.5/20.1% at n = 50 to 13.9/12.2% and 9.8/9.7%";
  "PMOCO's published models still lose to the sweep in both directions at both sizes in their own protocol, and
   EMNH's returned set is within a point of it at n = 200. NHDE-P beats the sweep at every size, by more than half
   at n = 200, and so does every archive of rollouts. NSGA-II with 10^6 evaluations beats the sweep at n = 100 but
   not at n = 200".
  Section 7.7: "Twice we predicted that EMNH's returned set would not beat the sweep, and twice it did by a small
   margin, the second time at n = 200 by 0.6 and 0.5 points" (the first time: KP50, in the first scoring, before the
   float32 values were matched to the exact front).
  Appendix F.7: "NSGA-II with 40,000 evaluations takes about 2.5 seconds per KP50 instance on one core, and with 10^6
   evaluations about 50 seconds per KP100 instance and 105 seconds per KP200 instance".
Not covered here: the first sentences of the section on graph hosts and power grids (38%, 7-21%), which belong to the
graph tables; "almost exact on TSP" (NSGA-II on TSP13) is the last row of Table 3.

Statements without a number ("loses", "beats", "halves", "within a point") are registered as claims: the paper
column says "yes", the recomputed column says whether the criterion named in the label holds, and the note gives the
values. Ranges ("3 to 6", "13-17%") are registered as their two ends. Differences and ratios are computed from the
unrounded values.

Files read (per-instance rows; pooled as in the evaluation scripts: recall = points found / points on the 40 fronts
together, everything else = mean over instances):
  n = 50     knapsack_pmoco_kp50/round04/ev_pm4_sc_tch_t40000.json (PMOCO's published model, keys orig_*),
             published_solvers/round08/pub8_emnh_kp50.json, pub8_nhde_kp50.json, nsga8_kp50_p100g400.json
  n = 100/200  knapsack_100_200/round08/ev8_pm100_orig.json, ev8_pm200_orig.json,
             published_solvers/round08/pub8_emnh_kp{100,200}.json, pub8_nhde_kp{100,200}.json, nsga8_kp{100,200}_p200g5000.json
  TSP13      tsp13/round06/ev_tsp6_orig.json, published_solvers/round08/pub8_emnh_tsp.json, pub8_nhde_tsp.json
  first scoring (Section 7.7)   published_solvers/round07/pub_emnh_kp.json
  run times of the exact fronts: the field 'secs' of data/kp/kp100_fronts.json and kp200_fronts.json (measured when
             the fronts were built); run times of NSGA-II: the field 'secs' of the rows
             of the nsga8 files (measured with 16 instances in parallel).

    python tables/text_sec7_1_published.py [--results DIR] [--json FILE]
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _check import Check, load, DATA


def pooled(rows, key):
    """One method over all instances: pooled recall, instance means of everything else."""
    n = sum(r[key]["n"] for r in rows); nu = sum(r[key]["n_uns"] for r in rows)
    return dict(sup=sum(r[key]["hit_sup"] for r in rows) / (n - nu), uns=sum(r[key]["hit_uns"] for r in rows) / nu,
                hv=float(np.mean([r[key]["hv_ratio"] for r in rows])), uns_share=nu / n,
                r1=100 * float(np.mean([r[key]["r1_anc_max"] for r in rows])), r2=100 * float(np.mean([r[key]["r2_anc_max"] for r in rows])))


def yes(b): return "yes" if b else "no"
def rr(v): return f"{v['r1']:.1f}/{v['r2']:.1f}"
def beats(v, o): return v["r1"] < o["r1"] and v["r2"] < o["r2"]          # better than the sweep in both directions
def loses(v, o): return v["r1"] > o["r1"] and v["r2"] > o["r2"]          # worse than the sweep in both directions


def main():
    c = Check("Section 7.1 text (published solvers); restated in the abstract, Sections 1 and 7.7; NSGA-II times of App. F.7")
    S = {}
    pm = load("knapsack_pmoco_kp50", "round04", "ev_pm4_sc_tch_t40000.json")["rows"]
    em = load("published_solvers", "round08", "pub8_emnh_kp50.json")["rows"]
    nh = load("published_solvers", "round08", "pub8_nhde_kp50.json")["rows"]
    ns = {50: load("published_solvers", "round08", "nsga8_kp50_p100g400.json")}
    S[50] = dict(sweep=pooled(em, "oracle_ws"), pm=pooled(pm, "orig_greedy"), pm_arch=pooled(pm, "orig_arch"), em=pooled(em, "EMNH_sel"),
                 em_arch=pooled(em, "EMNH_arch"), nh=pooled(nh, "NHDE-P_sel"), ns=pooled(ns[50]["rows"], "NSGA2"))
    for n in (100, 200):
        pm = load("knapsack_100_200", "round08", f"ev8_pm{n}_orig.json")["rows"]
        em = load("published_solvers", "round08", f"pub8_emnh_kp{n}.json")["rows"]
        nh = load("published_solvers", "round08", f"pub8_nhde_kp{n}.json")["rows"]
        ns[n] = load("published_solvers", "round08", f"nsga8_kp{n}_p200g5000.json")
        S[n] = dict(sweep=pooled(em, "oracle_ws"), pm=pooled(pm, "orig_greedy"), pm_arch=pooled(pm, "orig_arch"), em=pooled(em, "EMNH_sel"),
                    em_arch=pooled(em, "EMNH_arch"), nh=pooled(nh, "NHDE-P_sel"), ns=pooled(ns[n]["rows"], "NSGA2"))
    pm = load("tsp13", "round06", "ev_tsp6_orig.json")["rows"]
    em = load("published_solvers", "round08", "pub8_emnh_tsp.json")["rows"]
    nh = load("published_solvers", "round08", "pub8_nhde_tsp.json")["rows"]
    T = dict(sweep=pooled(em, "oracle_ws"), pm=pooled(pm, "orig_greedy"), pm_arch=pooled(pm, "orig_arch"), em=pooled(em, "EMNH_sel"),
             em_arch=pooled(em, "EMNH_arch"), nh=pooled(nh, "NHDE-P_sel"))
    ratio = {n: {m: S[n][m]["sup"] / S[n][m]["uns"] for m in ("pm", "em", "nh", "ns")} for n in S}
    neural = ("pm", "em", "nh")                                   # each in its own protocol: PMOCO greedy, EMNH and NHDE-P returned sets

    # ---- supported found more often than unsupported
    r50 = [ratio[50][m] for m in neural]; rbig = [ratio[n][m] for n in (100, 200) for m in neural]
    c.add("ratio sup./unsup. recall, three neural solvers, n = 50: lowest", "3", min(r50), "{:.0f}")
    c.add("ratio sup./unsup. recall, three neural solvers, n = 50: highest", "6", max(r50), "{:.0f}")
    c.add("ratio sup./unsup. recall, three neural solvers, n = 100, 200: lowest", "3.5", min(rbig), "{:.1f}")
    c.add("ratio sup./unsup. recall, three neural solvers, n = 100, 200: highest", "11", max(rbig), "{:.0f}")
    c.add("abstract and Sec. 1, '3 to 11 times': lowest over the three sizes", "3", min(r50 + rbig), "{:.0f}")
    c.add("abstract and Sec. 1, '3 to 11 times': highest over the three sizes", "11", max(r50 + rbig), "{:.0f}")
    c.add("HV ratio of the supported points alone, n = 50", "0.973", S[50]["sweep"]["hv"], "{:.3f}")
    c.add("claim: that is above PMOCO's HV ratio (greedy)", "yes", yes(S[50]["sweep"]["hv"] > S[50]["pm"]["hv"]), note=f"PMOCO {S[50]['pm']['hv']:.3f}")
    c.add("share of the front the supported points miss, n = 50", "78%", 100 * S[50]["sweep"]["uns_share"], "{:.0f}%")
    c.add("EMNH, every rollout: unsupported recall, n = 50", "50%", 100 * S[50]["em_arch"]["uns"], "{:.0f}%")
    c.add("EMNH, one answer per weight: unsupported recall, n = 50", "13%", 100 * S[50]["em"]["uns"], "{:.0f}%")

    # ---- per-budget regret, KP50 and TSP13
    u = [100 * S[50]["em"]["uns"], 100 * T["em"]["uns"]]
    c.add("EMNH returned set, unsupported recall on KP50 / TSP13: lower", "13", min(u), "{:.0f}")
    c.add("EMNH returned set, unsupported recall on KP50 / TSP13: higher", "17%", max(u), "{:.0f}%")
    d = [P["sweep"][k] - P["em"][k] for P in (S[50], T) for k in ("r1", "r2")]
    c.add("EMNH returned set, points below the sweep's worst regret: smallest", "2.5", min(d), "{:.1f}")
    c.add("EMNH returned set, points below the sweep's worst regret: largest", "3.7", max(d), "{:.1f}")
    c.add("claim: EMNH's HV ratio is above the sweep's on KP50 and TSP13", "yes", yes(S[50]["em"]["hv"] > S[50]["sweep"]["hv"] and T["em"]["hv"] > T["sweep"]["hv"]),
          note=f"{S[50]['em']['hv']:.3f} vs {S[50]['sweep']['hv']:.3f}, {T['em']['hv']:.3f} vs {T['sweep']['hv']:.3f}")
    d = [P["sweep"][k] - P["nh"][k] for P in (S[50], T) for k in ("r1", "r2")]
    c.add("claim: NHDE-P beats the sweep both ways on KP50 and TSP13", "yes", yes(beats(S[50]["nh"], S[50]["sweep"]) and beats(T["nh"], T["sweep"])),
          note=f"{rr(S[50]['nh'])} vs {rr(S[50]['sweep'])}, {rr(T['nh'])} vs {rr(T['sweep'])}")
    c.add("NHDE-P, points below the sweep's worst regret: smallest", "4", min(d), "{:.0f}")
    c.add("NHDE-P, points below the sweep's worst regret: largest", "17", max(d), "{:.0f}")
    c.add("claim: PMOCO's KP50 model (greedy) loses to the sweep both ways", "yes", yes(loses(S[50]["pm"], S[50]["sweep"])),
          note=f"{rr(S[50]['pm'])} vs {rr(S[50]['sweep'])}")
    c.add("claim: every set of rollouts (EMNH, PMOCO) beats the sweep on KP50 and TSP13", "yes",
          yes(all(beats(P[m], P["sweep"]) for P in (S[50], T) for m in ("em_arch", "pm_arch"))),
          note=f"KP50 {rr(S[50]['em_arch'])}, {rr(S[50]['pm_arch'])}; TSP13 {rr(T['em_arch'])}, {rr(T['pm_arch'])}")
    q = [S[50]["ns"][k] / S[50]["sweep"][k] for k in ("r1", "r2")]
    c.add("claim: NSGA-II 'halves' the sweep's worst regret on KP50 (0.4 to 0.6 of it, both ways)", "yes", yes(all(0.4 <= x <= 0.6 for x in q)),
          note=f"ratios {q[0]:.2f}, {q[1]:.2f}")

    # ---- at 100 and 200 items
    secs = {}
    for n in (100, 200):
        with open(os.path.join(DATA, "kp", f"kp{n}_fronts.json")) as f: secs[n] = np.array([h["secs"] for h in json.load(f)[:40]])
    c.add("exact front, seconds per instance, n = 100 (mean of the stored times)", "2", float(secs[100].mean()), "{:.0f}")
    c.add("exact front, seconds per instance, n = 200 (range of the stored times)", "20–50", f"{secs[200].min():.0f}–{secs[200].max():.0f}",
          note=f"mean {secs[200].mean():.0f}, median {np.median(secs[200]):.0f}; run times depend on the machine and on how many instances ran in parallel")
    c.add("ratio sup./unsup. recall, PMOCO (greedy), n = 50", "6", ratio[50]["pm"], "{:.0f}")
    c.add("ratio sup./unsup. recall, PMOCO (greedy), n = 200", "9", ratio[200]["pm"], "{:.0f}")
    c.add("ratio sup./unsup. recall, EMNH, n = 50", "6", ratio[50]["em"], "{:.0f}")
    c.add("ratio sup./unsup. recall, EMNH, n = 200", "11", ratio[200]["em"], "{:.0f}")
    c.add("ratio sup./unsup. recall, NHDE-P, lowest of the three sizes", "3", min(ratio[n]["nh"] for n in S), "{:.0f}")
    c.add("ratio sup./unsup. recall, NHDE-P, highest of the three sizes", "4", max(ratio[n]["nh"] for n in S), "{:.0f}")
    c.add("ratio sup./unsup. recall, NSGA-II, lowest of the three sizes", "1.0", min(ratio[n]["ns"] for n in S), "{:.1f}")
    c.add("ratio sup./unsup. recall, NSGA-II, highest of the three sizes", "1.3", max(ratio[n]["ns"] for n in S), "{:.1f}")
    c.add("unsupported share of the front, n = 100", "87%", 100 * S[100]["sweep"]["uns_share"], "{:.0f}%")
    c.add("unsupported share of the front, n = 200", "91%", 100 * S[200]["sweep"]["uns_share"], "{:.0f}%")
    for n, (p1, p2) in ((50, ("18.5", "20.1%")), (100, ("13.9", "12.2%")), (200, ("9.8", "9.7%"))):
        c.add(f"exact sweep, worst r1, n = {n}", p1, S[n]["sweep"]["r1"], "{:.1f}")
        c.add(f"exact sweep, worst r2, n = {n}", p2, S[n]["sweep"]["r2"], "{:.1f}%")
    c.add("claim: PMOCO's published models (greedy) lose to the sweep both ways at n = 100 and 200", "yes",
          yes(all(loses(S[n]["pm"], S[n]["sweep"]) for n in (100, 200))), note=f"{rr(S[100]['pm'])} vs {rr(S[100]['sweep'])}, {rr(S[200]['pm'])} vs {rr(S[200]['sweep'])}")
    m200 = [S[200]["sweep"][k] - S[200]["em"][k] for k in ("r1", "r2")]
    c.add("claim: EMNH's returned set is within a point of the sweep at n = 200, both ways", "yes", yes(all(abs(x) < 1 for x in m200)),
          note=f"{rr(S[200]['em'])} vs {rr(S[200]['sweep'])}")
    c.add("claim: NHDE-P beats the sweep both ways at n = 50, 100 and 200", "yes", yes(all(beats(S[n]["nh"], S[n]["sweep"]) for n in S)))
    q = [S[200]["nh"][k] / S[200]["sweep"][k] for k in ("r1", "r2")]
    c.add("claim: at n = 200 NHDE-P's worst regret is under half the sweep's, both ways", "yes", yes(all(x < 0.5 for x in q)),
          note=f"ratios {q[0]:.2f}, {q[1]:.2f}")
    c.add("claim: every archive of rollouts (EMNH, PMOCO) beats the sweep at all three sizes", "yes",
          yes(all(beats(S[n][m], S[n]["sweep"]) for n in S for m in ("em_arch", "pm_arch"))))
    c.add("claim: NSGA-II with 10^6 evaluations beats the sweep both ways at n = 100", "yes", yes(beats(S[100]["ns"], S[100]["sweep"])),
          note=f"{rr(S[100]['ns'])} vs {rr(S[100]['sweep'])}")
    c.add("claim: NSGA-II with 10^6 evaluations does not beat the sweep at n = 200", "yes", yes(not beats(S[200]["ns"], S[200]["sweep"])),
          note=f"{rr(S[200]['ns'])} vs {rr(S[200]['sweep'])}")

    # ---- Section 7.7: "twice it did by a small margin, the second time at n = 200 by 0.6 and 0.5 points"
    old = load("published_solvers", "round07", "pub_emnh_kp.json")["rows"]; e7 = pooled(old, "EMNH_sel"); o7 = pooled(old, "oracle_ws")
    c.add("Sec. 7.7, claim: EMNH's returned set beat the sweep both ways when first scored (KP50, unmatched)", "yes",
          yes(beats(e7, o7)), note=f"{rr(e7)} vs {rr(o7)}")
    c.add("Sec. 7.7: EMNH's returned set below the sweep at n = 200, r1 (points)", "0.6", m200[0], "{:.1f}")
    c.add("Sec. 7.7: EMNH's returned set below the sweep at n = 200, r2 (points)", "0.5", m200[1], "{:.1f}")

    # ---- Appendix F.7: NSGA-II run times, seconds per instance (mean of the stored per-instance times)
    for n, p in ((50, "2.5"), (100, "50"), (200, "105")):
        t = float(np.mean([r["NSGA2"]["secs"] for r in ns[n]["rows"]]))
        c.add(f"App. F.7: NSGA-II seconds per KP{n} instance ({'40,000' if n == 50 else '10^6'} evaluations)", p, t, "{:.1f}" if n == 50 else "{:.0f}",
              note="stored times were measured with 16 instances in parallel" if n == 50 else "")
    return c.done()


if __name__ == "__main__":
    sys.exit(main())
