"""Round-8 summary: the published solvers re-scored with snapped answers, NSGA-II, and PMOCO's published KP100 / KP200
models with their fine-tunes, followed by the predictions stated before the run (HELD / NOT HELD).

Every 'worst' is the anchored worst per-budget regret in % of the front's range, averaged over the 40 instances;
'beats' = lower than the exact (generous) weighted-sum sweep in BOTH directions. Recall = share of the exact front's
supported / unsupported values that some answer reaches.

Reads (each block is skipped when its files are missing):
    results/published_solvers/round08/pub8_{emnh,nhde}_{kp50,kp100,kp200,tsp}.json   EMNH and NHDE-P, raw answers
    results/published_solvers/round08/nsga8_kp{50,100,200}_p*g*.json                 NSGA-II
    results/knapsack_pmoco_kp50/round08/ev8_kpm_{r4,r5}.json     our knapsack model on PMOCO's KP50 instances, re-scored
    results/knapsack_100_200/round08/ev8_pm{100,200}_orig.json   PMOCO's published KP100 / KP200 models
    results/knapsack_100_200/round08/ev8_pm{100,200}_ft_t*.json  the fine-tunes (tch control, tchI, budR) per checkpoint
    results/knapsack_100_200/round08/ev8_pm{100,200}_zs.json     KP50-trained models applied zero-shot
    data/kp/kp{50,100,200}_fronts.json, data/tsp/tsp13_fronts.json                   the exact fronts

Prints the summary text (stored as results/summaries/round08_summary8.txt). The run wrote no JSON summary; --json
(or --out) writes the same numbers as JSON, per seed where the text reports seed counts (stored as
results/summaries/round08_summary8_all.json, regenerated after the run).

    python tables/summarise/summarise08.py [--results DIR] [--out DIR] [--json FILE] > summary8.txt

--results DIR   the results folder (default: results/ of this repository)
--out DIR       write summary8_all.json into DIR
--json FILE     write the JSON summary to FILE
Needs numpy and torch (src/kp/kp_learn.py, whose scoring functions are used, imports torch)."""
import argparse, glob, json, os, re, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src", "kp"))
from kp_learn import metrics, snap, envelope_max, extreme

ROUND = "round08"
ap = argparse.ArgumentParser(); ap.add_argument("--results", default=os.path.join(ROOT, "results")); ap.add_argument("--inst", type=int, default=40)
ap.add_argument("--out", default=None); ap.add_argument("--json", default=None)
A = ap.parse_args(); RES = os.path.abspath(A.results)
J = lambda f: json.load(open(f)) if os.path.exists(f) else None
PRED = []; OUT = {}


def pr(*x): print(*x, flush=True)


def find(pattern):
    """Result files of this round matching pattern, from every experiment folder, in file-name order."""
    return sorted(glob.glob(os.path.join(RES, "*", ROUND, pattern)), key=os.path.basename)


def one(name):
    """Path of one result file of this round (a path that does not exist if no experiment folder has it)."""
    f = find(name)
    return f[0] if f else os.path.join(RES, ROUND, name)


def summ(rows):
    """Aggregate per-instance metrics dicts into the summary used everywhere."""
    n = sum(r["n"] for r in rows); nu = sum(r["n_uns"] for r in rows)
    return dict(sup=sum(r["hit_sup"] for r in rows) / max(n - nu, 1), uns=sum(r["hit_uns"] for r in rows) / max(nu, 1),
                hv=float(np.mean([r["hv_ratio"] for r in rows])), r1=100 * float(np.mean([r["r1_anc_max"] for r in rows])),
                r2=100 * float(np.mean([r["r2_anc_max"] for r in rows])))


def from_file_summary(v):
    return dict(sup=v["sup_recall"], uns=v["uns_recall"], hv=v["hv_ratio"], r1=100 * v["r1_anc_max"], r2=100 * v["r2_anc_max"])


def fronts(tag):
    f = os.path.join(ROOT, "data", "kp", f"kp{tag}_fronts.json") if tag != "tsp" else os.path.join(ROOT, "data", "tsp", "tsp13_fronts.json")
    D = json.load(open(f))[:A.inst]
    if tag == "tsp": return [[(-x, -y) for x, y in h["pareto"]] for h in D], [np.array(h["supported"], bool) for h in D]
    return [[tuple(x) for x in h["pareto"]] for h in D], [np.array(h["supported"], bool) for h in D]


SWEEP = {}
def sweep(tag):
    if tag not in SWEEP:
        F, S = fronts(tag); g, e = [], []
        for par, sup in zip(F, S):
            g.append(metrics(par, sup, [p for p, s in zip(par, sup) if s]))
            ext = extreme(np.array([(-x, -y) for x, y in par])); e.append(metrics(par, sup, [p for p, k in zip(par, ext) if k]))
        npar = [len(p) for p in F]; nun = sum(int((~s).sum()) for s in S)
        SWEEP[tag] = dict(gen=summ(g), prac=summ(e), npar=float(np.mean(npar)), uns_share=nun / sum(npar))
    return SWEEP[tag]


def beats(v, sw): return v["r1"] < sw["r1"] and v["r2"] < sw["r2"]


def line(name, v, sw=None, extra=""):
    ratio = v["sup"] / v["uns"] if v["uns"] > 0 else float("inf")
    b = "" if sw is None else ("beats" if beats(v, sw) else "-")
    pr(f"  {name:38s} sup {100*v['sup']:5.1f}%  uns {100*v['uns']:5.1f}%  ratio {ratio:5.1f}  HV {v['hv']:.3f}  worst r1/r2 {v['r1']:5.1f} / {v['r2']:5.1f}  {b} {extra}")


def pub_scores(f, tag):
    """Published-solver file: both scorings (the 1e-9 test of round 7, and snapped) from the stored raw answers."""
    d = J(f)
    if d is None or "answers" not in d: return None
    F, S = fronts(tag); method = [k for k in d["summary"] if not k.startswith("oracle")][0].rsplit("_", 1)[0]; out = {}
    for v, ans in d["answers"].items():
        ans = [[tuple(x) for x in a] for a in ans]
        raw = [metrics(par, sup, envelope_max(a) if v == "arch" else a) for par, sup, a in zip(F, S, ans)]
        sn = []
        for par, sup, a in zip(F, S, ans):
            got, _ = snap(par, [tuple(x) for x in a]); sn.append(metrics(par, sup, envelope_max(got) if v == "arch" else got))
        out[f"{method}_{v}"] = dict(raw=summ(raw), snap=summ(sn), counts=d.get("snap", {}).get(v))
    return out


def group(summary, step=None):
    """Keys mode-name-tSTEP_sSEED_view -> {(mode-name, step, view): [values per seed]}."""
    G = {}
    for k, v in summary.items():
        m = re.match(r"(.+)-t(\d+)_s(\d+)_(greedy|sel|arch)$", k)
        if not m: continue
        G.setdefault((m.group(1), int(m.group(2)), m.group(4)), []).append(from_file_summary(v))
    return G


def seeds(summary):
    """The seed numbers in the order of group()'s lists (for the JSON summary only)."""
    G = {}
    for k in summary:
        m = re.match(r"(.+)-t(\d+)_s(\d+)_(greedy|sel|arch)$", k)
        if m: G.setdefault((m.group(1), int(m.group(2)), m.group(4)), []).append(int(m.group(3)))
    return G


def mean_of(vs): return {k: float(np.mean([v[k] for v in vs])) for k in vs[0]}


def check(tag, text, ok):
    if ok is None: PRED.append(f"{tag:4s} NO DATA   {text}")
    else: PRED.append(f"{tag:4s} {'HELD    ' if ok else 'NOT HELD'}  {text}")
    OUT.setdefault("predictions", []).append(dict(tag=tag, status="NO DATA" if ok is None else ("HELD" if ok else "NOT HELD"), text=text))


# ====================================================================================== item 1: re-scoring
pr("=" * 120); pr("ITEM 1. Re-scoring with float32 answers snapped to the exact Pareto values (round 7 scoring -> snapped)"); pr("=" * 120)
R1 = {}; O1 = OUT.setdefault("item1_rescoring", {})
for tag in ("kp50", "tsp"):
    sw = sweep("50" if tag == "kp50" else "tsp")["gen"]; pr(f"{tag}: exact sweep"); line("exact sweep (generous)", sw)
    O1[tag] = dict(sweep=sw)
    for m in ("emnh", "nhde"):
        f = one(f"pub8_{m}_{tag}.json"); P = pub_scores(f, "50" if tag == "kp50" else "tsp")
        if P is None: pr(f"  {m}: no results ({os.path.relpath(f, os.path.dirname(RES))})"); continue
        for k, v in P.items():
            line(k + " (round-7 scoring)", v["raw"], sw); line(k + " (snapped)", v["snap"], sw, f"counts [exact, snapped, near, total] {v['counts']}")
            R1[(tag, k)] = v
            O1[tag][k] = dict(round7_scoring=dict(v["raw"], beats=beats(v["raw"], sw)), snapped=dict(v["snap"], beats=beats(v["snap"], sw)),
                              counts_exact_snapped_near_total=v["counts"])
for tag in ("r4", "r5"):
    d = J(one(f"ev8_kpm_{tag}.json"))
    if d is None: pr(f"ours on PMOCO's law ({tag}): no results"); continue
    sw = from_file_summary(d["summary"]["oracle_ws"]); pr(f"ours on PMOCO's law, KP50 ({tag}):")
    G = group({k: v for k, v in d["summary"].items() if "~raw" not in k}); Graw = group({k.replace("~raw", ""): v for k, v in d["summary"].items() if "~raw" in k})
    GS = seeds({k: v for k, v in d["summary"].items() if "~raw" not in k}); O1[f"ours_{tag}"] = dict(sweep=sw)
    for key in sorted(G):
        if key[2] != "sel": continue
        a = mean_of(Graw[key]); b = mean_of(G[key])
        line(f"{key[0]} t{key[1]} sel, {len(G[key])} seeds (r4-7)", a, sw); line(f"{key[0]} t{key[1]} sel (snapped)", b, sw)
        R1[("ours", key[0])] = dict(raw=a, snap=b)
        O1[f"ours_{tag}"][key[0]] = dict(step=key[1], view="sel", seeds=len(G[key]), round7_scoring=dict(a, beats=beats(a, sw)),
                                         snapped=dict(b, beats=beats(b, sw)),
                                         per_seed=[dict(seed=s, round7_scoring=x, snapped=y) for s, x, y in zip(GS[key], Graw[key], G[key])])

g = lambda tag, k: R1.get((tag, k))
v1, v2 = g("kp50", "NHDE-P_sel"), g("kp50", "EMNH_sel")
check("R1a", "snapping raises KP50 supported recall by >= 15 points for NHDE-P sel and EMNH sel",
      None if not (v1 and v2) else all(x["snap"]["sup"] - x["raw"]["sup"] >= 0.15 for x in (v1, v2)))
v3 = g("tsp", "NHDE-P_sel")
check("R1b", "NHDE-P sel (snapped) beats the exact sweep in both directions on KP50 and on TSP13",
      None if not (v1 and v3) else beats(v1["snap"], sweep("50")["gen"]) and beats(v3["snap"], sweep("tsp")["gen"]))
check("R1c", "EMNH sel: snapping lowers its KP50 worst regret by >= 1 point in both directions",
      None if not v2 else (v2["raw"]["r1"] - v2["snap"]["r1"] >= 1 and v2["raw"]["r2"] - v2["snap"]["r2"] >= 1))
check("R1d", "snapped supported/unsupported recall ratio >= 3 for EMNH sel and NHDE-P sel on KP50",
      None if not (v1 and v2) else all(x["snap"]["sup"] >= 3 * x["snap"]["uns"] for x in (v1, v2)))
ours = [v for (t, k), v in R1.items() if t == "ours" and (k.startswith("pm-tchI") or k.startswith("pm-budR"))]
check("R1e", "ours on PMOCO's law (tchI, budR front range; sel): snapping lowers worst regret by >= 1 point in at least one direction, each",
      None if len(ours) < 2 else all(max(v["raw"]["r1"] - v["snap"]["r1"], v["raw"]["r2"] - v["snap"]["r2"]) >= 1 for v in ours))

# ====================================================================================== items 2-5 by size
SC = {}; SEEDS = {}; O2 = OUT.setdefault("sizes", {})
for n in ("50", "100", "200"):
    S = sweep(n); sw = S["gen"]
    pr("=" * 120); pr(f"KP{n}: 40 instances, {S['npar']:.0f} Pareto values per instance, {100*S['uns_share']:.1f}% unsupported"); pr("=" * 120)
    line("exact sweep (generous)", sw); line("exact sweep (practical)", S["prac"])
    SC[(n, "sweep")] = sw
    o = O2[n] = dict(pareto_values_per_instance=S["npar"], unsupported_share=S["uns_share"], sweep_generous=sw, sweep_practical=S["prac"],
                     pmoco_published={}, published_snapped={}, nsga={}, models={})
    if n != "50":
        d = J(one(f"ev8_pm{n}_orig.json"))
        if d:
            for v in ("greedy", "sel", "arch"):
                x = from_file_summary(d["summary"][f"orig_{v}"]); line(f"PMOCO published KP{n}, {v}", x, sw); SC[(n, f"pmoco_{v}")] = x
                o["pmoco_published"][v] = dict(x, beats=beats(x, sw))
        for m in ("emnh", "nhde"):
            P = pub_scores(one(f"pub8_{m}_kp{n}.json"), n)
            if P:
                for k, v in P.items():
                    line(k + " (snapped)", v["snap"], sw); SC[(n, k)] = v["snap"]; o["published_snapped"][k] = dict(v["snap"], beats=beats(v["snap"], sw))
    else:
        for (t, k), v in R1.items():
            if t == "kp50": SC[(n, k)] = v["snap"]
    for f in find(f"nsga8_kp{n}_p*g*.json"):
        d = J(f); k = os.path.basename(f)[len(f"nsga8_kp{n}_"):-5]; x = from_file_summary(d["summary"]["NSGA2"])
        line(f"NSGA-II {k}", x, sw, f"(dominating exact: {d['summary']['NSGA2'].get('dominating_exact_total', '?')})"); SC[(n, f"nsga_{k}")] = x
        o["nsga"][k] = dict(x, beats=beats(x, sw), dominating_exact_total=d["summary"]["NSGA2"].get("dominating_exact_total"))
    if n == "50": continue
    for f in sorted(find(f"ev8_pm{n}_ft_t*.json"), key=lambda p: int(re.findall(r"_t(\d+)", p)[-1])) + [one(f"ev8_pm{n}_zs.json")]:
        d = J(f)
        if d is None: continue
        G = group(d["summary"]); GS = seeds(d["summary"])
        for key in sorted(G):
            vs = G[key]; mv = mean_of(vs); nb = sum(beats(v, sw) for v in vs); SEEDS[(n, key)] = GS[key]
            line(f"{key[0]} t{key[1]} {key[2]}", mv, sw, f"beats on {nb}/{len(vs)} seeds"); SC[(n, key)] = (mv, nb, len(vs), vs)
            o["models"].setdefault(key[0], {}).setdefault(f"t{key[1]}", {})[key[2]] = dict(
                mean=mv, mean_beats=beats(mv, sw), beats=nb, seeds=len(vs), per_seed=[dict(v, seed=s, beats=beats(v, sw)) for s, v in zip(GS[key], vs)])

# ====================================================================================== predictions at scale
def get(n, k): return SC.get((n, k))
def fin(n, mode, view):
    """Final fine-tune checkpoint of a mode at size n: (mean, beats, seeds, per-seed)."""
    c = [(k[1], v) for k, v in SC.items() if k[0] == n and isinstance(k[1], tuple) and k[1][0] == f"{mode}-ft" and k[1][2] == view]
    return max(c)[1] if c else None
both = lambda n: [n2 for n2 in ("100", "200")]
x = [get(n, "pmoco_greedy") for n in ("100", "200")]
check("S1", "PMOCO's published model (greedy, its own protocol) loses to the exact sweep in >= 1 direction at n = 100 and 200",
      None if None in x else all(not beats(v, get(n, "sweep")) for v, n in zip(x, ("100", "200"))))
x = [get(n, k) for n in ("100", "200") for k in ("pmoco_greedy", "EMNH_sel", "NHDE-P_sel")]
check("S2", "supported/unsupported recall ratio >= 3 for PMOCO greedy, EMNH sel and NHDE-P sel at n = 100 and 200",
      None if None in x else all(v["sup"] >= 3 * v["uns"] for v in x))
x = [get(n, "NHDE-P_sel") for n in ("100", "200")]
check("S3", "NHDE-P sel beats the exact sweep in both directions at n = 100 and 200",
      None if None in x else all(beats(v, get(n, "sweep")) for v, n in zip(x, ("100", "200"))))
x = get("200", "EMNH_sel")
check("S4", "EMNH sel does NOT beat the exact sweep in both directions at n = 200", None if x is None else not beats(x, get("200", "sweep")))
x = get("200", "nsga_p200g5000")
check("S5", "NSGA-II (pop 200 x 5000 generations) loses to the exact sweep in >= 1 direction at n = 200", None if x is None else not beats(x, get("200", "sweep")))
a, b = fin("100", "tchI", "sel"), fin("200", "tchI", "sel")
check("F1", "PMOCO tchI fine-tune (sel) beats the exact sweep in both directions on >= 4 of 5 seeds at n = 100", None if a is None else a[1] >= 4)
check("F2", "PMOCO tchI fine-tune (sel) beats the exact sweep in both directions on >= 2 of 3 seeds at n = 200", None if b is None else b[1] >= 2)
a, b = fin("100", "budR", "sel"), fin("200", "budR", "sel")
check("F3", "PMOCO budR fine-tune (sel) beats the exact sweep both ways on >= 4/5 seeds at n = 100 and >= 2/3 at n = 200",
      None if (a is None or b is None) else (a[1] >= 4 and b[1] >= 2))
a, b = fin("100", "tch", "greedy"), fin("200", "tch", "greedy")
check("F4", "control (PMOCO's own loss, same fine-tune; greedy) beats the exact sweep both ways on <= 1 seed at each size",
      None if (a is None or b is None) else (a[1] <= 1 and b[1] <= 1))
x = [(fin(n, "tchI", "greedy"), get(n, "pmoco_greedy")) for n in ("100", "200")]
check("F5", "tchI fine-tune (greedy) reaches >= 2x the unsupported recall of PMOCO's published model (greedy) at n = 100 and 200",
      None if any(p is None or q is None for p, q in x) else all(p[0]["uns"] >= 2 * q["uns"] for p, q in x))
x = [(fin(n, "tchI", "arch"), get(n, "NHDE-P_sel")) for n in ("100", "200")]
check("F6", "tchI fine-tune archive is within 1 point of NHDE-P sel, or better, in both directions at n = 100 and 200",
      None if any(p is None or q is None for p, q in x) else all(p[0]["r1"] <= q["r1"] + 1 and p[0]["r2"] <= q["r2"] + 1 for p, q in x))
zs = [v for k, v in SC.items() if k[0] == "100" and isinstance(k[1], tuple) and k[1][0] == "tchI-sc" and k[1][2] == "greedy"]
zseed = [v for k, v in SEEDS.items() if k[0] == "100" and k[1][0] == "tchI-sc" and k[1][2] == "greedy"]
pg = get("100", "pmoco_greedy")
check("Z1", "KP50-trained PMOCO tchI (from scratch) zero-shot at n = 100 (greedy) beats PMOCO's published KP100 model (greedy) both ways on >= 3 seeds",
      None if (not zs or pg is None) else sum(beats(v, pg) for v in zs[0][3]) >= 3)
if zs and pg is not None:
    OUT["Z1_zero_shot_kp100_greedy"] = dict(seeds_beating_published_model_both_ways=sum(beats(v, pg) for v in zs[0][3]), seeds=len(zs[0][3]),
                                           per_seed=[dict(v, seed=s, beats_published=beats(v, pg)) for s, v in zip(zseed[0], zs[0][3])], published_greedy=pg)
pr("=" * 120); pr("PREDICTIONS (design8A.md, section 6)"); pr("=" * 120)
for p in PRED: pr(p)

# ====================================================================================== JSON summary
if A.json or A.out:
    doc = dict(note="Regenerated from the result files with tables/summarise/summarise08.py after the runs (the run itself stored only "
                    "the text summary). The numbers are those of round08_summary8.txt, unrounded, per seed where the text gives seed counts.",
               units="sup, uns: recall of supported / unsupported Pareto values (fraction); hv: hypervolume ratio; r1, r2: anchored worst "
                     "regret in % of the front's range, mean over the instances; beats: below the exact (generous) sweep in both directions",
               instances=A.inst)
    doc.update({k: v for k, v in OUT.items() if k != "predictions"}); doc["predictions"] = OUT.get("predictions", [])
    for f in [A.json] + ([os.path.join(A.out, "summary8_all.json")] if A.out else []):
        if not f: continue
        os.makedirs(os.path.dirname(os.path.abspath(f)), exist_ok=True)
        with open(f, "w") as fh: json.dump(doc, fh, indent=1, default=float)
