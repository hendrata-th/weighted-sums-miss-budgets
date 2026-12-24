"""Round-9 summary: the fine-tunes of PMOCO's published KP100 / KP200 models under three sets of evaluation conditions,
the 30k-step fine-tunes with their learning curves, and the capacity test, followed by the predictions stated before
the run (HELD / NOT HELD).

Every 'worst' is the anchored worst per-budget regret in % of the front's range, averaged over the 40 instances and
then over seeds; 'beats' = lower than the exact (generous) weighted-sum sweep in BOTH directions, per seed. Columns
computed here from the stored answers:
  in95  = the same worst regret over budgets in the first 95% of the range only (r1: z2-budgets below 95% of the z2
          range; r2: likewise for z1), i.e. without the tight end of the front
  short = how far the answers stop short of each end of the front, % of range (z1 end / z2 end; 0 = reaches it)
  ends  = distinct answers within 5% of the z1 end / z2 end (the exact front's count in the sweep line)
Condition sets: u101 = 101 uniform conditions, a101 = 101 conditions packed near the ends (arcsine spacing),
u201 = 201 uniform conditions.

Reads (each block is skipped when its files are missing):
    results/knapsack_100_200/round09/ev9_r8_{100,200}_{u101,a101,u201}.json    round 8's models re-scored (item 1)
    results/knapsack_100_200/round09/ev9_p9_{100,200}_t*_{u101,a101}.json      30k-step fine-tunes, four checkpoints
    results/knapsack_100_200/round09/ev9_cap100_12.5.json, ev9_cap200_50.json  capacity test (item 4)
    data/kp/kp{100,200}_fronts.json, kp100c12.5_fronts.json, kp200c50_fronts.json   the exact fronts

Prints the summary text (stored as results/summaries/round09_summary9.txt). The run wrote no JSON summary; --json
(or --out) writes the same numbers as JSON, per seed (stored as results/summaries/round09_summary9_all.json,
regenerated after the run).

    python tables/summarise/summarise09.py [--results DIR] [--out DIR] [--json FILE] > summary9.txt

--results DIR   the results folder (default: results/ of this repository)
--out DIR       write summary9_all.json into DIR
--json FILE     write the JSON summary to FILE
Needs numpy, scipy (Spearman correlation) and torch (src/kp/kp_learn.py, whose envelope_max is used, imports torch).
The table scripts of the 100- and 200-item experiments import the functions below (nothing runs on import); one of
them calls main() for the verdicts on the predictions."""
import argparse, glob, json, os, re, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src", "kp"))
from kp_learn import envelope_max

ROUND = "round09"
RES = os.path.join(ROOT, "results"); INST = 40; CUT = 0.95          # set from the command line in main()
J = lambda f: json.load(open(f)) if os.path.exists(f) else None
PRED = []; PREDJ = []; VO = {"greedy": 0, "sel": 1, "arch": 2}
# round 8 (round08_summary8.txt, snapped, same 40 instances, uniform 101 conditions): reference lines, not re-run here
REF = {"200": {"NHDE-P sel": (3.7, 4.3), "EMNH sel": (9.2, 9.2), "EMNH arch": (4.3, 4.2)},
       "100": {"NHDE-P sel": (8.1, 7.6), "EMNH sel": (11.5, 11.9), "EMNH arch": (4.9, 5.7)}}
REF_ZS = {"100": "greedy HV 0.982 (tchI-sc) / 0.978 (budR-sc) at capacity 25", "200": "greedy HV 0.749 (tchI-sc) / 0.793 (budR-sc) at capacity 25"}


def pr(*x): print(*x, flush=True)


def find(pattern, rnd=ROUND):
    """Result files of this round matching pattern, from every experiment folder, in file-name order."""
    return sorted(glob.glob(os.path.join(RES, "*", rnd, pattern)), key=os.path.basename)


def one(name, rnd=ROUND):
    """Path of one result file of this round (a path that does not exist if no experiment folder has it)."""
    f = find(name, rnd)
    return f[0] if f else os.path.join(RES, rnd, name)


FR = {}
def fronts(tag):
    """tag '100', '200', '100c12.5', '200c50' -> (Pareto arrays, supported masks)."""
    if tag not in FR:
        D = json.load(open(os.path.join(ROOT, "data", "kp", f"kp{tag}_fronts.json")))[:INST]
        FR[tag] = ([np.array(h["pareto"], float) for h in D], [np.array(h["supported"], bool) for h in D])
    return FR[tag]


def best_given(E, P, a, b):
    """For each Pareto value, max E[:, a] over answers with E[:, b] >= P[:, b] (budget on objective b)."""
    o = np.argsort(-E[:, b], kind="stable"); eb = E[o, b]; ea = np.maximum.accumulate(E[o, a])
    k = np.searchsorted(-eb, -(P[:, b] - 1e-9), side="right")
    return np.where(k > 0, ea[np.maximum(k - 1, 0)], -np.inf)


def diag(P, F):
    """Anchored per-budget regrets (as kp_learn.metrics) + first-95% worst + end shortfall + end counts, one instance."""
    lo, hi = P.min(0), P.max(0); rg = np.maximum(hi - lo, 1e-9)
    F = np.array(F, float).reshape(-1, 2)
    E = np.vstack([F, P[P[:, 0].argmax()][None], P[P[:, 1].argmax()][None]])
    r1 = np.minimum(1, (P[:, 0] - best_given(E, P, 0, 1)) / rg[0]); p1 = (P[:, 1] - lo[1]) / rg[1]   # budget on z2
    r2 = np.minimum(1, (P[:, 1] - best_given(E, P, 1, 0)) / rg[1]); p2 = (P[:, 0] - lo[0]) / rg[0]   # budget on z1
    Fd = np.unique(F, axis=0) if len(F) else F
    sh = (hi - Fd.max(0)) / rg if len(Fd) else np.ones(2)
    pos = (Fd - lo) / rg if len(Fd) else np.zeros((0, 2))
    return np.array([r1.max(), r2.max(), r1[p1 <= CUT].max(), r2[p2 <= CUT].max(), sh[0], sh[1],
                     (pos[:, 0] >= CUT).sum(), (pos[:, 1] >= CUT).sum()])


def view_answers(ans, view):
    return [envelope_max([tuple(x) for x in a]) if view == "arch" else [tuple(x) for x in a] for a in ans]


def stats(tag, F_list, summ=None):
    """Per-seed numbers for one (net, view): dict(sup, uns, hv, r1, r2, i1, i2, s1, s2, e1, e2)."""
    P, S = fronts(tag); D = np.array([diag(p, f) for p, f in zip(P, F_list)]).mean(0)
    v = dict(r1=100 * D[0], r2=100 * D[1], i1=100 * D[2], i2=100 * D[3], s1=100 * D[4], s2=100 * D[5], e1=D[6], e2=D[7])
    if summ is not None: v.update(sup=summ["sup_recall"], uns=summ["uns_recall"], hv=summ["hv_ratio"])
    return v


SW = {}
def sweep(tag):
    if tag not in SW:
        P, S = fronts(tag); v = stats(tag, [p[s] for p, s in zip(P, S)]); v.update(sup=1.0, uns=0.0, hv=float("nan"))
        ends = np.mean([[((p[:, k] - p[:, k].min()) / max(np.ptp(p[:, k]), 1e-9) >= CUT).sum() for k in (0, 1)] for p in P], 0)
        v["e1"], v["e2"] = ends; v["npar"] = float(np.mean([len(p) for p in P])); v["uns_share"] = 1 - float(np.mean(np.concatenate(S)))
        SW[tag] = v
    return SW[tag]


def beats(v, sw): return v["r1"] < sw["r1"] and v["r2"] < sw["r2"]


HDR = f"  {'':34s} {'sup':>5s} {'uns':>5s} {'HV':>5s} | {'worst r1/r2':>11s} | {'in95 r1/r2':>11s} | {'short z1/z2':>11s} | {'ends z1/z2':>10s} | beats"
def line(name, v, sw=None, extra=""):
    b = "" if sw is None else (f"{v['nb']}/{v['ns']}" if "nb" in v else ("yes" if beats(v, sw) else "-"))
    hv = f"{v['hv']:.3f}" if v.get("hv", float("nan")) == v.get("hv", float("nan")) else "  -  "
    pr(f"  {name[:34]:34s} {100*v['sup']:5.1f} {100*v['uns']:5.1f} {hv:>5s} | {v['r1']:5.1f}/{v['r2']:5.1f} | {v['i1']:5.1f}/{v['i2']:5.1f} | "
       f"{v['s1']:5.1f}/{v['s2']:5.1f} | {v['e1']:4.1f}/{v['e2']:4.1f} | {b} {extra}")


def load_eval(fname, tag, views=("greedy", "sel", "arch"), rnd=ROUND):
    """ev9 file -> {(group, step, view): [per-seed stats]}; group = 'tchI-ft', 'tchIe-ftL', 'orig', ...
    (the table scripts also pass round 8's files, which have the same layout, and the views they need)"""
    d = J(one(fname, rnd))
    if d is None: return None
    G = {}
    for name, A_ in d["answers"].items():
        m = re.match(r"(.+)-t(\d+)_s(\d+)$", name); grp, st = (m.group(1), int(m.group(2))) if m else (name, 0)
        for view in views:
            v = stats(tag, view_answers(A_[view], view), d["summary"][f"{name}_{view}"]); v["seed"] = int(m.group(3)) if m else 0
            G.setdefault((grp, st, view), []).append(v)
    return G


def agg(vs, sw):
    out = {k: float(np.mean([v[k] for v in vs])) for k in vs[0] if k != "seed"}
    out["nb"] = sum(beats(v, sw) for v in vs); out["ns"] = len(vs); out["hvs"] = [v["hv"] for v in vs]; out["per"] = vs
    return out


def check(tag, text, ok):
    PRED.append(f"{tag:4s} {'NO DATA ' if ok is None else ('HELD    ' if ok else 'NOT HELD')}  {text}")
    PREDJ.append(dict(tag=tag, status="NO DATA" if ok is None else ("HELD" if ok else "NOT HELD"), text=text))


def section(t): pr("=" * 132); pr(t); pr("=" * 132)


def sweep_lines(tag, n):
    S = sweep(tag); pr(f"KP{n}{'' if tag == n else ' at capacity ' + tag.split('c')[1]}: {S['npar']:.0f} Pareto values per instance, "
                        f"{100*S['uns_share']:.1f}% unsupported"); pr(HDR)
    line("exact sweep (generous)", S, extra="(ends = the exact front's own counts)")
    for k, (a, b) in REF.get(tag, {}).items(): pr(f"  {k + ' (round 8, reference)':34s} {'':17s} | {a:5.1f}/{b:5.1f} |")


def main(argv=None):
    """Print the summary; returns the tables (I1: item 1, I3: items 2-3, I4: item 4) and the verdicts on the predictions."""
    global RES, INST, CUT
    del PRED[:], PREDJ[:]
    ap = argparse.ArgumentParser(); ap.add_argument("--results", default=RES); ap.add_argument("--inst", type=int, default=INST)
    ap.add_argument("--cut", type=float, default=CUT); ap.add_argument("--out", default=None); ap.add_argument("--json", default=None)
    A = ap.parse_args(argv); RES = os.path.abspath(A.results); INST = A.inst; CUT = A.cut

    # ================================================================================== item 1
    section("ITEM 1. Round 8's fine-tunes (and PMOCO's published model) under three condition sets: uniform 101 (round 8), "
            "arcsine 101 (end-packed), uniform 201")
    I1 = {}
    for n, st in (("200", 5000), ("100", 10000)):
        sweep_lines(n, n); sw = sweep(n)
        for lab in ("u101", "a101", "u201"):
            G = load_eval(f"ev9_r8_{n}_{lab}.json", n)
            if G is None: pr(f"  [{lab}] no results (results/ev9_r8_{n}_{lab}.json)"); continue
            pr(f"  [{lab}]")
            for key in sorted(G, key=lambda k: (k[0] != "orig", k[0], VO[k[2]])):
                v = agg(G[key], sw); I1[(n, lab, key[0], key[2])] = v; v["step"] = key[1]
                line(f"{'PMOCO published' if key[0] == 'orig' else key[0] + ' t' + str(key[1])} {key[2]}", v, sw)

    # ================================================================================== items 2-3
    section("ITEMS 2-3. 30k-step fine-tunes (ftL): learning curves (sel view, worst r1/r2 [in95 r1/r2]) and all views at 30k")
    I3 = {}
    for n in ("200", "100"):
        sw = sweep(n); steps = []
        for lab in ("u101", "a101"):
            for f in find(f"ev9_p9_{n}_t*_{lab}.json"):
                t = int(re.findall(r"_t(\d+)_", os.path.basename(f))[-1]); G = load_eval(os.path.basename(f), n)
                for key, vs in G.items(): I3[(n, lab, key[0], t, key[2])] = agg(vs, sw)
                steps.append(t)
        steps = sorted(set(steps))
        if not steps: pr(f"KP{n}: no round-9 checkpoints evaluated (results/ev9_p9_{n}_t*_*.json)"); continue
        sweep_lines(n, n)
        groups = sorted({k[2] for k in I3 if k[0] == n})
        pr(f"  learning curve, sel view (steps {', '.join(map(str, steps))}); beats = seeds that beat the sweep both ways")
        for lab in ("u101", "a101"):
            for g in groups:
                cells = []
                for t in steps:
                    v = I3.get((n, lab, g, t, "sel"))
                    cells.append("        -           " if v is None else f"{v['r1']:4.1f}/{v['r2']:4.1f} [{v['i1']:4.1f}/{v['i2']:4.1f}] {v['nb']}/{v['ns']}")
                pr(f"  [{lab}] {g:12s} " + " | ".join(cells))
        last = steps[-1]
        for lab in ("u101", "a101"):
            pr(f"  [{lab}] at {last} steps"); pr(HDR)
            for g in groups:
                for view in ("greedy", "sel", "arch"):
                    v = I3.get((n, lab, g, last, view))
                    if v: line(f"{g} t{last} {view}", v, sw)

    # ================================================================================== item 4
    section("ITEM 4. Capacity test: KP50-trained models (from scratch, rounds 4-6) zero-shot on the same instances at another capacity")
    I4 = {}
    for n, cap in (("100", "12.5"), ("200", "50")):
        tag = f"{n}c{cap}"
        if not os.path.exists(os.path.join(ROOT, "data", "kp", f"kp{tag}_fronts.json")): pr(f"KP{n} capacity {cap}: no fronts"); continue
        sweep_lines(tag, n); sw = sweep(tag)
        pr(f"  round 8 at capacity 25 (reference): {REF_ZS[n]}")
        G = load_eval(f"ev9_cap{n}_{cap}.json", tag)
        if G is None: pr(f"  no results (results/ev9_cap{n}_{cap}.json)"); continue
        for key in sorted(G, key=lambda k: (k[0] != "orig", k[0], VO[k[2]])):
            v = agg(G[key], sw); I4[(n, key[0], key[2])] = v; v["step"] = key[1]
            line(f"{'PMOCO published KP' + n if key[0] == 'orig' else key[0] + ' t' + str(key[1])} {key[2]}", v, sw,
                 "" if key[0] == "orig" else "HV per seed " + " ".join(f"{h:.3f}" for h in v["hvs"]))

    # ================================================================================== predictions
    g1 = lambda n, lab, grp, view: I1.get((n, lab, grp, view))
    pairs = [(g1("200", "u101", m, "sel"), g1("200", "a101", m, "sel"), g1("200", "u201", m, "sel")) for m in ("tchI-ft", "budR-ft")]
    ok = all(None not in p for p in pairs)
    check("A1", "spacing alone does not fix the end: arcsine 101 changes round 8's tchI and budR fine-tunes (sel, n = 200, 5k) by < 2 points, both directions",
          None if not ok else all(abs(u["r1"] - a["r1"]) < 2 and abs(u["r2"] - a["r2"]) < 2 for u, a, _ in pairs))
    check("A2", "nor do more conditions: uniform 201 changes them by < 2 points, both directions",
          None if not ok else all(abs(u["r1"] - w["r1"]) < 2 and abs(u["r2"] - w["r2"]) < 2 for u, _, w in pairs))
    check("A3", "arcsine spacing raises in95 regret (first 95% of the range) by <= 1 point, tchI and budR sel at n = 200, both directions",
          None if not ok else all(a["i1"] <= u["i1"] + 1 and a["i2"] <= u["i2"] + 1 for u, a, _ in pairs))
    x = [(n, g1(n, "a101", "orig", v)) for n in ("100", "200") for v in ("greedy", "sel")]
    y = [(n, g1(n, "a101", "tch-ft", v)) for n in ("100", "200") for v in ("greedy", "sel")]
    check("A4", "with arcsine spacing, PMOCO's published model (greedy, sel) still loses to the sweep, and the control (tch) beats it on <= 1 seed, n = 100 and 200",
          None if any(v is None for _, v in x + y) else (all(not beats(v, sweep(n)) for n, v in x) and all(v["nb"] <= 1 for _, v in y)))
    T = lambda n, grp, view, lab="u101", t=None: I3.get((n, lab, grp, t or max([k[3] for k in I3 if k[0] == n] or [0]), view))
    v = T("200", "tchI-ftL", "sel"); check("L1", "tchI 30k (sel, uniform 101) beats the sweep both ways on >= 2 of 3 seeds at n = 200", None if v is None else v["nb"] >= 2)
    v = T("200", "budR-ftL", "sel"); check("L2", "budR 30k (sel, uniform 101) beats the sweep both ways on >= 2 of 3 seeds at n = 200", None if v is None else v["nb"] >= 2)
    c = [T(n, "tch-ftL", vw) for n in ("100", "200") for vw in ("greedy", "sel")]
    check("L3", "control tch 30k (greedy and sel, uniform 101) beats the sweep on <= 1 seed at n = 100 and 200", None if None in c else all(v["nb"] <= 1 for v in c))
    p, q = T("200", "tchI-ftL", "sel"), T("200", "tchIe-ftL", "sel")
    check("L4", "tchIe (arcsine training) beats tchI on worst regret both ways at n = 200 (30k, sel, uniform 101), with in95 within 1 point",
          None if not (p and q) else (q["r1"] < p["r1"] and q["r2"] < p["r2"] and q["i1"] <= p["i1"] + 1 and q["i2"] <= p["i2"] + 1))
    p, q = T("200", "budR-ftL", "sel"), T("200", "budRe-ftL", "sel")
    check("L4b", "budRe lowers budR's worst r1 by >= 2 points at n = 200 (30k, sel, uniform 101), r2 not worse by > 1",
          None if not (p and q) else (p["r1"] - q["r1"] >= 2 and q["r2"] <= p["r2"] + 1))
    v = T("100", "tchI-ftL", "sel"); check("L5", "tchI 30k (sel, uniform 101) beats the sweep both ways on >= 4 of 5 seeds at n = 100", None if v is None else v["nb"] >= 4)
    c = [T("200", m, "arch") for m in ("tchI-ftL", "tchIe-ftL")]; ref = REF["200"]["NHDE-P sel"]
    check("L6", f"best of tchI / tchIe archive (30k, uniform 101) is within 1 point of NHDE-P sel ({ref[0]}/{ref[1]}) or better, both ways, n = 200",
          None if all(v is None for v in c) else any(v is not None and v["r1"] <= ref[0] + 1 and v["r2"] <= ref[1] + 1 for v in c))
    p, q = T("200", "tchI-ftL", "sel", t=5000), T("200", "tchI-ftL", "sel")
    check("L7", "tchI sel worst r1 at n = 200 (uniform 101) falls by >= 3 points from 5k to 30k steps",
          None if not (p and q) or p is q else p["r1"] - q["r1"] >= 3)
    z = I4.get(("100", "tchI-sc", "greedy"))
    check("Z2a", "KP50-trained tchI (greedy) collapses on KP100 at capacity 12.5: HV < 0.9 on >= 3 of 5 seeds",
          None if z is None else sum(h < 0.9 for h in z["hvs"]) >= 3)
    z = I4.get(("200", "tchI-sc", "greedy"))
    check("Z2b", "KP50-trained tchI (greedy) does NOT collapse on KP200 at capacity 50: HV >= 0.97 on >= 3 of 5 seeds",
          None if z is None else sum(h >= 0.97 for h in z["hvs"]) >= 3)
    per = [v for k, a_ in I3.items() if k[0] == "200" and k[1] == "u101" and k[4] == "sel" and not k[2].startswith("tch-") for v in a_["per"]]
    per += [v for k, a_ in I1.items() if k[0] == "200" and k[1] == "u101" and k[3] == "sel" and k[2] in ("tchI-ft", "budR-ft") for v in a_["per"]]
    M1 = None
    if len(per) >= 8:
        from scipy.stats import spearmanr
        rho1 = spearmanr([v["r1"] for v in per], [v["s2"] for v in per])[0]; rho2 = spearmanr([v["r2"] for v in per], [v["s1"] for v in per])[0]
        pr(f"M1 data: {len(per)} seed-checkpoints; Spearman(worst r1, z2-end shortfall) = {rho1:.2f}, Spearman(worst r2, z1-end shortfall) = {rho2:.2f}")
        M1 = dict(seed_checkpoints=len(per), spearman_worst_r1_vs_z2_end_shortfall=float(rho1), spearman_worst_r2_vs_z1_end_shortfall=float(rho2))
    check("M1", "end coverage drives the worst regret at n = 200: over every tchI/tchIe/budR/budRe seed and checkpoint (sel, uniform 101), Spearman(worst r1, z2-end shortfall) >= 0.6 and Spearman(worst r2, z1-end shortfall) >= 0.6",
          None if len(per) < 8 else (rho1 >= 0.6 and rho2 >= 0.6))
    section("PREDICTIONS (design9A.md, section 6)")
    for p_ in PRED: pr(p_)

    # ================================================================================== JSON summary
    if A.json or A.out:
        def cell(v, sw):
            out = {k: x for k, x in v.items() if k not in ("nb", "ns", "hvs", "per")}
            out.update(beats=int(v["nb"]), seeds=v["ns"], per_seed=[dict(p_, beats=bool(beats(p_, sw))) for p_ in v["per"]])
            return out
        doc = dict(note="Regenerated from the result files with tables/summarise/summarise09.py after the runs (the run itself stored only "
                        "the text summary). The numbers are those of round09_summary9.txt, unrounded, means over seeds and per seed.",
                   units="sup, uns: recall of supported / unsupported Pareto values (fraction); hv: hypervolume ratio; r1, r2: anchored worst "
                         "regret in % of the front's range, mean over the instances; i1, i2: the same over budgets in the first 95% of the "
                         "range; s1, s2: shortfall of the answers at the z1 / z2 end in % of the range; e1, e2: distinct answers within 5% "
                         "of the z1 / z2 end; beats: seeds below the exact (generous) sweep in both directions; conditions: u101 = 101 "
                         "uniform, a101 = 101 end-packed (arcsine), u201 = 201 uniform",
                   instances=INST, cut=CUT, sweep={tag: {k: (None if x != x else x) for k, x in v.items()} for tag, v in SW.items()},
                   item1_round8_models_rescored={}, items2_3_30k_fine_tunes={}, item4_capacity_test={}, M1=M1, predictions=PREDJ)
        for (n, lab, grp, view), v in I1.items():
            doc["item1_round8_models_rescored"].setdefault(n, {}).setdefault(lab, {}).setdefault(grp, {})[view] = cell(v, sweep(n))
        for (n, lab, grp, t, view), v in I3.items():
            doc["items2_3_30k_fine_tunes"].setdefault(n, {}).setdefault(lab, {}).setdefault(grp, {}).setdefault(f"t{t}", {})[view] = cell(v, sweep(n))
        for (n, grp, view), v in I4.items():
            tag = {"100": "100c12.5", "200": "200c50"}[n]
            doc["item4_capacity_test"].setdefault(tag, {}).setdefault(grp, {})[view] = cell(v, sweep(tag))
        for f in [A.json] + ([os.path.join(A.out, "summary9_all.json")] if A.out else []):
            if not f: continue
            os.makedirs(os.path.dirname(os.path.abspath(f)), exist_ok=True)
            with open(f, "w") as fh: json.dump(doc, fh, indent=1, default=float)
    return dict(I1=I1, I3=I3, I4=I4, M1=M1, predictions=list(PREDJ))


if __name__ == "__main__":
    main()
