"""Round 11 summary: is it the reference point? A 2 x 2 design, reference point x treatment (Section 7.4, Appendix F.5).

  loss  reference  values      augmentation  exact scalarisation (data/kp3/)
  tch   0 (far)    raw         none          far     (kp3_exact.json)
  tchU  U (ideal)  raw         none          idealR  (kp3_exact11.json)
  tchS  0 (far)    divided by U  1e-3 sum    farS    (kp3_exact11.json)
  tchI  U (ideal)  divided by U  1e-3 sum    ideal   (kp3_exact.json)
tch/tchU and tchS/tchI differ in the reference point ONLY. The exact scalarisations leave the augmentation term out
(lexicographic tie-break instead).

Part 1, three objectives (the benchmark of round 10, results/matched_controls/round11/ev11m3_*.json). Definitions as in
summarise10.py, for each of the four scalarisations with its own effective weights w (tch, tchU: w = pref; tchS, tchI:
w = pref / U):
  window, far side  : w_j a_j <= min_{i != j} w_i b_i for every j                (reference 0)
  window, ideal side: w_j (U_j - a_j) >= max_{i != j} w_i (U_i - b_i) for every j  (reference U)
  a = estimated nadir (min over the Pareto points found; can only overestimate the true nadir, so the estimated window
  lies inside the true one), b = exact single-objective optima. Outside its window every exact maximiser is on the
  boundary (Proposition 21; weights in the open simplex). Interior-answer share = share of the 1,000 random
  preferences answered by a Pareto-optimal point off the boundary (exact MIP check).
Part 2, two objectives (PMOCO's KP50, results/matched_controls/round11/ev11m2_t*.json, written by
src/pmoco/pmoco_budget.py eval): unsupported recall, HV ratio and the anchored worst per-budget regrets r1/r2 (% of the
front's range, means over the 40 instances), and 'beats' = seeds whose r1 AND r2 are below the exact weighted-sum
sweep's. The exact Tchebycheff answers of the four scalarisations at PMOCO's 101 conditions are computed here from the
exact fronts data/kp/kp50_fronts.json (cheap).

  python tables/summarise/summarise11.py --workers 4 --out OUTDIR      # writes OUTDIR/summary11.json and summary11.txt

The text it prints is the stored results/summaries/round11_summary11.txt.

  python tables/summarise/summarise11.py --with-round10 --parts 3 --workers 4 --out OUTDIR   # OUTDIR/summary10_11.*

--with-round10 also reads the three-objective checkpoints of round 10 (results/knapsack_three_objectives/round10/
ev10_*.json: the control with PMOCO's sampler, tchP, and the first runs of tch and tchI, which round 11's reruns
reproduce), so that every loss of both rounds is scored against ONE best front: the Pareto envelope of the four exact
solvers' answers and of every learned archive of rounds 10 and 11. Recall and hypervolume depend on that front; the
all-views table of Appendix F.4 and the hypervolume column of Table 10 use this pooled scoring. Nothing else changes in
the computation; the output gains the exact solvers' recall, the rows of round 10's tchP, and, per instance, the list
'interior_points' of the Pareto-optimal interior points found by anything (so that an answer can be classified as
interior without solving a MIP again). The stored copy is results/summaries/rounds10_11_pooled_summary.json.

--results DIR names another results folder (laid out like results/, or a flat folder with the ev11m3_*.json /
ev11m2_t*.json files of a fresh run); a part whose files are missing is skipped. Needs numpy, scipy (HiGHS) and numba;
about 25 CPU-minutes (13,000 small MIPs).
"""
import argparse, glob, json, os, re, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "exact"))
from kp3_exact import on_boundary, dominated, M
from kp_exact import _prune

EXPERIMENT = ("matched_controls", "round11"); EXPERIMENT10 = ("knapsack_three_objectives", "round10")
KINDS = dict(far=("far", False, "tch"), idealR=("ideal", False, "tchU"), farS=("far", True, "tchS"), ideal=("ideal", True, "tchI"))
MODES = ("tch", "tchU", "tchS", "tchI")
R10 = dict(tch=0.036, tchI=0.278)          # round 10 (greedy interior-answer share at 30k, mean of 3 seeds)

# ---- pre-stated predictions (written before the run) ----
PRED = dict(
    T0_hv_min=0.97,      # m = 3 sanity: every arm's greedy HV0 >= 0.97
    T1_ratio_min=5.0,    # m = 3, pair B: tchI greedy interior-answer share >= 5 x tchS's   (reference point alone)
    T2_ratio_min=5.0,    # m = 3, pair A: tchU >= 5 x tch                                   (reference point alone)
    T3_ratio_max=2.0,    # m = 3: tchS within 2x of tch, and tchU within 2x of tchI       (scaling + augmentation)
    T4_rel=0.25,         # m = 3 replication: tch and tchI within 25% (relative) of round 10's shares
    M0_hv_min=0.94,      # m = 2 sanity: every arm's greedy HV ratio >= 0.94
    M1_ratio_min=1.5,    # m = 2, pair B: tchI greedy unsupported recall >= 1.5 x tchS's
    M2_ratio_min=1.5,    # m = 2, pair A: tchU >= 1.5 x tch
    M3_ratio_max=1.5,    # m = 2: tchS within 1.5x of tch, and tchU within 1.5x of tchI
    M4_wins=(4, 1),      # m = 2, greedy: tchI and tchU beat the sweep both ways on >= 4 of 5 seeds; tch and tchS on <= 1
)


def eff(P, U, scaled): return np.asarray(P, float) / U if scaled else np.asarray(P, float)


def win_far(W, a, b):
    W = np.atleast_2d(W); ok = np.ones(len(W), bool)
    for j in range(M):
        rhs = np.min(np.stack([W[:, i] * b[i] for i in range(M) if i != j], 1), 1); ok &= W[:, j] * a[j] <= rhs + 1e-12
    return ok & (W > 0).all(1)


def win_ideal(W, a, b, U):
    W = np.atleast_2d(W); ok = np.ones(len(W), bool)
    for j in range(M):
        rhs = np.max(np.stack([W[:, i] * (U[i] - b[i]) for i in range(M) if i != j], 1), 1); ok &= W[:, j] * (U[j] - a[j]) >= rhs - 1e-12
    return ok & (W > 0).all(1)


def distinct(Z):
    return np.unique(np.round(np.asarray(Z, np.float64), 9), axis=0) if len(Z) else np.zeros((0, M))


def envelope(Z):
    Z = distinct(Z)
    if len(Z) == 0: return Z
    return Z[_prune(np.lexsort((-Z[:, 2], -Z[:, 1], -Z[:, 0])), Z[:, 1].copy(), Z[:, 2].copy())]


def hv(P, ref):
    P = np.asarray(P, float); P = P[(P > ref).all(1)] - ref
    if len(P) == 0: return 0.0
    P = P[np.argsort(-P[:, 2], kind="stable")]; xs = np.empty(0); ys = np.empty(0); area = 0.0; vol = 0.0
    for t in range(len(P)):
        x, y = P[t, 0], P[t, 1]
        if not np.any((xs >= x) & (ys >= y)):
            k = ~((xs <= x) & (ys <= y)); xs = np.append(xs[k], x); ys = np.append(ys[k], y)
            o = np.argsort(-xs); xs, ys = xs[o], ys[o]; area = float(np.sum(xs * np.diff(np.r_[0.0, ys])))
        vol += area * (P[t, 2] - (P[t + 1, 2] if t + 1 < len(P) else 0.0))
    return vol


def values(masks, X):
    mk = np.asarray(masks, np.int64).reshape(-1)
    if len(mk) == 0: return np.zeros((0, M))
    bits = (mk[:, None] >> np.arange(X.shape[0], dtype=np.int64)) & 1
    return bits.astype(np.float64) @ X[:, 1:1 + M]


def per_instance(args):
    r, r11, nets, G, mc, keep_points = args; t0 = time.time()
    X = np.array(r["X"]); U = np.array(r["U"]); b = np.array(r["ideal"]); a = np.array(r["nadir_est"]); fr = r["pair_fronts"]
    prefs = np.array(PREFS); rnd = slice(G, None)
    src = dict(far=r, ideal=r, farS=r11, idealR=r11)
    out = dict(i=r["i"])
    Dir = np.random.default_rng(1000 + r["i"]).dirichlet(np.ones(M), size=mc)
    known = {}
    for kind, (side, scaled, _) in KINDS.items():
        win = (lambda W: win_far(W, a, b)) if side == "far" else (lambda W: win_ideal(W, a, b, U))
        inw = win(eff(prefs, U, scaled))
        B = src[kind]["boundary"][kind]; A_ = src[kind]["answers"][kind]
        ok = np.array([x is not None for x in B]); off = np.array([x is False for x in B])
        Z = np.array([z if z is not None else [np.nan] * M for z in A_]); known[kind] = (Z, ok)
        sh = lambda sl: float(off[sl][ok[sl]].mean())
        out[f"ex_{kind}"] = dict(pw=float(win(eff(Dir, U, scaled)).mean()), share_rand=sh(rnd), share_grid=sh(slice(0, G)),
                                 in_window_rand=float(inw[rnd].mean()), grid_in_window=int(inw[:G].sum()),
                                 violations=int((off & ~inw & (prefs > 0).all(1)).sum()), zero_weight_off=int((off & ~(prefs > 0).all(1)).sum()),
                                 inside_rand=int(inw[rnd].sum()), inside_off_rand=int((inw & off)[rnd].sum()),
                                 hits_grid=len(distinct(Z[:G][off[:G]])), hits_all=len(distinct(Z[off])), unsolved=int((~ok).sum()))
    cache = {}
    def pareto(z):
        k = tuple(np.round(z, 9))
        if k not in cache: cache[k] = not dominated(X, np.asarray(z), U)
        return cache[k]
    nets = {nm: {v: values(d[v], X) for v in ("greedy", "sel", "arch")} for nm, d in nets.items()}
    pool = [z for Z, ok in known.values() for z in Z[ok]] + [z for nm in nets for z in nets[nm]["arch"]]
    ref = envelope(pool); refset = set(map(tuple, np.round(ref, 9))); PA = np.asarray(pool, np.float64)
    for kind, (side, scaled, _) in KINDS.items():        # F3: no point found by anything beats an exact answer
        Z, ok = known[kind]; beaten = 0
        for p, z in zip(prefs[ok], Z[ok]):
            w = eff(p, U, scaled); m = w > 0
            if side == "far":
                v = np.min(w[m] * z[m]); best = np.max(np.min(PA[:, m] * w[m], 1)); beaten += bool(best > v + 1e-8 * abs(v) + 1e-12)
            else:
                v = np.max(w[m] * (U[m] - z[m])); best = np.min(np.max(w[m] * (U[m] - PA[:, m]), 1)); beaten += bool(best < v - 1e-8 * abs(v) - 1e-12)
        out[f"ex_{kind}"]["beaten"] = int(beaten)
    def hits(Z):
        Z = distinct(Z); Z = Z[[not on_boundary(z, fr) for z in Z]]
        return [tuple(z) for z in Z if tuple(np.round(z, 9)) in refset and pareto(z)]
    union = set(); hv_ref = dict(origin=np.zeros(M), nadir=a - 1e-9); hv_all = {k: hv(ref, v) for k, v in hv_ref.items()}
    for kind in KINDS:
        Z, ok = known[kind]; h = hits(Z[ok]); out[f"ex_{kind}"]["pareto_hits"] = len(h); union |= set(h)
        out[f"ex_{kind}"]["hv"] = {k: hv(envelope(Z[ok]), v) / hv_all[k] for k, v in hv_ref.items()}
    out["learned"] = {}
    for nm, d in nets.items():
        e = {}
        for view in ("greedy", "sel", "arch"):
            Z = d[view]; v = dict(hits=None); rl = slice(G, max(len(Z), G + 1))
            if view != "arch":
                offl = np.array([not on_boundary(z, fr) for z in Z]); v.update(share_rand=float(offl[rl].mean()))
            h = hits(Z); v["hits"] = len(h); union |= set(h)
            if view != "arch":
                hs = set(h); fl = np.array([tuple(np.round(z, 9)) in hs for z in Z]); v.update(ihit_rand=float(fl[rl].mean()), ihit_grid=float(fl[:G].mean()))
            v["hv"] = {k: hv(envelope(Z), vv) / hv_all[k] for k, vv in hv_ref.items()}
            e[view] = v
        out["learned"][nm] = e
    out["union_hits"] = len(union); out["mips"] = len(cache); out["secs"] = time.time() - t0
    if keep_points: out["interior_points"] = [[float(c) for c in z] for z in sorted(union)]   # values rounded to 9 decimals
    return out


def _init(prefs):
    global PREFS
    PREFS = prefs


def say(tag, ok, txt):
    print(f"{tag}: {'NO DATA ' if ok is None else ('HELD    ' if ok else 'NOT HELD')}  {txt}")


def find(results, experiment, pattern):
    """A round's files: <results>/<experiment>/<round>/<pattern>, or <results>/<pattern> (flat folder of a fresh run)."""
    for d in (os.path.join(results, *experiment), results):
        fs = sorted(glob.glob(os.path.join(d, pattern)))
        if fs: return fs
    return []


def part3(a):
    global PREFS
    ex = json.load(open(a.exact)); ex11 = json.load(open(a.exact11)); PREFS = ex["prefs"]; G = ex["n_grid"]
    rows = ex["rows"][:a.inst]; r11 = {r["i"]: r for r in ex11["rows"]}
    assert ex11["n_pref"] == len(PREFS), "kp3_exact11.json was made for another preference set"
    nets = {}; modes = MODES
    if a.with_round10:                                   # one pool for both rounds; round 11's reruns of tch and tchI
        for f in find(a.results, EXPERIMENT10, "ev10_*.json"):     # carry the same names and replace round 10's below
            for nm, v in json.load(open(f))["nets"].items(): nets[nm] = v
        modes = MODES + tuple(sorted({v["mode"] for v in nets.values()} - set(MODES)))
    for f in find(a.results, EXPERIMENT, "ev11m3_*.json"):
        for nm, v in json.load(open(f))["nets"].items(): nets[nm] = v
    print(f"== Part 1: three objectives. {len(rows)} instances, {len(PREFS)} preferences ({G} grid + {len(PREFS) - G} random), {len(nets)} learned checkpoints ==")
    jobs = [(r, r11[r["i"]], {nm: {v: d[v][k] for v in ("greedy", "sel", "arch")} for nm, d in nets.items()}, G, a.mc, a.with_round10) for k, r in enumerate(rows)]
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers, initializer=_init, initargs=(PREFS,)) as p: res = list(p.imap(per_instance, jobs))
    else:
        res = [per_instance(j) for j in jobs]
    mean = lambda f: float(np.mean([f(x) for x in res])); S = {}
    print(f"\nExact solvers (random preferences unless 'grid'); 'window' = estimated window share (Monte Carlo), 'in window' = random preferences inside it")
    print(f"{'scalarisation':28s} {'window':>7s} {'in window':>9s} {'interior':>8s} {'int|in':>7s} {'grid hits':>9s} {'all hits':>8s} {'HV0':>7s} {'HVnad':>7s} viol beaten")
    for kind, (side, scaled, mode) in KINDS.items():
        k = f"ex_{kind}"; S[k] = {m: mean(lambda x: x[k][m]) for m in ("pw", "share_rand", "share_grid", "in_window_rand", "inside_rand", "inside_off_rand", "hits_grid", "hits_all", "pareto_hits")}
        for m in ("violations", "zero_weight_off", "beaten", "unsolved"): S[k][m] = int(sum(x[k][m] for x in res))
        S[k]["hv_origin"] = mean(lambda x: x[k]["hv"]["origin"]); S[k]["hv_nadir"] = mean(lambda x: x[k]["hv"]["nadir"])
        if a.with_round10: S[k]["recall"] = mean(lambda x: x[k]["pareto_hits"] / max(x["union_hits"], 1))
        lab = f"{kind} ({mode}: {'U' if side == 'ideal' else '0'}, {'scaled' if scaled else 'raw'})"
        print(f"{lab:28s} {S[k]['pw']:7.4f} {S[k]['inside_rand']:9.1f} {S[k]['share_rand']:8.4f} {S[k]['inside_off_rand'] / max(S[k]['inside_rand'], 1e-9):7.3f}"
              f" {S[k]['hits_grid']:9.1f} {S[k]['hits_all']:8.1f} {S[k]['hv_origin']:7.4f} {S[k]['hv_nadir']:7.4f} {S[k]['violations']:4d} {S[k]['beaten']:6d}")
    S["union_hits"] = mean(lambda x: x["union_hits"]); print(f"union of interior Pareto points found by anything: {S['union_hits']:.1f} per instance")
    if a.with_round10:
        print("exact solvers' recall of that union (Pareto-optimal interior answers, all preferences): "
              + ", ".join(f"{kind} {S[f'ex_{kind}']['recall']:.3f}" for kind in KINDS))
    agg = {}
    if nets:
        print(f"\nLearned, per checkpoint (mean over instances): interior answers (random prefs), grid, distinct interior hits, recall, HV0, HVnad")
        L = {}
        for nm in nets:
            L[nm] = {}
            for view in ("greedy", "sel", "arch"):
                g = lambda f: mean(lambda x: f(x["learned"][nm][view]))
                L[nm][view] = dict(ihit_rand=g(lambda v: v.get("ihit_rand", np.nan)), ihit_grid=g(lambda v: v.get("ihit_grid", np.nan)), share_rand=g(lambda v: v.get("share_rand", np.nan)),
                                   hits=g(lambda v: v["hits"]), recall=mean(lambda x: x["learned"][nm][view]["hits"] / max(x["union_hits"], 1)),
                                   hv_origin=g(lambda v: v["hv"]["origin"]), hv_nadir=g(lambda v: v["hv"]["nadir"]))
                v = L[nm][view]
                print(f"  {nm:22s} {view:6s} {v['ihit_rand']:8.4f} {v['ihit_grid']:6.3f} {v['hits']:6.1f} {v['recall']:6.3f} {v['hv_origin']:7.4f} {v['hv_nadir']:7.4f}")
        S["learned"] = L
        fin = {nm: L[nm] for nm in L if nets[nm]["tstep"] == a.final}
        for m in modes:
            names = [nm for nm in fin if nets[nm]["mode"] == m]
            if not names: continue
            agg[m] = {view: {k: float(np.mean([fin[nm][view][k] for nm in names])) for k in fin[names[0]][view]} for view in ("greedy", "sel", "arch")}
            agg[m]["seeds_greedy_ihit"] = [fin[nm]["greedy"]["ihit_rand"] for nm in sorted(names)]
        S["by_mode_final"] = agg
        print(f"\nLearned at {a.final} steps, mean over seeds")
        for m in agg:
            for view in ("greedy", "sel", "arch"):
                v = agg[m][view]; print(f"  {m:5s} {view:6s} interior answers {v['ihit_rand']:.4f}  hits {v['hits']:6.1f}  recall {v['recall']:.3f}  HV0 {v['hv_origin']:.4f}  HVnad {v['hv_nadir']:.4f}")
            print(f"  {m:5s} greedy interior answers per seed: " + ", ".join(f"{x:.4f}" for x in agg[m]["seeds_greedy_ihit"]))
    print("\nExact-part facts (re-checked)")
    viol = {k: S[f"ex_{k}"]["violations"] for k in KINDS}; zw = {k: S[f"ex_{k}"]["zero_weight_off"] for k in KINDS}
    say("F1", sum(viol.values()) + sum(zw.values()) == 0, f"exact interior answers outside the estimated window (open simplex): {viol}; at zero-component weights: {zw}")
    # kp3_exact.json holds two known stage-2 tie-break drifts, both for the ideal solver at instance 2 (preferences 151
    # and 572; Appendix F.4, Checks): both answers are on the boundary and in the window, so no share changes.
    # kp3_exact11.py solves with the guard added after round 10, so the new kinds have none.
    KNOWN_F3 = {("ideal", 2): 2}
    bt = {k: S[f"ex_{k}"]["beaten"] for k in KINDS}
    bt_new = {k: int(sum(max(0, x[f"ex_{k}"]["beaten"] - KNOWN_F3.get((k, x["i"]), 0)) for x in res)) for k in KINDS}
    say("F3", sum(bt_new.values()) == 0, f"exact answers beaten by a point found by anything (1e-8 relative): {bt}; beyond round 10's 2 known tie-break drifts: {bt_new}")
    sr = {k: S[f"ex_{k}"]["share_rand"] for k in KINDS}
    say("F4", max(sr["far"], sr["farS"]) <= 2 * min(sr["far"], sr["farS"]) + 1e-9 and max(sr["ideal"], sr["idealR"]) <= 1.25 * min(sr["ideal"], sr["idealR"]),
        f"exact interior share is set by the reference point: far {sr['far']:.4f}, farS {sr['farS']:.4f}; ideal {sr['ideal']:.4f}, idealR {sr['idealR']:.4f}")
    print("\nPre-stated predictions, three objectives (greedy view, final step, mean over seeds)")
    gi = lambda m, k: agg[m]["greedy"][k] if m in agg else None
    if all(m in agg for m in MODES):
        say("T0", all(gi(m, "hv_origin") >= PRED["T0_hv_min"] for m in MODES), "greedy HV0: " + ", ".join(f"{m} {gi(m, 'hv_origin'):.4f}" for m in MODES))
        s = {m: gi(m, "ihit_rand") for m in MODES}
        say("T1", s["tchI"] >= PRED["T1_ratio_min"] * s["tchS"], f"pair B (scaled, augmented): tchI {s['tchI']:.4f} vs tchS {s['tchS']:.4f} (ratio {s['tchI'] / max(s['tchS'], 1e-9):.1f})")
        say("T2", s["tchU"] >= PRED["T2_ratio_min"] * s["tch"], f"pair A (raw, no augmentation): tchU {s['tchU']:.4f} vs tch {s['tch']:.4f} (ratio {s['tchU'] / max(s['tch'], 1e-9):.1f})")
        r1 = max(s["tchS"], s["tch"]) / max(min(s["tchS"], s["tch"]), 1e-9); r2 = max(s["tchU"], s["tchI"]) / max(min(s["tchU"], s["tchI"]), 1e-9)
        say("T3", r1 <= PRED["T3_ratio_max"] and r2 <= PRED["T3_ratio_max"], f"same reference, other treatment: tchS/tch factor {r1:.2f}, tchU/tchI factor {r2:.2f}")
        say("T4", all(abs(s[m] - R10[m]) <= PRED["T4_rel"] * R10[m] for m in R10), "replication of round 10: " + ", ".join(f"{m} {s[m]:.4f} (round 10: {R10[m]:.3f})" for m in R10))
    else:
        print("T0-T4: no learned results for all four losses at the final step")
    return S, res


def metrics(par, sup, found):
    """par: exact front [(z1, z2)] (max); sup: bool mask; found: list of (z1, z2). Verbatim copy of
    src/kp/kp_learn.py: metrics (that module imports torch, which a summary does not need)."""
    P = np.array(par, float); F = np.array(found, float) if len(found) else np.zeros((0, 2)); sup = np.array(sup, bool)
    hit = np.array([bool(len(F)) and bool(np.any((F[:, 0] >= x - 1e-9) & (F[:, 1] >= y - 1e-9))) for x, y in P])
    lo = P.min(0); hi = P.max(0); rng_ = np.maximum(hi - lo, 1e-9)
    def hvol(Q):     # normalised to [0,1]^2 by ideal/nadir of the exact front, reference (-0.1, -0.1)
        Q = (np.array(Q, float) - lo) / rng_; Q = Q[(Q[:, 0] > -0.1) & (Q[:, 1] > -0.1)] if len(Q) else Q
        if not len(Q): return 0.0
        Q = sorted(map(tuple, Q), key=lambda t: -t[0]); v = 0.0; besty = -0.1
        for x, y in Q:
            if y > besty: v += (x + 0.1) * (y - besty); besty = y
        return v
    def regrets(F):
        st, dm, s_ok, d_ok = [], [], [], []
        for x, y in P:
            ok = F[:, 1] >= y - 1e-9 if len(F) else np.zeros(0, bool)          # budget: z2 >= y, maximise z1
            st.append(min(1.0, (x - F[ok, 0].max()) / rng_[0]) if ok.any() else 1.0); s_ok.append(bool(ok.any()))
            ok = F[:, 0] >= x - 1e-9 if len(F) else np.zeros(0, bool)          # budget: z1 >= x, maximise z2
            dm.append(min(1.0, (y - F[ok, 1].max()) / rng_[1]) if ok.any() else 1.0); d_ok.append(bool(ok.any()))
        return np.array(st), np.array(dm), np.array(s_ok), np.array(d_ok)
    st, dm, s_ok, d_ok = regrets(F)
    # anchored: add the front's two lexicographic endpoints (max z1, and max z2), i.e. two single-objective solves
    E = np.vstack([F.reshape(-1, 2), P[P[:, 0].argmax()][None], P[P[:, 1].argmax()][None]])
    sta, dma, _, _ = regrets(E)
    return dict(n=len(P), n_uns=int((~sup).sum()), hit_sup=int((hit & sup).sum()), hit_uns=int((hit & ~sup).sum()),
                hv_ratio=hvol(F) / hvol(P), r1_mean=float(st.mean()), r1_max=float(st.max()), r2_mean=float(dm.mean()), r2_max=float(dm.max()),
                r1_fail=int((~s_ok).sum()), r2_fail=int((~d_ok).sum()),
                r1_feas_max=float(st[s_ok].max()) if s_ok.any() else 1.0, r2_feas_max=float(dm[d_ok].max()) if d_ok.any() else 1.0,
                r1_anc_mean=float(sta.mean()), r1_anc_max=float(sta.max()), r2_anc_mean=float(dma.mean()), r2_anc_max=float(dma.max()))


def exact2(path):
    """Exact Tchebycheff answers of the four scalarisations on PMOCO's 40 KP50 fronts at the 101 evaluation conditions."""
    inst = json.load(open(path)); G = 101; ts = np.arange(G) / (G - 1); out = {m: dict(win=[], distinct=[], hu=0, r1=[], r2=[], viol=0) for m in MODES}; nu = 0
    def lp(v, w, cap=12.5):
        o = np.argsort(-v / w); W = 0.0; z = 0.0
        for j in o:
            if W + w[j] <= cap: W += w[j]; z += v[j]
            else: z += v[j] * (cap - W) / w[j]; break
        return z
    for h in inst:
        X = np.array(h["X"]); U = np.array([lp(X[:, 1], X[:, 0]), lp(X[:, 2], X[:, 0])]); Z = np.array(h["pareto"], float); sup = np.array(h["supported"], bool)
        nu += int((~sup).sum()); bb = Z.max(0); aa = Z.min(0); ends = {int(Z[:, 0].argmax()), int(Z[:, 1].argmax())}
        for m in MODES:
            side = "far" if m in ("tch", "tchS") else "ideal"; idx = []; inw = []
            for t in ts:
                p = np.array([1 - t, t]) if m in ("tch", "tchU") else np.array([t, 1 - t]); w = p / U if m in ("tchS", "tchI") else p; k = w > 0
                v = np.min(Z[:, k] * w[k], 1) if side == "far" else -np.max((U[k] - Z[:, k]) * w[k], 1)
                tie = np.where(v >= v.max() - 1e-12 * max(1.0, abs(v.max())))[0]; j = int(tie[np.argmax((Z[tie] / U).sum(1))]); idx.append(j)
                iw = bool((w > 0).all()) and (w[0] * aa[0] <= w[1] * bb[1] and w[1] * aa[1] <= w[0] * bb[0] if side == "far"
                                               else w[0] * (U[0] - aa[0]) >= w[1] * (U[1] - bb[1]) and w[1] * (U[1] - aa[1]) >= w[0] * (U[0] - bb[0]))
                inw.append(iw); out[m]["viol"] += int(j not in ends and not iw)
            mt = metrics([tuple(z) for z in Z], sup, [tuple(Z[j]) for j in idx])
            out[m]["win"].append(np.mean(inw)); out[m]["distinct"].append(len(set(idx))); out[m]["hu"] += mt["hit_uns"]
            out[m]["r1"].append(100 * mt["r1_anc_max"]); out[m]["r2"].append(100 * mt["r2_anc_max"])
    return {m: dict(window=float(np.mean(o["win"])), distinct=float(np.mean(o["distinct"])), uns_recall=o["hu"] / nu,
                    r1=float(np.mean(o["r1"])), r2=float(np.mean(o["r2"])), violations=o["viol"]) for m, o in out.items()}


def part2(a):
    print(f"\n== Part 2: two objectives (PMOCO's KP50, 40 exact fronts, 101 conditions) ==")
    E = exact2(a.fronts)
    print("Exact solvers of the four scalarisations: window share of the 101 conditions, distinct answers, unsupported recall, anchored worst r1/r2 (%)")
    for m, v in E.items():
        print(f"  exact {m:5s} window {v['window']:.3f}  distinct {v['distinct']:5.1f}  unsupported recall {v['uns_recall']:.3f}  worst {v['r1']:5.1f} / {v['r2']:5.1f}  window violations {v['violations']}")
    files = find(a.results, EXPERIMENT, "ev11m2_t*.json"); S = dict(exact=E, steps={})
    if not files:
        print("no two-objective results yet"); return S
    for f in files:
        d = json.load(open(f)); summ = d["summary"]; sw = summ["oracle_ws"]; step = int(re.search(r"_t(\d+)\.json$", f).group(1))
        print(f"\nstep {step}: exact weighted-sum sweep worst {100 * sw['r1_anc_max']:.1f} / {100 * sw['r2_anc_max']:.1f}")
        if "orig_greedy" in summ:
            for view in ("greedy", "sel"):
                v = summ[f"orig_{view}"]; print(f"  published model {view:6s} uns {v['uns_recall']:.3f}  HV {v['hv_ratio']:.3f}  worst {100 * v['r1_anc_max']:5.1f} / {100 * v['r2_anc_max']:5.1f}")
        G = {}
        for k, v in summ.items():
            mm = re.match(r"(\w+)-ft-t(\d+)_s(\d+)_(greedy|sel|arch)$", k)
            if mm: G.setdefault((mm.group(1), mm.group(4)), []).append((int(mm.group(3)), v))
        S["steps"][step] = {}
        for (mode, view), vs in sorted(G.items()):
            vs = [v for _, v in sorted(vs)]
            row = dict(uns=float(np.mean([v["uns_recall"] for v in vs])), hv=float(np.mean([v["hv_ratio"] for v in vs])),
                       r1=float(np.mean([100 * v["r1_anc_max"] for v in vs])), r2=float(np.mean([100 * v["r2_anc_max"] for v in vs])),
                       beats=int(sum(v["r1_anc_max"] < sw["r1_anc_max"] and v["r2_anc_max"] < sw["r2_anc_max"] for v in vs)), seeds=len(vs),
                       uns_per_seed=[round(v["uns_recall"], 4) for v in vs])
            S["steps"][step][(mode + "|" + view)] = row
            print(f"  {mode:5s} {view:6s} uns {row['uns']:.3f}  HV {row['hv']:.3f}  worst {row['r1']:5.1f} / {row['r2']:5.1f}  beats {row['beats']}/{row['seeds']}  (uns per seed {row['uns_per_seed']})")
    fin = S["steps"].get(a.final, {}); g = lambda m: fin.get(m + "|greedy")
    print("\nPre-stated predictions, two objectives (greedy view, final step, mean over seeds)")
    if all(g(m) for m in MODES):
        say("M0", all(g(m)["hv"] >= PRED["M0_hv_min"] for m in MODES), "greedy HV ratio: " + ", ".join(f"{m} {g(m)['hv']:.3f}" for m in MODES))
        u = {m: g(m)["uns"] for m in MODES}
        say("M1", u["tchI"] >= PRED["M1_ratio_min"] * u["tchS"], f"pair B: unsupported recall tchI {u['tchI']:.3f} vs tchS {u['tchS']:.3f} (ratio {u['tchI'] / max(u['tchS'], 1e-9):.2f})")
        say("M2", u["tchU"] >= PRED["M2_ratio_min"] * u["tch"], f"pair A: unsupported recall tchU {u['tchU']:.3f} vs tch {u['tch']:.3f} (ratio {u['tchU'] / max(u['tch'], 1e-9):.2f})")
        r1 = max(u["tchS"], u["tch"]) / max(min(u["tchS"], u["tch"]), 1e-9); r2 = max(u["tchU"], u["tchI"]) / max(min(u["tchU"], u["tchI"]), 1e-9)
        say("M3", r1 <= PRED["M3_ratio_max"] and r2 <= PRED["M3_ratio_max"], f"same reference, other treatment: tchS/tch factor {r1:.2f}, tchU/tchI factor {r2:.2f}")
        hi, lo = PRED["M4_wins"]
        say("M4", all(g(m)["beats"] >= hi for m in ("tchI", "tchU")) and all(g(m)["beats"] <= lo for m in ("tch", "tchS")),
            "greedy wins over the exact sweep, both directions: " + ", ".join(f"{m} {g(m)['beats']}/{g(m)['seeds']}" for m in MODES))
    else:
        print("M0-M4: no greedy results for all four losses at the final step")
    return S


class Tee:
    """Print to the terminal and to a file."""
    def __init__(self, path): self.f = open(path, "w"); self.o = sys.stdout
    def write(self, s): self.o.write(s); self.f.write(s); self.f.flush()
    def flush(self): self.o.flush(); self.f.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exact", default=os.path.join(ROOT, "data", "kp3", "kp3_exact.json")); ap.add_argument("--exact11", default=os.path.join(ROOT, "data", "kp3", "kp3_exact11.json"))
    ap.add_argument("--fronts", default=os.path.join(ROOT, "data", "kp", "kp50_fronts.json"), help="PMOCO's 40 KP50 instances with exact fronts (part 2)")
    ap.add_argument("--results", default=os.path.join(ROOT, "results")); ap.add_argument("--inst", type=int, default=40)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--mc", type=int, default=200000)
    ap.add_argument("--final", type=int, default=30000); ap.add_argument("--parts", default="3,2")
    ap.add_argument("--with-round10", dest="with_round10", action="store_true",
                    help="score rounds 10 and 11 against one best front (also reads round 10's ev10_*.json); writes summary10_11.*")
    ap.add_argument("--out", default=".", help="folder for summary11.json and summary11.txt")
    a = ap.parse_args(); out = dict(predictions=PRED)
    name = "summary10_11" if a.with_round10 else "summary11"
    os.makedirs(a.out, exist_ok=True); sys.stdout = Tee(os.path.join(a.out, name + ".txt"))
    if "3" in a.parts.split(","): out["part3"], out["per_instance"] = part3(a)
    if "2" in a.parts.split(","): out["part2"] = part2(a)
    json.dump(out, open(os.path.join(a.out, name + ".json"), "w"), default=str)


if __name__ == "__main__":
    main()
