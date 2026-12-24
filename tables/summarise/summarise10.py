"""Round 10 summary: the coverage window at three objectives, exact and learned (Section 7.4, Appendix F.4).

Reads data/kp3/kp3_exact.json (exact Tchebycheff answers, pair fronts, box) and the learned answers
results/knapsack_three_objectives/round10/ev10_*.json. Definitions are the paper's (Proposition 21 and its lemmas):
  boundary of F : points that stay weakly Pareto optimal when one objective is dropped (exact test via the pair fronts);
  box           : a_i = estimated nadir (min over the Pareto points found; at least the true nadir), b_i = exact ideal;
  window, far   : weights w (= pref) with w_j a_j <= min_{i != j} w_i b_i for every j  (reference r = 0, PMOCO's);
  window, ideal : with w_i = pref_i / U_i, w_j (U_j - a_j) >= max_{i != j} w_i (U_i - b_i) for every j  (reference U).
  Outside its window every exact maximiser is on the boundary (proved), so the exact off-boundary share can never exceed
  the window share; 'violations' counts exceptions (expected 0; with the estimated nadir the window can only be too
  small, so a violation would mean the nadir estimate is off).
Learned answers are not exact maximisers, so the window does not bind them; what is compared is how many distinct
Pareto-optimal off-boundary points each solver returns ('interior hits'; Pareto optimality is checked by an exact MIP),
against the exact solvers' counts and the union over everything found ('interior recall').

  python tables/summarise/summarise10.py --workers 4 --out OUTDIR      # writes OUTDIR/summary10.json and summary10.txt

--results DIR names another results folder (either a folder laid out like results/, or a flat folder that holds the
ev10_*.json files of a fresh run). Needs numpy, scipy (HiGHS) and numba; about 15 CPU-minutes (12,380 small MIPs).
The text it prints is the stored results/summaries/round10_summary10.txt.
"""
import argparse, glob, json, math, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "exact"))
from kp3_exact import on_boundary, dominated, window_share, M
from kp_exact import _prune

EXPERIMENT = ("knapsack_three_objectives", "round10")

# ---- pre-stated predictions (written from the exact part before any learned run) ----
PRED = dict(
    L0_hv_min=0.97,           # sanity: every arm's greedy HV ratio (origin reference) at the final step >= 0.97
    L1_share_ratio_min=5.0,   # tchI greedy interior-answer share >= 5 x the better far-reference control's
    L2_inside_window=1.0,     # far-reference controls: greedy interior-answer share <= 1.0 x Pr(W), the far window share
    L3_hits_ratio_min=5.0,    # distinct interior hits per instance (greedy): tchI >= 5 x the better control
    L4_hv_gap_max=0.01,       # |HV0 tchI - HV0 control| <= 0.01 (greedy), although L1 separates them
    L5_arch_ratio_min=3.0,    # far-reference controls: archive interior hits >= 3 x their greedy interior hits
    L6_sampler_ratio_max=2.0, # tch and tchP greedy interior-answer shares within a factor of 2 of each other
)
# exact-part facts re-checked on every run (they hold in the shipped kp3_exact.json): F1 no exact off-boundary
# answer outside its window; F2 exact off-boundary share far < ideal / 10; F3 no point found by anything (exact answers,
# learned archives) beats an exact answer's Tchebycheff value, which checks the MIPs against the learned models too.


def win_far(P, a, b):
    P = np.asarray(P); ok = np.ones(len(P), bool)
    for j in range(M):
        rhs = np.min(np.stack([P[:, i] * b[i] for i in range(M) if i != j], 1), 1); ok &= P[:, j] * a[j] <= rhs + 1e-12
    return ok


def win_ideal(P, a, b, U):
    W = np.asarray(P) / U; ok = np.ones(len(W), bool)
    for j in range(M):
        rhs = np.max(np.stack([W[:, i] * (U[i] - b[i]) for i in range(M) if i != j], 1), 1); ok &= W[:, j] * (U[j] - a[j]) >= rhs - 1e-12
    return ok & (np.asarray(P) > 0).all(1)


def distinct(Z):
    return np.unique(np.round(np.asarray(Z, np.float64), 9), axis=0) if len(Z) else np.zeros((0, M))


def envelope(Z):
    """Non-dominated subset (maximisation), duplicates removed: staircase sweep in z1-descending order (kp_exact._prune)."""
    Z = distinct(Z)
    if len(Z) == 0: return Z
    return Z[_prune(np.lexsort((-Z[:, 2], -Z[:, 1], -Z[:, 0])), Z[:, 1].copy(), Z[:, 2].copy())]


def hv(P, ref):
    """Hypervolume (maximisation) above ref: slices along z3 with an incrementally updated 2-D staircase. Same value as
    kp3_exact.hv3, much faster on large sets."""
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
    """int bit masks -> objective vectors (float64)."""
    mk = np.asarray(masks, np.int64).reshape(-1)
    if len(mk) == 0: return np.zeros((0, M))
    bits = (mk[:, None] >> np.arange(X.shape[0], dtype=np.int64)) & 1
    return bits.astype(np.float64) @ X[:, 1:1 + M]


def per_instance(args):
    """Everything for one instance: exact metrics, and the learned answers' boundary flags, interior hits and HV."""
    r, nets, G, mc = args; t0 = time.time()
    X = np.array(r["X"]); U = np.array(r["U"]); b = np.array(r["ideal"]); a = np.array(r["nadir_est"]); fr = r["pair_fronts"]
    prefs = np.array(PREFS); rnd = slice(G, None)
    out = dict(i=r["i"], geom=dict(t=(a / U).tolist(), D=((b - a) / U).tolist()))
    Dir = np.random.default_rng(1000 + r["i"]).dirichlet(np.ones(M), size=mc)
    out["pw_far"] = float(win_far(Dir, a, b).mean()); out["pw_ideal"] = float(win_ideal(Dir, a, b, U).mean())
    eps = (b - a) / a; out["first_order_far"] = window_share(eps)          # unequal offsets: indicative only
    inw = dict(far=win_far(prefs, a, b), ideal=win_ideal(prefs, a, b, U))
    known = []
    for kind in ("far", "ideal"):                   # a problem HiGHS could not solve (None) is left out of every share
        ok = np.array([b is not None for b in r["boundary"][kind]]); off = np.array([b is False for b in r["boundary"][kind]])
        Z = np.array([z if z is not None else [np.nan] * M for z in r["answers"][kind]]); known.append(Z[ok])
        sh = lambda sl: float(off[sl][ok[sl]].mean())
        out[f"ex_{kind}"] = dict(share_rand=sh(rnd), share_grid=sh(slice(0, G)), in_window_rand=float(inw[kind][rnd].mean()),
                                 grid_in_window=int(inw[kind][:G].sum()), violations=int((off & ~inw[kind]).sum()),
                                 hits_grid=len(distinct(Z[:G][off[:G]])), hits_all=len(distinct(Z[off])), unsolved=int((~ok).sum()))
    # learned answers: boundary flags, Pareto-optimal interior hits, HV
    cache = {}
    def pareto(z):
        k = tuple(np.round(z, 9))
        if k not in cache: cache[k] = not dominated(X, np.asarray(z), U)
        return cache[k]
    nets = {nm: {v: values(d[v], X) for v in ("greedy", "sel", "arch")} for nm, d in nets.items()}   # this instance's answers
    pool = [z for K in known for z in K] + [z for nm in nets for z in nets[nm]["arch"]]
    ref = envelope(pool); refset = set(map(tuple, np.round(ref, 9)))
    # F3: no point found by anything (exact or learned) has a strictly better Tchebycheff value than an exact answer
    PA = np.asarray(pool, np.float64)
    for kind, K in zip(("far", "ideal"), known):
        ok = np.array([b is not None for b in r["boundary"][kind]]); beaten = 0
        for p, z in zip(prefs[ok], K):
            m = p > 0
            if kind == "far":
                v = np.min(p[m] * z[m]); best = np.max(np.min(PA[:, m] * p[m], 1)); beaten += bool(best > v + 1e-8 * abs(v) + 1e-12)
            else:
                v = np.max(p[m] * (1 - z[m] / U[m])); best = np.min(np.max(p[m] * (1 - PA[:, m] / U[m]), 1)); beaten += bool(best < v - 1e-8 * abs(v) - 1e-12)
        out[f"ex_{kind}"]["beaten"] = int(beaten)
    def hits(Z):
        Z = distinct(Z); Z = Z[[not on_boundary(z, fr) for z in Z]]
        return [tuple(z) for z in Z if tuple(np.round(z, 9)) in refset and pareto(z)]  # not in the envelope -> dominated
    union = set()
    for kind in ("far", "ideal"):
        h = hits(known[0] if kind == "far" else known[1]); out[f"ex_{kind}"]["pareto_hits"] = len(h); union |= set(h)
    hv_ref = dict(origin=np.zeros(M), nadir=a - 1e-9)
    hv_all = {k: hv(ref, v) for k, v in hv_ref.items()}
    for kind, K in zip(("far", "ideal"), known):
        out[f"ex_{kind}"]["hv"] = {k: hv(envelope(K), v) / hv_all[k] for k, v in hv_ref.items()}
    out["learned"] = {}
    for nm, d in nets.items():
        e = {}
        for view in ("greedy", "sel", "arch"):
            Z = d[view]
            v = dict(hits=None)
            rl = slice(G, max(len(Z), G + 1))                # learned runs may score fewer preferences (smoke tests)
            if view != "arch":
                off = np.array([not on_boundary(z, fr) for z in Z])
                v.update(share_rand=float(off[rl].mean()), share_grid=float(off[:G].mean()))
            h = hits(Z); v["hits"] = len(h); union |= set(h)
            if view != "arch":                              # share of preferences answered by a Pareto-optimal interior point
                hs = set(h); fl = np.array([tuple(np.round(z, 9)) in hs for z in Z])
                v.update(ihit_rand=float(fl[rl].mean()), ihit_grid=float(fl[:G].mean()))
            v["hv"] = {k: hv(envelope(Z), vv) / hv_all[k] for k, vv in hv_ref.items()}
            e[view] = v
        out["learned"][nm] = e
    out["union_hits"] = len(union); out["mips"] = len(cache); out["secs"] = time.time() - t0
    return out


def find(results, pattern):
    """This round's files: <results>/<experiment>/<round>/<pattern>, or <results>/<pattern> (flat folder of a fresh run)."""
    for d in (os.path.join(results, *EXPERIMENT), results):
        fs = sorted(glob.glob(os.path.join(d, pattern)))
        if fs: return fs
    return []


class Tee:
    """Print to the terminal and to a file."""
    def __init__(self, path): self.f = open(path, "w"); self.o = sys.stdout
    def write(self, s): self.o.write(s); self.f.write(s); self.f.flush()
    def flush(self): self.o.flush(); self.f.flush()


def main():
    global PREFS
    ap = argparse.ArgumentParser(); ap.add_argument("--exact", default=os.path.join(ROOT, "data", "kp3", "kp3_exact.json"))
    ap.add_argument("--results", default=os.path.join(ROOT, "results")); ap.add_argument("--inst", type=int, default=40)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--mc", type=int, default=200000)
    ap.add_argument("--final", type=int, default=30000, help="training step whose checkpoints carry the predictions")
    ap.add_argument("--out", default=".", help="folder for summary10.json and summary10.txt")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); sys.stdout = Tee(os.path.join(a.out, "summary10.txt"))
    ex = json.load(open(a.exact)); PREFS = ex["prefs"]; G = ex["n_grid"]; rows = ex["rows"][:a.inst]
    nets = {}
    for f in find(a.results, "ev10_*.json"):
        d = json.load(open(f))
        for nm, v in d["nets"].items(): nets[nm] = v
    print(f"round 10: {len(rows)} instances, {len(PREFS)} preferences ({G} grid + {len(PREFS) - G} random), {len(nets)} learned checkpoints")
    jobs = [(r, {nm: {v: d[v][k] for v in ("greedy", "sel", "arch")} for nm, d in nets.items()}, G, a.mc) for k, r in enumerate(rows)]
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers, initializer=_init, initargs=(PREFS,)) as p: res = list(p.imap(per_instance, jobs))
    else:
        res = [per_instance(j) for j in jobs]
    mean = lambda f: float(np.mean([f(x) for x in res]))
    S = dict(n_inst=len(res), geometry=dict(t=np.mean([x["geom"]["t"] for x in res], 0).tolist(), D=np.mean([x["geom"]["D"] for x in res], 0).tolist()))
    print("\n== Exact part (random preferences unless 'grid') ==")
    print(f"box, in units of the LP bound: offset a/U = {np.round(S['geometry']['t'], 3).tolist()}, range (b-a)/U = {np.round(S['geometry']['D'], 3).tolist()}")
    for kind in ("far", "ideal"):
        k = f"ex_{kind}"
        S[k] = {m: mean(lambda x: x[k][m]) for m in ("share_rand", "share_grid", "in_window_rand", "grid_in_window", "violations", "hits_grid", "hits_all", "pareto_hits")}
        S[k]["violations"] = int(sum(x[k]["violations"] for x in res)); S[k]["hv_origin"] = mean(lambda x: x[k]["hv"]["origin"])
        S[k]["hv_nadir"] = mean(lambda x: x[k]["hv"]["nadir"]); S[k]["unsolved"] = int(sum(x[k]["unsolved"] for x in res))
        S[k]["beaten"] = int(sum(x[k]["beaten"] for x in res))
        print(f"{kind:5s}: off-boundary share {S[k]['share_rand']:.4f} (grid {S[k]['share_grid']:.4f}); preferences in the window {S[k]['in_window_rand']:.4f};"
              f" grid weights in the window {S[k]['grid_in_window']:.1f}/{G}; distinct interior points from the grid {S[k]['hits_grid']:.1f},"
              f" from all {len(PREFS)} {S[k]['hits_all']:.1f}; violations {S[k]['violations']}; HV0 {S[k]['hv_origin']:.4f}, HVnad {S[k]['hv_nadir']:.4f};"
              f" unsolved MIPs {S[k]['unsolved']}")
    S["pw_far"] = mean(lambda x: x["pw_far"]); S["pw_ideal"] = mean(lambda x: x["pw_ideal"]); S["first_order_far"] = mean(lambda x: x["first_order_far"])
    print(f"window share Pr(W) (Monte Carlo over the definition): far {S['pw_far']:.4f}, ideal {S['pw_ideal']:.4f};"
          f" first-order formula at the instance's ranges (offsets unequal, indicative) {S['first_order_far']:.4f}")
    print(f"union of interior Pareto points found by anything: {mean(lambda x: x['union_hits']):.1f} per instance")
    S["union_hits"] = mean(lambda x: x["union_hits"])
    if nets:
        print("\n== Learned part: per checkpoint (mean over instances) ==")
        print(f"{'checkpoint':22s} {'view':6s} {'off-bdry':>8s} {'int-ans':>8s} {'grid':>6s} {'hits':>6s} {'recall':>6s} {'HV0':>6s} {'HVnad':>6s}")
        L = {}
        for nm in nets:
            L[nm] = {}
            for view in ("greedy", "sel", "arch"):
                g = lambda f: mean(lambda x: f(x["learned"][nm][view]))
                L[nm][view] = dict(share_rand=g(lambda v: v.get("share_rand", np.nan)), share_grid=g(lambda v: v.get("share_grid", np.nan)),
                                   ihit_rand=g(lambda v: v.get("ihit_rand", np.nan)), ihit_grid=g(lambda v: v.get("ihit_grid", np.nan)),
                                   hits=g(lambda v: v["hits"]), recall=mean(lambda x: x["learned"][nm][view]["hits"] / max(x["union_hits"], 1)),
                                   hv_origin=g(lambda v: v["hv"]["origin"]), hv_nadir=g(lambda v: v["hv"]["nadir"]))
                v = L[nm][view]
                print(f"{nm:22s} {view:6s} {v['share_rand']:8.4f} {v['ihit_rand']:8.4f} {v['ihit_grid']:6.3f} {v['hits']:6.1f} {v['recall']:6.3f} {v['hv_origin']:6.4f} {v['hv_nadir']:6.4f}")
        S["learned"] = L
        fin = {nm: L[nm] for nm in L if nets[nm]["tstep"] == a.final}
        modes = sorted({nets[nm]["mode"] for nm in fin})
        agg = {m: {view: {k: float(np.mean([fin[nm][view][k] for nm in fin if nets[nm]["mode"] == m])) for k in fin[next(iter(fin))][view]}
                   for view in ("greedy", "sel", "arch")} for m in modes}
        S["by_mode_final"] = agg
        print(f"\n== Learned part at {a.final} steps, mean over seeds ==")
        for m in modes:
            for view in ("greedy", "sel", "arch"):
                v = agg[m][view]; print(f"{m:5s} {view:6s} off-boundary {v['share_rand']:.4f}  interior answers {v['ihit_rand']:.4f}  hits {v['hits']:.1f}  recall {v['recall']:.3f}  HV0 {v['hv_origin']:.4f}  HVnad {v['hv_nadir']:.4f}")
    # ---- facts and predictions ----
    print("\n== Exact-part facts (re-checked) ==")
    def say(tag, ok, txt): print(f"{tag}: {'HELD' if ok else 'NOT HELD'}  {txt}")
    fv, iv = S["ex_far"]["violations"], S["ex_ideal"]["violations"]
    say("F1", fv + iv == 0, f"exact off-boundary answers outside the window: far {fv}, ideal {iv}")
    fs, is_ = S["ex_far"]["share_rand"], S["ex_ideal"]["share_rand"]
    say("F2", is_ >= 10 * fs, f"exact off-boundary share: far {fs:.4f}, ideal {is_:.4f}")
    fb, ib = S["ex_far"]["beaten"], S["ex_ideal"]["beaten"]
    say("F3", fb + ib == 0, f"exact answers beaten by a point found by anything, exact or learned (checks the MIPs, 1e-8 relative): far {fb}, ideal {ib}")
    print("\n== Pre-stated predictions (final step, mean over seeds) ==")
    A = S.get("by_mode_final", {}); ctl = [m for m in ("tch", "tchP") if m in A]
    if "tchI" in A and ctl:
        gi = lambda m, k: A[m]["greedy"][k]
        say("L0", all(gi(m, "hv_origin") >= PRED["L0_hv_min"] for m in A), "greedy HV0 per arm: " + ", ".join(f"{m} {gi(m, 'hv_origin'):.4f}" for m in A)
            + "  (if NOT HELD, an arm is undertrained and L1-L6 say little)")
        best = max(ctl, key=lambda m: gi(m, "ihit_rand"))
        say("L1", gi("tchI", "ihit_rand") >= PRED["L1_share_ratio_min"] * gi(best, "ihit_rand"),
            f"greedy interior-answer share: tchI {gi('tchI', 'ihit_rand'):.4f}, " + ", ".join(f"{m} {gi(m, 'ihit_rand'):.4f}" for m in ctl))
        say("L2", all(gi(m, "ihit_rand") <= PRED["L2_inside_window"] * S["pw_far"] for m in ctl),
            f"far-reference controls vs the far window share Pr(W) = {S['pw_far']:.4f}: " + ", ".join(f"{m} {gi(m, 'ihit_rand'):.4f}" for m in ctl))
        bh = max(ctl, key=lambda m: gi(m, "hits"))
        say("L3", gi("tchI", "hits") >= PRED["L3_hits_ratio_min"] * max(gi(bh, "hits"), 1e-9),
            f"distinct interior hits per instance (greedy): tchI {gi('tchI', 'hits'):.1f}, " + ", ".join(f"{m} {gi(m, 'hits'):.1f}" for m in ctl))
        hg = max(abs(gi("tchI", "hv_origin") - gi(m, "hv_origin")) for m in ctl)
        say("L4", hg <= PRED["L4_hv_gap_max"], f"largest greedy HV0 gap between tchI and a control: {hg:.4f}")
        say("L5", all(A[m]["arch"]["hits"] >= PRED["L5_arch_ratio_min"] * max(gi(m, "hits"), 1e-9) for m in ctl),
            "interior hits, archive vs greedy: " + ", ".join(f"{m} {A[m]['arch']['hits']:.1f} vs {gi(m, 'hits'):.1f}" for m in ctl))
        if {"tch", "tchP"} <= set(A):
            x, y = gi("tch", "ihit_rand"), gi("tchP", "ihit_rand")
            say("L6", max(x, y) <= PRED["L6_sampler_ratio_max"] * max(min(x, y), 1e-9), f"greedy interior-answer share: tch {x:.4f}, tchP {y:.4f}")
    else:
        print("L0-L6: no learned results at the final step yet")
    json.dump(dict(summary=S, per_instance=res, predictions=PRED), open(os.path.join(a.out, "summary10.json"), "w"))


def _init(prefs):
    global PREFS
    PREFS = prefs


if __name__ == "__main__":
    main()
