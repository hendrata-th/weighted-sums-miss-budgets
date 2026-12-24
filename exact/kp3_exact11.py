"""Round 11 (design11A.md), exact part: the two new Tchebycheff scalarisations of round 11 on the round-10 instances.

Round 10 (kp3_exact.json) solved two scalarisations exactly, for 40 instances and 1,105 preferences:
  far   : maximise min_i p_i z_i                 (PMOCO's loss: reference 0, raw values)
  ideal : minimise max_i p_i (1 - z_i/U_i)       (tchI: reference U, values divided by U)
Round 11 adds the other two corners of the 2 x 2 design (reference point x scaling):
  farS  : maximise min_i p_i z_i/U_i             (reference 0, values divided by U: tchS without its augmentation term)
  idealR: minimise max_i p_i (U_i - z_i)         (reference U, raw values: tchU)
Both are the round-10 solver (kp3_exact.tcheb, lexicographic tie-break, rescaled rows, stage-2 guard) at transformed
weights, because a Tchebycheff problem is unchanged when its weight vector is multiplied by a positive constant:
  farS  = far   with weights p_i / U_i   (min_i (p_i/U_i) z_i)
  idealR= ideal with weights p_i U_i     (max_i (p_i U_i)(1 - z_i/U_i) = max_i p_i (U_i - z_i))
Zero components stay zero, so the boundary-by-construction argument for lattice weights carries over.
The instances, preferences, LP bounds and pair fronts are read from kp3_exact.json (not recomputed), so every answer is
classified with the same exact boundary test.

  python kp3_exact11.py --exact kp3_exact.json --workers 4 --out kp3_exact11.json     # about an hour on 4 cores
  python kp3_exact11.py --inst 1 --maxpref 20 --out smoke11.json                       # smoke test
"""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from kp3_exact import tcheb, on_boundary

KINDS = {"farS": "far", "idealR": "ideal"}          # new kind -> solver side


def weights(kind, p, U):
    w = p / U if kind == "farS" else p * U
    return w / w.sum()


def one_instance(args):
    r, prefs = args; t0 = time.time()
    X = np.array(r["X"]); U = np.array(r["U"]); V = X[:, 1:]; fronts = r["pair_fronts"]
    out = dict(i=r["i"], answers={}, boundary={}, tvalue={}, unsolved=0)
    for kind, side in KINDS.items():
        Z, B, S = [], [], []
        for p in prefs:
            try:
                x, sv = tcheb(X, weights(kind, np.asarray(p, float), U), side, U)
            except RuntimeError:
                Z.append(None); B.append(None); S.append(None); out["unsolved"] += 1; continue
            z = x.astype(float) @ V
            Z.append(z.tolist()); B.append(on_boundary(z, fronts)); S.append(sv)
        out["answers"][kind] = Z; out["boundary"][kind] = B; out["tvalue"][kind] = S
    out["secs"] = time.time() - t0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exact", default=os.path.join(HERE, "..", "data", "kp3", "kp3_exact.json")); ap.add_argument("--inst", type=int, default=40)
    ap.add_argument("--maxpref", type=int, default=0); ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="kp3_exact11.json")
    a = ap.parse_args()
    ex = json.load(open(a.exact)); prefs = np.array(ex["prefs"])[:a.maxpref or None]; rows = ex["rows"][:a.inst]
    parts = a.out + ".parts"; os.makedirs(parts, exist_ok=True); tag = f"p{len(prefs)}"; done = {}
    for r in rows:
        f = os.path.join(parts, f"inst{r['i']:03d}_{tag}.json")
        if os.path.exists(f): done[r["i"]] = json.load(open(f))
    jobs = [(r, prefs) for r in rows if r["i"] not in done]
    print(f"{len(done)} instances already done, {len(jobs)} to solve", flush=True)
    def keep(o):
        json.dump(o, open(os.path.join(parts, f"inst{o['i']:03d}_{tag}.json"), "w")); done[o["i"]] = o
        print(f"instance {o['i']} solved in {o['secs']:.0f}s (unsolved {o['unsolved']})", flush=True)
    if a.workers > 1 and jobs:
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            for o in pool.imap_unordered(one_instance, jobs): keep(o)
    else:
        for j in jobs: keep(one_instance(j))
    G = ex["n_grid"]; off = lambda B: np.mean([not b for b in B if b is not None]) if any(b is not None for b in B) else float("nan")
    for r in rows:
        o = done[r["i"]]
        print(f"inst {r['i']:2d}: off-boundary share farS grid {off(o['boundary']['farS'][:G]):.3f} rand {off(o['boundary']['farS'][G:]):.3f} | "
              f"idealR grid {off(o['boundary']['idealR'][:G]):.3f} rand {off(o['boundary']['idealR'][G:]):.3f} | {o['secs']:.0f}s", flush=True)
    json.dump(dict(source=os.path.basename(a.exact), n_pref=len(prefs), kinds=KINDS, rows=[done[r["i"]] for r in rows]), open(a.out, "w"))
    import shutil; shutil.rmtree(parts, ignore_errors=True)


if __name__ == "__main__":
    main()
