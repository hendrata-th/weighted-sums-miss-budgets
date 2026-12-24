"""Audit of the exact three-objective answers (Appendix F.4, 'Checks': "We re-solved the first stage of all 88,400
programs: no other answer moved, and no boundary flag changes").

The exact solver (exact/kp3_exact.py: tcheb) works in two stages: stage 1 optimises the Tchebycheff value alone, stage 2
keeps that value and maximises sum_i z_i/U_i, so that the answer is Pareto optimal. This script re-solves stage 1 of
every program of data/kp3/kp3_exact.json (scalarisations 'far' and 'ideal', 40 instances x 1,105 preferences each) and
compares its value with the stored answer's exact value. A stored answer whose value is worse than stage 1's means that
stage 2 (the tie-break) drifted inside HiGHS's feasibility tolerance. For each drift it reports whether the boundary
flag would change.

  python tables/summarise/stage1_scan.py --workers 4 --out OUTDIR      # writes OUTDIR/stage1_scan.json and .txt

Needs numpy, scipy (HiGHS) and numba; 88,400 small MIPs, about an hour of CPU time. Each entry of the JSON is
[instance, scalarisation, preference index, stored value, stage-1 value, stored boundary flag, stage-1 boundary flag].
"""
import argparse, json, os, sys, time
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "exact"))
import kp3_exact as K3


def tval(p, z, kind, U):
    m = p > 0
    return float(np.min(p[m] * z[m])) if kind == "far" else float(np.max(p[m] * (1 - z[m] / U[m])))


def stage1(X, p, kind, U):
    w, V = X[:, 0], X[:, 1:]; n = len(w); P = [i for i in range(3) if p[i] > 0]
    sig = min(p[i] * V[:, i].sum() for i in P) if kind == "far" else max(p[i] for i in P)
    rows = [np.r_[w, 0.0]]; lo = [-np.inf]; hi = [K3.CAP]
    for i in P:
        if kind == "far": rows.append(np.r_[V[:, i], -sig / p[i]]); lo.append(0.0); hi.append(np.inf)
        else: rows.append(np.r_[V[:, i], U[i] * sig / p[i]]); lo.append(U[i]); hi.append(np.inf)
    x = np.round(K3._solve(np.r_[np.zeros(n), -1e6 if kind == "far" else 1e6], np.array(rows), lo, hi, np.r_[np.ones(n), 0], (0.0, 1.0))[:n])
    return x @ V


def one(args):
    r, prefs = args; X = np.array(r["X"]); U = np.array(r["U"]); out = []
    for kind in ("far", "ideal"):
        for k, z in enumerate(r["answers"][kind]):
            if z is None: continue
            p = np.array(prefs[k]); z = np.array(z); v = tval(p, z, kind, U)
            try: z1 = stage1(X, p, kind, U)
            except RuntimeError: out.append((r["i"], kind, k, None, None, None, None)); continue
            v1 = tval(p, z1, kind, U); worse = (v1 - v) if kind == "far" else (v - v1)
            if worse > 1e-9 * abs(v):
                out.append((r["i"], kind, k, v, v1, bool(r["boundary"][kind][k]), bool(K3.on_boundary(z1, r["pair_fronts"]))))
    return r["i"], out


class Tee:
    """Print to the terminal and to a file."""
    def __init__(self, path): self.f = open(path, "w"); self.o = sys.stdout
    def write(self, s): self.o.write(s); self.f.write(s); self.f.flush()
    def flush(self): self.o.flush(); self.f.flush()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exact", default=os.path.join(ROOT, "data", "kp3", "kp3_exact.json"))
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--inst", type=int, default=0, help="only the first instances (0 = all)")
    ap.add_argument("--out", default=".", help="folder for stage1_scan.json and stage1_scan.txt")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); sys.stdout = Tee(os.path.join(a.out, "stage1_scan.txt"))
    E = json.load(open(a.exact)); rows = E["rows"][:a.inst or None]; t0 = time.time(); res = []
    n = sum(z is not None for r in rows for kind in ("far", "ideal") for z in r["answers"][kind])
    with Pool(a.workers) as pool:
        for i, out in pool.imap_unordered(one, [(r, E["prefs"]) for r in rows]):
            res += out; print(f"instance {i} scanned ({time.time() - t0:.0f}s): {len(out)} drifts", flush=True)
    res.sort(key=lambda x: (x[0], x[1], x[2]))
    json.dump(res, open(os.path.join(a.out, "stage1_scan.json"), "w"))
    flips = [x for x in res if x[5] is not None and x[5] != x[6]]
    print(f"drifts: {len(res)} of {n:,} problems; boundary flag would change for {len(flips)}")
    for x in res[:30]: print(x)
