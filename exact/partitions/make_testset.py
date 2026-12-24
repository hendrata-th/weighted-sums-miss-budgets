"""The 48 small test hosts G(N, p) and their exact fronts, by enumeration of every vertex partition.

This is the generator of data/graph/testset.json (Section 7.2, "Small hosts with exact fronts"; Table 2, top
row; Appendix F.6): hosts G(N, p) with N in {10, 11, 12, 13} and p in {0.5, 0.75}, six per cell, and for each
host the exact Pareto front for the detectors f(k) = k ("lin"), k^2 ("sq") and C(k,3) ("c3"), with the
supported flags decided in exact rational arithmetic.

How to run (the defaults regenerate the 48 hosts; about 4 minutes with 4 workers, N = 13 takes about half a
minute per host and detector):
    python exact/partitions/make_testset.py --workers 4 --out testset.json
    python exact/partitions/make_testset.py --workers 4 --out testset.json --compare data/graph/testset.json
A quick run on smaller hosts:
    python exact/partitions/make_testset.py --sizes 8 9 --per 2 --out small.json

Expected output with the defaults:
    lin pareto points 1390 unsupported 524 (38%)
    sq pareto points 1447 unsupported 541 (37%)
    c3 pareto points 917 unsupported 217 (24%)
and, with --compare, "identical to ... apart from the timing field: True".

Output format: a list of hosts, each {N, p, seed, A (adjacency matrix), fr: {detector: {pareto: [[PC, Susp], ...],
supported: [bool, ...], secs}}}. Parallel over hosts (multiprocessing)."""
import argparse, json, os, sys, time
import numpy as np
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [HERE, os.path.join(ROOT, "src", "graph")]
from common import host, pareto_from_best, supported_mask


def job(args):
    N, p, seed, fs = args
    from set_partitions import ftable, exact_frontier_partitions
    rng = np.random.default_rng(seed); A = host(N, p, rng)
    out = dict(N=N, p=p, seed=seed, A=A.tolist(), fr={})
    for f in fs:
        t = time.time(); best = exact_frontier_partitions(A, ftable(f, N))
        par = pareto_from_best(best); sup = supported_mask(par)
        out["fr"][f] = dict(pareto=par, supported=sup.tolist(), secs=time.time() - t)
    return out


def strip_secs(hosts):
    """A copy of the test set without the timing field, in plain JSON types, for comparison."""
    hosts = json.loads(json.dumps(hosts))
    for h in hosts:
        for fr in h["fr"].values(): fr.pop("secs", None)
    return hosts


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="testset.json"); ap.add_argument("--sizes", type=int, nargs="+", default=[10, 11, 12, 13])
    ap.add_argument("--ps", type=float, nargs="+", default=[0.5, 0.75]); ap.add_argument("--per", type=int, default=6)
    ap.add_argument("--fs", nargs="+", default=["lin", "sq", "c3"]); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed0", type=int, default=100000)
    ap.add_argument("--compare", default=None, help="an existing test set to compare the result with (timing field ignored)")
    a = ap.parse_args()
    jobs = [(N, p, a.seed0 + 1000 * N + 100 * int(p * 100) + h, a.fs) for N in a.sizes for p in a.ps for h in range(a.per)]
    from set_partitions import ftable, exact_frontier_partitions   # compile once in parent
    exact_frontier_partitions(np.zeros((4, 4), np.uint8), ftable("lin", 4))
    with Pool(a.workers) as pool: res = pool.map(job, jobs, chunksize=1)
    json.dump(res, open(a.out, "w"))
    for f in a.fs:
        tot = sum(len(r["fr"][f]["pareto"]) for r in res); uns = sum(len(r["fr"][f]["pareto"]) - sum(r["fr"][f]["supported"]) for r in res)
        print(f, "pareto points", tot, "unsupported", uns, f"({uns / tot:.0%})")
    print("max secs per host", max(r["fr"][f]["secs"] for r in res for f in a.fs))
    if a.compare:
        ref = json.load(open(a.compare))
        print(f"identical to {os.path.basename(a.compare)} apart from the timing field:", strip_secs(res) == strip_secs(ref))
