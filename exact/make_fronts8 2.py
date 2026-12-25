"""Round 8 (design8A.md), item 1: exact bi-objective knapsack fronts for the first 40 instances of the KP100 and KP200
test sets that NHDE ships (github.com/bill-cjb/NHDE, commit f9bca1b, MIT; NHDE-P/MOKP/POMO/data/testdata_kp_size{n}.pt,
200 instances each, columns (weight, v1, v2), float32, capacity 25 as in PMOCO/EMNH/NHDE).  The fronts are computed by
kp_exact.py (3-D dominance DP) and shipped as kp{n}_fronts.json in the same format as kp50_fronts.json (X as float64
copies of the float32 data, 'pareto' in maximisation form, 'supported' mask).  Re-running this script reproduces them:
  python make_fronts8.py --data ../ext/NHDE/NHDE-P/MOKP/POMO/data/testdata_kp_size100.pt --n 100 --out kp100_fronts.json"""
import argparse, json, os, sys, time, numpy as np, torch
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "src", "kp")]
from kp_exact import kp_front
from kp_learn import supported
CAP = {50: 12.5, 100: 25.0, 200: 25.0}


def one(args):
    X, cap = args; t = time.time()
    Pm, ns = kp_front(X[:, 0], X[:, 1], X[:, 2], cap)
    sup = supported(np.array(Pm)); par = [(-x, -y) for x, y in Pm]
    return dict(X=X.tolist(), pareto=par, supported=sup.tolist(), states=int(ns), secs=time.time() - t)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--inst", type=int, default=40); ap.add_argument("--procs", type=int, default=4); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    D = torch.load(a.data).double().numpy()[:a.inst]; assert D.shape[1] == a.n, D.shape
    with Pool(a.procs) as p: out = p.map(one, [(D[i], CAP[a.n]) for i in range(len(D))], chunksize=1)
    for i, o in enumerate(out): print(i, len(o["pareto"]), sum(not s for s in o["supported"]), f"{o['secs']:.0f}s", flush=True)
    json.dump(out, open(a.out, "w"))
