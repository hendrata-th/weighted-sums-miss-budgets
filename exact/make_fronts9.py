"""Round 9 (design9A.md), item 4: exact fronts for the round-8 test instances (NHDE's first 40 KP100 / KP200 instances,
taken from kp{n}_fronts.json) at a DIFFERENT capacity, to test why KP50-trained models collapse at n = 200:
  n = 100, capacity 12.5 (a quarter of the expected total weight, like n = 200 with capacity 25)
  n = 200, capacity 50   (a half, like n = 50 with 12.5 and n = 100 with 25)
Same DP (kp_exact.py) and format as make_fronts8.py, plus the key 'cap'. Shipped as kp100c12.5_fronts.json and
kp200c50_fronts.json; re-running reproduces them (n = 200 takes about 2.5 CPU-minutes per instance):
  python make_fronts9.py --src kp200_fronts.json --cap 50 --procs 4 --out kp200c50_fronts.json"""
import argparse, json, os, sys, time, numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "src", "kp")]
from kp_exact import kp_front
from kp_learn import supported


def one(args):
    X, cap = args; t = time.time()
    Pm, ns = kp_front(X[:, 0], X[:, 1], X[:, 2], cap)
    sup = supported(np.array(Pm)); par = [(-x, -y) for x, y in Pm]
    return dict(X=X.tolist(), pareto=par, supported=sup.tolist(), states=int(ns), secs=time.time() - t, cap=cap)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--cap", type=float, required=True)
    ap.add_argument("--inst", type=int, default=40); ap.add_argument("--procs", type=int, default=4); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    S = json.load(open(os.path.join(HERE, "..", "data", "kp", a.src) if not os.path.isabs(a.src) else a.src))[:a.inst]
    with Pool(a.procs) as p: out = p.map(one, [(np.array(h["X"], float), a.cap) for h in S], chunksize=1)
    for i, o in enumerate(out): print(i, len(o["pareto"]), sum(not s for s in o["supported"]), f"{o['secs']:.0f}s", flush=True)
    json.dump(out, open(a.out, "w"))
