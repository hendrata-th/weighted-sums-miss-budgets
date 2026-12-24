"""Round 8 (design8A.md), NSGA-II baseline: pymoo NSGA-II (binary encoding, two-point crossover, bit-flip mutation, greedy
repair by value/weight ratio; seed = instance index) on the 40-instance exact-front knapsack sets, n = 50 (PMOCO's KP50
test set) and n = 100 / 200 (NHDE's test sets), and on TSP13. Settings as round 7 (pop 100 x 400 generations = 40k
evaluations) and a 5x longer run (pop 200 x 1000). Objective values are float64 sums, so no snapping is needed.
Scored with kp_learn.metrics like every other method (maximisation form; TSP lengths negated). Needs pymoo (0.6).
  python nsga8.py --problem kp --size 200 --pop 100 --gen 400 --procs 8 --out ../results/nsga8_kp200_p100g400.json"""
import argparse, json, os, sys, time, numpy as np
from multiprocessing import Pool

CAPS = {50: 12.5, 100: 25.0, 200: 25.0}


def run_one(args):
    pkg, problem, size, b, pop, gen = args
    sys.path.insert(0, os.path.join(pkg, "kp"))
    from kp_learn import metrics
    from pymoo.core.problem import ElementwiseProblem
    from pymoo.core.repair import Repair
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.operators.sampling.rnd import BinaryRandomSampling, PermutationRandomSampling
    from pymoo.operators.crossover.pntx import TwoPointCrossover
    from pymoo.operators.mutation.bitflip import BitflipMutation
    from pymoo.operators.crossover.ox import OrderCrossover
    from pymoo.operators.mutation.inversion import InversionMutation
    from pymoo.optimize import minimize
    f = os.path.join(pkg, "..", "data", "kp", f"kp{size}_fronts.json") if problem == "kp" else os.path.join(pkg, "..", "data", "tsp", "tsp13_fronts.json")
    h = json.load(open(f))[b]; X = np.array(h["X"], float); sup = np.array(h["supported"], bool)
    if problem == "kp":
        par = [tuple(p) for p in h["pareto"]]
        class KP(ElementwiseProblem):
            def __init__(s): s.w, s.v1, s.v2, s.cap = X[:, 0], X[:, 1], X[:, 2], CAPS[size]; super().__init__(n_var=len(X), n_obj=2, xl=0, xu=1, vtype=bool)
            def _evaluate(s, x, out, *a, **k): out["F"] = [-(s.v1 @ x), -(s.v2 @ x)]
        class KPRepair(Repair):
            def _do(s, problem, Xp, **k):
                Xp = Xp.astype(bool)
                for x in Xp:
                    order = np.argsort((problem.v1 + problem.v2) / problem.w)
                    for j in order:
                        if problem.w @ x <= problem.cap: break
                        if x[j]: x[j] = False
                return Xp
        pr = KP(); alg = NSGA2(pop_size=pop, sampling=BinaryRandomSampling(), crossover=TwoPointCrossover(), mutation=BitflipMutation(), repair=KPRepair(), eliminate_duplicates=True)
    else:
        par = [(-x, -y) for x, y in h["pareto"]]
        D1 = np.linalg.norm(X[:, None, :2] - X[None, :, :2], axis=-1); D2 = np.linalg.norm(X[:, None, 2:] - X[None, :, 2:], axis=-1)
        class TSP(ElementwiseProblem):
            def __init__(s): super().__init__(n_var=len(X), n_obj=2)
            def _evaluate(s, x, out, *a, **k):
                y = np.roll(x, -1); out["F"] = [D1[x, y].sum(), D2[x, y].sum()]
        pr = TSP(); alg = NSGA2(pop_size=pop, sampling=PermutationRandomSampling(), crossover=OrderCrossover(), mutation=InversionMutation(), eliminate_duplicates=True)
    t = time.time(); res = minimize(pr, alg, ("n_gen", gen), seed=b, verbose=False)
    F = np.atleast_2d(res.F); found = [(-float(a), -float(c)) for a, c in F]      # maximisation form for both problems
    # sanity: nothing found may strictly dominate an exact Pareto point
    P = np.array(par); bad = sum(1 for x, y in found if np.any((x >= P[:, 0] - 1e-9) & (y >= P[:, 1] - 1e-9) & ((x > P[:, 0] + 1e-7) | (y > P[:, 1] + 1e-7))) and not any(abs(x - p) < 1e-7 and abs(y - q) < 1e-7 for p, q in par))
    m = metrics(par, sup, found); m["dominating_exact"] = bad; m["secs"] = time.time() - t
    return dict(i=b, NSGA2=m, answers=found)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--pkg", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    ap.add_argument("--problem", choices=["kp", "tsp"], required=True); ap.add_argument("--size", type=int, default=50, choices=[50, 100, 200])
    ap.add_argument("--inst", type=int, default=40); ap.add_argument("--pop", type=int, default=100); ap.add_argument("--gen", type=int, default=400)
    ap.add_argument("--procs", type=int, default=4); ap.add_argument("--out", required=True); a = ap.parse_args()
    with Pool(a.procs) as p: rows = p.map(run_one, [(os.path.abspath(a.pkg), a.problem, a.size, b, a.pop, a.gen) for b in range(a.inst)])
    rows.sort(key=lambda r: r["i"]); k = "NSGA2"
    n = sum(r[k]["n"] for r in rows); nu = sum(r[k]["n_uns"] for r in rows)
    summ = dict(sup_recall=sum(r[k]["hit_sup"] for r in rows) / (n - nu), uns_recall=sum(r[k]["hit_uns"] for r in rows) / max(nu, 1),
                **{m: float(np.mean([r[k][m] for r in rows])) for m in rows[0][k] if m not in ("n", "n_uns", "hit_sup", "hit_uns")})
    summ["dominating_exact_total"] = int(sum(r[k]["dominating_exact"] for r in rows))
    print(json.dumps({x: round(v, 4) for x, v in summ.items()}))
    answers = [r.pop("answers") for r in rows]
    json.dump(dict(rows=rows, summary={k: summ}, args=vars(a), answers=answers), open(a.out, "w"))
