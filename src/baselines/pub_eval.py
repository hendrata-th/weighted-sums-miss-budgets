"""Round 7 (design7A.md), item 3: per-budget regret of two more published neural MOCO solvers, EMNH and NHDE-P
(Chen et al., NeurIPS 2023; github.com/bill-cjb/EMNH and github.com/bill-cjb/NHDE), with their own pretrained models
and their own test protocols, on the SAME instances and exact fronts as PMOCO in rounds 4-6:
  kp  : PMOCO's 40 KP50 instances (data/kp/kp50_fronts.json), capacity 12.5
  tsp : the 40 bi-objective TSP instances with n = 13 (data/tsp/tsp13_fronts.json); the published models were trained at
        n = 20 and are used zero-shot (EMNH fine-tunes per weight on random n = 13 instances, which is its protocol).
Scores are kp/kp_learn.metrics, exactly as for PMOCO (anchored worst r1/r2, unsupported recall, HV ratio).
Views: 'sel' = the set the method returns; 'arch' = the Pareto envelope of every rollout it generated (EMNH only; NHDE-P
returns its archive already).
  python pub_eval.py emnh --problem kp --out pub_emnh_kp.json --device cuda:0
  python pub_eval.py nhde --problem tsp --out pub_nhde_tsp.json --device cuda:0
The third-party code is not shipped: src/fetch_third_party.sh clones it (pinned commits) into ext/ (--repo names another clone). It is imported as is; only
CUDA device selection and logging-only imports are adapted at run time.

Round 8 (design8A.md): (a) --size 100/200 scores the KP models of that size on the first 40 instances of NHDE's shipped
KP100/KP200 test sets with exact fronts (data/kp/kp{size}_fronts.json; capacity 25); (b) every answer is snapped to the
exact Pareto value it stands for when within --snap (1e-4; kp_learn.snap): both methods report float32 objective values
and round 7 compared them with the float64 fronts at 1e-9, so most exactly-found Pareto values counted as misses;
(c) every raw answer is stored (key 'answers'), and the snapping counts (key 'snap').
  python pub_eval.py nhde --problem kp --size 200 --out pub8_nhde_kp200.json --device cuda:0"""
import argparse, json, os, sys, time, types, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "kp"))
DATA = os.path.join(HERE, "..", "..", "data")
from kp_learn import metrics, extreme, envelope_max, snap
from repo_paths import EXT   # ext/ or $PAPER_EXT: the clones made by src/fetch_third_party.sh (kp_learn has put src/ on sys.path)


def load_instances(problem, inst, size=50):
    if problem == "kp":
        D = json.load(open(os.path.join(DATA, "kp", f"kp{size}_fronts.json")))[:inst]
        return [np.array(h["X"]) for h in D], [[tuple(x) for x in h["pareto"]] for h in D], [np.array(h["supported"], bool) for h in D]
    D = json.load(open(os.path.join(DATA, "tsp", "tsp13_fronts.json")))[:inst]
    return [np.array(h["X"]) for h in D], [[(-x, -y) for x, y in h["pareto"]] for h in D], [np.array(h["supported"], bool) for h in D]


def objectives(problem, X, answers):
    """answers -> maximisation-form objective pairs (KP values; TSP negated lengths)."""
    return [tuple(map(float, a)) for a in answers]


def stub(name, **attrs):
    import importlib.machinery
    m = types.ModuleType(name); m.__dict__.update(attrs); m.__spec__ = importlib.machinery.ModuleSpec(name, None); sys.modules[name] = m; return m


def set_device(dev):
    """The third-party code calls .cuda() and builds tensors through TORCH_OBJECTS; route both to 'dev'."""
    if dev == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""      # EMNH's TORCH_OBJECTS.py picks CUDA whenever a GPU is visible
        torch.Tensor.cuda = lambda self, *a, **k: self
    else:
        torch.cuda.set_device(torch.device(dev))


# ------------------------------------------------------------------------------------------------------------ EMNH
def emnh(a):
    set_device(a.device); use_cuda = a.device != "cpu"
    sub = "KP" if a.problem == "kp" else "TSP"; d = os.path.join(os.path.abspath(a.repo), sub)
    for nm in ["tensorboard_logger", "hvwfg"]: stub(nm, Logger=object, wfg=None)
    for nm in ["IPython", "IPython.core"]:
        if nm not in sys.modules: stub(nm)
    stub("IPython.core.debugger", set_trace=lambda *x, **k: None)
    hp = stub("HYPER_PARAMS"); exec(open(os.path.join(d, "HYPER_PARAMS.py")).read(), hp.__dict__)
    hp.USE_CUDA = use_cuda; hp.CUDA_DEVICE_NUM = (torch.device(a.device).index or 0) if use_cuda else 0; hp.MODE = 0; hp.N_WEIGHT = a.n_weight
    X0, fronts, sups = load_instances(a.problem, a.inst, a.size); n = X0[0].shape[0]
    if a.problem == "tsp": hp.TSP_SIZE = n          # their env reads the size from HYPER_PARAMS
    else: hp.PROBLEM_SIZE = n                     # round 8: their KP fine-tuning reads the size from HYPER_PARAMS
    os.chdir(d); sys.path[:0] = [d]
    src = open(os.path.join(d, "run.py")).read()
    g = {"__name__": "emnh"}; exec(compile(src[:src.index("# Meta Model")], "emnh_run.py", "exec"), g)
    actor, Meta = g["actor"], g["Meta"]
    L = g["KNAPSACK_DATA_LOADER__RANDOM"] if a.problem == "kp" else g["TSP_DATA_LOADER__RANDOM"]
    msize = n if a.problem == "kp" else a.model_size
    ck = torch.load(os.path.join(d, f"result/size{msize}/checkpoint-{g['TOTAL_EPOCH']}.pt"), map_location=a.device)
    actor.load_state_dict(ck["model_state_dict"]); meta = Meta(actor, g["actor_plk"])
    import builtins; _p = builtins.print; builtins.print = lambda *x, **k: _p(*x, **k) if k.get("file") is not None else None
    from copy import deepcopy
    k, TB, nw, LV = g["FINETUNE_STEP"], g["TRAIN_BATCH_SIZE"], a.n_weight, a.levels
    mk = (lambda: L(num_sample=TB * k, num_items=n, batch_size=TB)) if a.problem == "kp" else (lambda: L(num_sample=TB * k, num_nodes=n, batch_size=TB))
    t0 = time.time()
    models = [[deepcopy(actor.state_dict())]]                       # their MODE 2: hierarchical dichotomy fine-tuning
    for j in range(1, LV + 1):
        loader = mk(); lev = []
        for i in range(2 ** j):
            w = torch.tensor([i / 2 ** j + 0.5 / 2 ** j, 1 - i / 2 ** j - 0.5 / 2 ** j])
            actor.load_state_dict(models[j - 1][i // 2]); lev.append(deepcopy(meta.finetune(weight=w, finetune_loader=loader, model=actor).state_dict()))
        models.append(lev); _p(f"level {j} done, {time.time() - t0:.0f}s", flush=True)
    Xt = torch.tensor(np.stack(X0), dtype=torch.float32, device=a.device)
    sel = [[] for _ in X0]; arch = [[] for _ in X0]
    for i in range(nw):
        w = torch.tensor([i / (nw - 1), 1 - i / (nw - 1)])
        actor.load_state_dict(models[LV][min(i * 2 ** LV // (nw - 1), 2 ** LV - 1)])
        fm = meta.finetune(weight=w, finetune_loader=mk(), model=actor); fm.eval()
        with torch.no_grad():
            env = g["GROUP_ENVIRONMENT"](Xt); B = Xt.shape[0]
            st, reward, done = env.reset(group_size=n)
            fm.reset(st)
            st, reward, done = env.step(torch.arange(n, device=Xt.device)[None, :].expand(B, n))
            while not done:
                if a.problem == "kp":
                    act = fm.get_action_probabilities(st).argmax(dim=2).clone(); act[st.finished] = n
                else:
                    fm.update(st); act = fm.get_action_probabilities().argmax(dim=2)
                st, reward, done = env.step(act)
            R = reward.double().cpu()                                  # KP: values (max); TSP: negative lengths
            wv = w.double().cpu()
            agg = (wv * R).sum(-1)                                   # weighted sum (AGG = 1 in both), maximised
            idx = agg.argmax(1)
        for b in range(B):
            sel[b].append(tuple(R[b, idx[b]].tolist())); arch[b] += [tuple(x) for x in R[b].tolist()]
        if i % 10 == 0: _p(f"weight {i}/{nw}, {time.time() - t0:.0f}s", flush=True)
    builtins.print = _p
    finish(a, fronts, sups, dict(sel=sel, arch=arch), time.time() - t0, "EMNH")


# ------------------------------------------------------------------------------------------------------------ NHDE-P
def nhde(a):
    set_device(a.device); use_cuda = a.device != "cpu"
    X0, fronts, sups = load_instances(a.problem, a.inst, a.size); n = X0[0].shape[0]
    d = os.path.join(os.path.abspath(a.repo), "NHDE-P", "MOKP" if a.problem == "kp" else "MOTSP", "POMO")
    script = os.path.join(d, f"test_mokp_n{n}.py" if a.problem == "kp" else "test_motsp_n20.py")
    src = open(script).read().replace("\r", ""); block = src[src.index("env_params = {"):src.index("logger_params")]
    gg = dict(torch=torch, USE_CUDA=use_cuda, CUDA_DEVICE_NUM=(torch.device(a.device).index or 0) if use_cuda else 0); exec(block, gg)
    env_params, model_params, tester_params = gg["env_params"], gg["model_params"], gg["tester_params"]
    env_params["problem_size"] = env_params["pomo_size"] = n
    if "node_size" in model_params: model_params["node_size"] = n
    tester_params.update(use_cuda=use_cuda, test_episodes=len(X0), test_batch_size=len(X0), aug_batch_size=len(X0))
    if use_cuda: tester_params["cuda_device_num"] = gg["CUDA_DEVICE_NUM"]
    cwd = os.getcwd(); os.chdir(d); sys.path[:0] = [d, os.path.dirname(d), os.path.dirname(os.path.dirname(d))]
    if a.problem == "kp": from MOKPTester import KPTester as Tester
    else: from MOTSPTester import TSPTester as Tester
    t0 = time.time()
    tester = Tester(env_params=env_params, model_params=model_params, tester_params=tester_params)
    pref = torch.zeros(a.n_sols, 2)
    for i in range(a.n_sols): pref[i, 0] = 1 - i / (a.n_sols - 1); pref[i, 1] = i / (a.n_sols - 1)
    torch.manual_seed(0); pref = pref[torch.randperm(a.n_sols)]
    import builtins; _p = builtins.print; builtins.print = lambda *x, **k: _p(*x, **k) if k.get("file") is not None else None
    sols = tester.run(torch.tensor(np.stack(X0), dtype=torch.float32), pref, episode=0)
    builtins.print = _p; os.chdir(cwd)
    sols = sols.detach().double().cpu().numpy()
    sel = []
    for b in range(len(X0)):
        S = sols[b]
        S = S if a.problem == "kp" else -S                           # KP archive holds values; TSP lengths -> negate
        sel.append([tuple(x) for x in S if np.all(np.isfinite(x))])
    finish(a, fronts, sups, dict(sel=sel), time.time() - t0, "NHDE-P")


def finish(a, fronts, sups, views, secs, method):
    """Round 8: snap every raw answer (kp_learn.snap), then take the Pareto envelope for 'arch' views."""
    rows = []; answers = {}; snapst = {}
    for b, (par, sup) in enumerate(zip(fronts, sups)):
        ext = extreme(np.array([(-x, -y) for x, y in par]))
        row = dict(i=b, oracle_ws=metrics(par, sup, [p for p, s in zip(par, sup) if s]),
                   oracle_ext=metrics(par, sup, [p for p, e in zip(par, ext) if e]))
        for v, ans in views.items():
            raw = [tuple(map(float, x)) for x in ans[b]]
            if v == "arch": raw = envelope_max(raw)        # envelope first (float32 noise cannot change it), then snap
            got, st = snap(par, raw, a.snap) if a.snap > 0 else (raw, [0, 0, 0, len(raw)])
            if v == "arch": got = envelope_max(got)
            row[f"{method}_{v}"] = metrics(par, sup, got)
            answers.setdefault(v, []).append(raw); snapst[v] = [x + y for x, y in zip(snapst.get(v, [0, 0, 0, 0]), st)]
        rows.append(row)
    for v, t in snapst.items(): print(f"{method}_{v} answers: exact {t[0]}, snapped {t[1]}, near-but-not-snapped {t[2]}, of {t[3]}", flush=True)
    summ = {}
    for k in [k for k in rows[0] if isinstance(rows[0][k], dict)]:
        nn_ = sum(r[k]["n"] for r in rows); nu_ = sum(r[k]["n_uns"] for r in rows)
        summ[k] = dict(sup_recall=sum(r[k]["hit_sup"] for r in rows) / max(nn_ - nu_, 1), uns_recall=sum(r[k]["hit_uns"] for r in rows) / max(nu_, 1),
                       **{mm: (float(np.sum([r[k][mm] for r in rows])) if mm.endswith("_fail") else float(np.mean([r[k][mm] for r in rows])))
                          for mm in rows[0][k] if mm not in ("n", "n_uns", "hit_sup", "hit_uns")})
        v = summ[k]
        print(f"{k:16s} uns {v['uns_recall']:.3f} hv {v['hv_ratio']:.3f} r1 anc max {v['r1_anc_max']:.3f} r2 anc max {v['r2_anc_max']:.3f} fails {v['r1_fail']:.0f}/{v['r2_fail']:.0f}", flush=True)
    json.dump(dict(rows=rows, summary=summ, secs=secs, args=vars(a), snap=snapst, answers=answers), open(a.out, "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("emnh", "nhde"):
        q = sp.add_parser(nm); q.add_argument("--repo", default=os.path.join(EXT, nm.upper()), help="the solver's clone (default: ext/EMNH, ext/NHDE)"); q.add_argument("--problem", choices=["kp", "tsp"], required=True)
        q.add_argument("--inst", type=int, default=40); q.add_argument("--device", default="cpu"); q.add_argument("--threads", type=int, default=2)
        q.add_argument("--out", required=True)
        q.add_argument("--size", type=int, default=50, choices=[50, 100, 200], help="round 8: KP size (kp only)")
        q.add_argument("--snap", type=float, default=1e-4, help="round 8: snap tolerance (0 = round-7 scoring)")
        if nm == "emnh":
            q.add_argument("--n_weight", type=int, default=101); q.add_argument("--levels", type=int, default=6); q.add_argument("--model_size", type=int, default=20)
        else:
            q.add_argument("--n_sols", type=int, default=40)   # NHDE-P test default (main(n_sols=40))
    a = ap.parse_args(); torch.set_num_threads(a.threads); a.out = os.path.abspath(a.out)
    dict(emnh=emnh, nhde=nhde)[a.cmd](a)
