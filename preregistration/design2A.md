# Paper A, round 2 (design2A.md): fair scoring of failed budgets, two knapsack ablations, 256-label graph policies, long run

This is round 2 of the Paper A scaled run. Round 1 was `design1A.md`: 5 seeds, 4 training modes, the graph problem with two detectors, knapsack, and the K_N transfer. Its results came back on 2 Dec 2026.

This folder is self-contained. It holds every script, the test set, and all the definitions below. Round 1's folder is needed only for its checkpoints, which step 1 reuses.

## How to run
[removed: workflow note]

### Step 0. Set up and smoke-test (about 1 minute, CPU)
1. Unzip `design2A.zip` next to the round-1 folder, so that you have, for example, `.../scaled-run/` (round 1, with its `ckpt/`) and `.../scaled-run-2A/` (this folder).
2. `cd scaled-run-2A && chmod +x run_all2.sh`. The zip drops the executable bit; `bash run_all2.sh` also works.
3. Use the same Python environment as round 1. It needs torch, numpy and numba (`python3 -m pip install torch numpy numba`).
4. Run `SMOKE=1 P=4 ./run_all2.sh`.
   - It must end with `done: results/summary.txt and results2A_*.tar.gz`.
   - Then delete its outputs: `rm -rf ckpt results logs results2A_*.tar.gz graph/smoke.json`.
   - The script skips checkpoints that already exist, so a smoke checkpoint left behind would be reused by the real run.

### Step 1. Default-length run, reusing the round-1 checkpoints
```
ROUND1=../scaled-run/ckpt DEVICES="<gpu list>" P=12 nohup ./run_all2.sh > run2A.log 2>&1 &
```
- **ROUND1** points at round 1's `ckpt/` folder.
  - The script copies those 60 checkpoints into `./ckpt/` with `cp -n`, so it never overwrites anything.
  - The round-1 folder is not modified.
  - After the copy, the log line `reused 60 round-1 checkpoints` must appear.
  - If it shows 0, the path is wrong. Stop and fix it. Otherwise the run retrains the round-1 jobs from scratch: still valid, but slower, and not the same networks we analysed.
- **DEVICES** is a space-separated list. Training jobs are assigned to the devices round-robin. Use whatever GPUs are free; `DEVICES=cpu` also works.
- **New training jobs: 30.**
  - 20 graph jobs: f = k with 256 labels, 4 modes × 5 seeds.
  - 10 knapsack jobs: `tchI` and `penX`, × 5 seeds.
- **Evaluation.** All 90 checkpoints are then evaluated with the round-2 scoring, followed by the K_N transfer.
- **Expected time.** Round 1 (60 jobs) took 17 minutes on 3 GPUs. This step should take about 30 to 60 minutes.
- [removed: workflow note]

### Step 2. Long run (5× training), in a fresh copy
Start this as soon as step 1 has finished. [removed: workflow note]

1. Unzip `design2A.zip` again into a new folder, for example `scaled-run-2A-long/`.
2. Do step 0 there.
3. Run, **without ROUND1**:
```
LONG=1 DEVICES="<gpu list>" P=12 nohup ./run_all2.sh > run2A_long.log 2>&1 &
```
- All 90 jobs train from scratch, at 20,000 graph steps and 15,000 knapsack steps.
- At default length, the round-1 knapsack jobs took about 5 to 9 minutes each on GPU and the graph jobs about 2 minutes. Expect roughly 2 to 4 hours in all.
- It is safe to re-run after an interruption: finished checkpoints are skipped.
- [removed: workflow note]

Keep both `ckpt/` folders. They are not in the tarballs.

## Why round 2: what round 1 found
- **Graph.** The weighted-sum gap holds over 5 seeds with no seed overlap. ws finds 12% of unsupported points per condition; bud 45%, pen 50% and tch 44%.
- **K_N transfer.** pen's archive beats the exact λ-sweep's worst-case regret at every N up to 200, in both directions, for all 5 seeds.
  - The policies have only 16 block labels. With at most 16 blocks, the best possible worst regret at N = 200 is 5.8% (stealth budget) and 11.3% (damage target). We computed this exactly with a block-count-limited DP.
  - pen is already close to that floor on the damage side. Removing the cap is the next test.
- **Knapsack.** The worst regret in the budget direction (bud: maximise z1 subject to z2 ≥ b) is dominated by budgets at which a method finds no feasible answer at all.
  - The missed budget is almost always the single Pareto point with the largest z2. The best z2 found falls short of it by less than 1.3%.
  - Round 1 charged such a budget 100% regret. The graph scoring instead charges an infeasible budget the value of the trivial endpoint (all blue, or every edge red), so the two problems were scored differently.
  - With the two exact endpoints added, bud and pen have the lowest worst regret of all, about 8% against 17% for the exact λ-sweep. That was checked on one seed each, here.
- **tch.** It behaves like bud on the graph and like ws (per condition) on knapsack. Suspected cause: on knapsack its reference point ("take every item") lies far outside the front.

## What is new in round 2
1. **Scoring (all problems, all methods).** Three numbers are added for each budget direction. All round-1 numbers are still reported unchanged.
   - `*_fail`: the number of exact Pareto breakpoints whose budget gets no feasible answer, summed over instances.
   - `*_feas_max`: the worst regret over the feasible budgets only (per instance, then averaged).
   - `*_anc_mean` and `*_anc_max`: "anchored" regret. The front's two lexicographic endpoints (the two single-objective optima) are added to the method's answers before scoring. Every method and the oracle get the same two points.
   - On the graph and on K_N, anchoring changes almost nothing, because round 1 already charged infeasible budgets the trivial endpoint's value. On knapsack it replaces the 100% charge.
2. **Knapsack mode `tchI`.** Tchebycheff with a near-ideal reference point. The objectives are normalised by their own LP bounds U1 and U2, each at least the true single-objective optimum. The reward is −max(c·(1 − z1/U1), (1 − c)·(1 − z2/U2)) + 10⁻³·(z1/U1 + z2/U2). It tests whether tch's knapsack behaviour comes from its far reference point.
3. **Knapsack mode `penX`.** Exactly `pen`, except that training conditions are drawn from the arcsine law Beta(1/2, 1/2), as c = sin²(πu/2) with u uniform, instead of U[0, 1]. This puts more training mass near both ends of the budget range. It tests whether training alone can close the endpoint misses.
4. **Graph policies with 256 labels** (`--K 256`, f = k only, all 4 modes). These are the same network and the same training hosts with more output labels, so a policy can make up to 256 blocks. That removes the 16-label cap on K_N up to N = 200. They are evaluated on the 48 test hosts (`ev_linK.json`) and on K_N. Their names carry the label count, for example `penK256_s0`.
5. **Several GPUs.** `DEVICES` takes a list and assigns jobs round-robin.

## Files
| File | What it does |
| --- | --- |
| `design2A.md` | This file. |
| `run_all2.sh` | Copies the round-1 checkpoints (if `ROUND1` is set), trains the missing jobs, evaluates everything, runs the K_N transfer, then summarises and tars. |
| `summarise2.py` | Pools results across instances and prints the mean [min, max] over seeds, with the round-2 metrics. |
| `graph/train.py` | Trains a graph attacker (`--mode ws/tch/bud/pen --f lin/sq --K 16/256`). |
| `graph/model.py` | The graph attacker network. |
| `graph/tenv.py` | Exact, batched Susp and PC of an attack; the detector table f; the normalising Susp. |
| `graph/objectives.py` | The four graph conditioning modes as value functions. |
| `graph/evaluate.py`, `graph/evaluate2.py`, `graph/common.py` | Sampling the policies on the 48 test hosts, and the scores (recall, hypervolume, per-budget regret, round-2 additions). |
| `graph/testset.json` | The 48 test hosts: adjacency matrices and exact Pareto fronts with supported flags. |
| `graph/kn_dp.py` | Exact front on K_N for f = k, by dynamic programming over block sizes. |
| `graph/kn_transfer.py` | Runs every f = k graph policy (16 and 256 labels) on K_N, N = 20 to 200, and scores it against `kn_dp`. |
| `kp/kp_learn.py` | Knapsack instances, policy, training (`train`, six modes) and evaluation (`eval`, with round-2 scores). |
| `kp/kp_exact.py` | Exact bi-objective knapsack front by dynamic programming (numba). |

## Definitions (and where they live in the code)
- **Attack (graph).** Each vertex gets one of K block labels: K = 16 in round 1, and K = 256 for the new `K256` policies. Host edges between different labels are red (attacked); the other host edges stay blue.
- **PC.** The number of vertex pairs still connected in the blue graph, normalised by C(N,2). Connectivity is the true one: a label class may split into several blue components. Code: `tenv.susp_pc`.
- **Susp.** The sum, over all unordered vertex pairs {u, v}, of f(k), where k is the pair's red codegree (number of common red neighbours). Code: `tenv.susp_pc`, with f from `tenv.ftab`.
  - `lin` is f(k) = k. `sq` is f(k) = k².
  - Susp is normalised by its value when every host edge is red (`tenv.ref_susp`).
  - Both objectives are minimised: low Susp is stealthy, low PC is damaging.
- **Training hosts (graph).** Fresh G(N, p) graphs every step: N uniform on 8 to 14, p uniform on [0.3, 0.85]. Code: `train.random_hosts`.
- **Test hosts (graph).** 48 G(N, p) graphs: N in {10, 11, 12, 13} × p in {0.5, 0.75}, 6 of each. Their exact fronts come from enumerating vertex partitions and are stored in `testset.json`.
- **Graph modes.** Each has a condition c, uniform on [0, 1]. Code: `objectives.value`.
  - `ws`: weighted sum μ·Susp + (1 − μ)·PC, with μ = sigmoid((2c − 1)·7).
  - `tch`: augmented Tchebycheff to the utopia (0, 0), which is the front's own ideal point, with the same μ.
  - `bud`: minimise Susp subject to PC ≤ c. An infeasible sample scores below every feasible one.
  - `pen`: Susp + ν·max(0, PC − c), with one price ν per budget bin (20 bins). After each step, ν × 1.10 if fewer than 95% of the bin's best samples are feasible, else ν × 0.97, clamped to [0.1, 10⁴]. The clamp matters: a signed price would make this a weighted sum, which reaches only the convex hull.
- **Graph model.** A message-passing GNN: 5 layers, width 96. Inputs are degree features plus 8 random features per vertex, which break the symmetry between labels. The condition c enters by FiLM in every layer. Output: logits over the K labels per vertex. Code: `model.Attacker`.
- **Graph training.** REINFORCE. Each step uses 32 hosts × 32 samples, with the advantage standardised within each host. Entropy bonus 0.01, Adam with learning rate 3·10⁻⁴, gradient clip 1.0. Steps: 4,000, or 20,000 with LONG=1.
- **Knapsack instances.** As in Charkhgard et al. (2025): c1, c2 ~ U{1, …, 100}, w = c1 + 10, W ~ U[0.25, 0.5]·Σw, n uniform on 25 to 50. Both objectives are maximised. Evaluation uses 10 fixed instances per n in {25, 30, …, 50} (generator seed 12345), with exact fronts from `kp_exact.py`.
- **Knapsack modes** (z_i normalised by Σc_i unless stated). Code: `kp_learn.reward`.
  - `ws`: c·z1 + (1 − c)·z2.
  - `bud`: maximise z1 subject to z2 ≥ c·U2, where U2 is the LP bound on z2. Infeasible scores −1 − 10·(violation).
  - `pen`: z1 − ν·(violation), with the same adaptive ν as on the graph.
  - `tch`: augmented Tchebycheff to (1, 1) in Σc-normalised units.
  - `tchI` (new): see "What is new".
  - `penX` (new): see "What is new".
- **Knapsack model and training.** A transformer encoder (3 layers, width 64, 4 heads) with FiLM conditioning, and a pointer decoder with a capacity mask, so every rollout is feasible and maximal. REINFORCE with a shared per-instance baseline, 16 instances × 32 samples per step, learning rate 3·10⁻⁴. Steps: 3,000, or 15,000 with LONG=1.
- **K_N exact front (f = k).** A vertex in a block of size s has red degree N − s, so Susp = Σ over blocks of s·C(N − s, 2) and PC = Σ C(s, 2). Both are sums over blocks, so the front is an unbounded-knapsack DP over (vertices used, PC), in O(N⁴). Code: `kn_dp.kn_best_dp`; `kn_dp.classify` gives the exact supported and extreme flags.
- **Evaluation sampling.**
  - Graph: 79 conditions × 128 samples per host.
  - Knapsack: 41 × 64.
  - K_N: 41 × 64, or 41 × 32 when N > 100.
  - Each method is scored on its best sample per condition ("sel") and on the Pareto envelope of all its samples ("arch").
- **Per-budget regret.** At every exact Pareto breakpoint, the method gets that point's budget and is compared with the optimum.
  - Graph and K_N:
    - stealth budget (Susp ≤ b): extra PC, in units of C(N,2);
    - damage target (PC ≤ φ): extra Susp, in units of max Susp.
  - Knapsack:
    - r1 (z2 ≥ b): lost z1;
    - r2 (z1 ≥ b): lost z2;
    - both in units of the front's range.
  - `*_max` is the worst over breakpoints, per instance, then averaged over instances. On K_N there is one instance.

## Settings (environment variables)
| Variable | Default | Meaning |
|---|---|---|
| `ROUND1` | unset | Path to round 1's `ckpt/`. Set it in step 1 only. |
| `DEVICES` | `$DEVICE`, else `cpu` | Space-separated device list; jobs are assigned round-robin. |
| `P` | 4 | Parallel jobs. |
| `SEEDS` | `0 1 2 3 4` | Seeds. |
| `MODES` | `ws bud pen tch` | Graph modes, 16 labels, f = k and k² (the round-1 jobs). |
| `MODES_K` | `ws bud pen tch` | Graph modes with `BIGK` labels, f = k. |
| `BIGK` | 256 | Label count of the large-label graph policies. |
| `MODES_KP` | `ws bud pen tch tchI penX` | Knapsack modes. |
| `LONG` | 0 | `1` trains 5× longer. Use it in step 2 only. |
| `STEPS_G`, `STEPS_K` | 4000, 3000 | Override the training lengths directly. |
| `KN` | 1 | `0` skips the K_N transfer. `KNS="20 40"` restricts its sizes. |
| `SMOKE` | 0 | `1` gives a tiny end-to-end check. |

## Outputs
- `ckpt/`: checkpoints.
  - `g_<mode>_<f>_s<seed>.pt` (16 labels);
  - `g_<mode>_lin_K256_s<seed>.pt`;
  - `k_<mode>_s<seed>.pt`.
- `logs/`: training and evaluation logs.
- `results/`, per-instance scores:
  - `ev_lin.json`, `ev_sq.json` (16 labels);
  - `ev_linK.json` (256 labels);
  - `ev_kp_<n>.json`;
  - `kn_transfer_N<N>.json`.
- `results/summary.txt`: one line per method group, as the mean [min, max] over seeds.
  - The `oracle_ws` row is the exact set of supported points: the best any weighted-sum sweep can do.
  - In the K_N block, "beat k/5" counts the seeds whose worst regret is below the oracle's.
- `results2A_*.tar.gz`: the `results/` and `logs/` folders [removed: workflow note].

## What we are checking
1. **Knapsack, re-scored.** Under anchored scoring, do the budget-type modes (bud, pen) keep the lowest worst regret across all 5 seeds?
2. **penX.** Does denser training near the budget ends remove the endpoint failures without anchoring? Look at `r1_fail` and `r1_max`.
3. **tchI.** With a near-ideal reference point, does tch's per-condition unsupported recall on knapsack move from the ws level (about 12%) to the bud level (about 26%)?
4. **256 labels on K_N.** Without the 16-label cap, how close do the policies get to the exact front at N = 200? Does pen still beat the λ-sweep on every seed? And do the 256-label policies lose anything on the 48 small test hosts?
5. **Long training (step 2).** Does 5× training change any of the above?
