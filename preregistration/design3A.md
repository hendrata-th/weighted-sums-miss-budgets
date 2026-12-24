# Paper A, round 3 (design3A.md): bigger training hosts, a knapsack length check, and a published model retrained with budgets

This is round 3 of the Paper A scaled run.
- Round 1 was `design1A.md`: 5 seeds, 4 training modes, the graph problem with two detectors, knapsack, and the K_N transfer.
- Round 2 was `design2A.md`: anchored scoring, the knapsack modes `tchI` and `penX`, 256-label graph policies, and a 5× long run. Its results came back on 3 Dec 2026.

This folder is self-contained. It holds every script, the test sets, the published PMOCO checkpoint, and all the definitions below. It does not need the round-1 or round-2 folders.

## How to run
[removed: workflow note]

### Step 0. Set up and smoke-test (about 1 minute, CPU)
1. Unzip `design3A.zip` into a new folder, for example `.../scaled-run-3A/`.
2. `cd scaled-run-3A && chmod +x run_all3.sh`. The zip drops the executable bit; `bash run_all3.sh` also works.
3. Use the same Python environment as rounds 1 and 2. It needs torch, numpy and numba (`python3 -m pip install torch numpy numba`).
4. Run `SMOKE=1 P=4 ./run_all3.sh`.
   - It must end with `done ...: results/summary3.txt and results3A_*.tar.gz`.
   - Then delete its outputs: `rm -rf ckpt results logs results3A_*.tar.gz graph/smoke.json`.
   - The script skips checkpoints that already exist, so a smoke checkpoint left behind would be reused by the real run.

### Step 1. The full run
```
DEVICES="<gpu list>" P=12 nohup ./run_all3.sh > run3A.log 2>&1 &
```
- **DEVICES** is a space-separated list; jobs are assigned to the devices round-robin. Use whatever GPUs are free; more GPUs simply finish sooner. `P` is the number of jobs running at once.
- **Training jobs: 90**, each saving several checkpoints along the way.
  - 40 graph jobs: three training-host arms (below) × 5 seeds, 12,000 steps each.
  - 30 knapsack jobs: 6 modes × 5 seeds, 15,000 steps each.
  - 20 PMOCO fine-tuning jobs: 4 modes × 5 seeds, 15,000 steps each.
- **Evaluation.** Every checkpoint is then scored: the graph ones on the 48 exact test hosts and on K_N for N = 20 to 200, the knapsack ones on the 60 exact test instances, and the PMOCO ones on 40 exact KP50 instances.
- **Expected time.** We have not timed this on GPU.
  - The graph jobs (hosts up to N = 48, against N ≤ 14 before) and the PMOCO jobs (a 1.3M-parameter model, 64 × 50 rollouts per step) are the long poles. Our guess is 3 to 8 hours in all on 3 GPUs at P = 12. More free GPUs in `DEVICES` shorten it.
  - It is safe to re-run after an interruption: finished checkpoints are skipped.
  - The three parts can also run separately (for example on different machines), with `GRAPH=0`, `KP=0` or `PMOCO=0` switching parts off. Each part writes its own result files.
- [removed: workflow note] Keep `ckpt/`; it is not in the tarball.

## Why round 3: what round 2 found
- **Knapsack.** With the two exact endpoints added ("anchored"), the budget-type policies beat the exact λ-sweep per condition on all 5 seeds in both directions; ws never does.
  - `tchI` (Tchebycheff with the ideal point as reference) raised per-condition unsupported recall from 12% to 37%. So Tchebycheff behaves like a budget method when its reference is the ideal point.
  - `penX` did not remove the endpoint misses; exact anchoring does. Both `tch` and `penX` are dropped here.
- **Graph, 48 small test hosts.** ws's per-condition recall stays at 9 to 13% at every length and label count; the budget-type modes reach 45 to 57%.
- **K_N transfer.**
  - 256 labels take the policies well below the old 16-label floor up to N = 80.
  - At N = 120 to 200, transfer is the limit: 25 of 40 budget-type policies beat the exact λ-sweep at N = 200.
  - 5× longer training made large-N transfer worse. Our reading (a hypothesis) is that the policy specialises to its N ≤ 14 training hosts. Two inputs are also out of range on K_N: the size input N/32 (trained on 0.25 to 0.44, while N = 200 gives 6.25) and the density deg/(N − 1) (trained up to 0.85, K_N has 1).
- **Knapsack, long run.** 5× training thinned every archive (about 10 points less unsupported recall). The knapsack trainer has no entropy bonus, so entropy collapse is a candidate cause. It was untested, because nothing logged entropy.
- **Reviewer gap.** Our own problem and our own knapsack model are not enough. A published neural multi-objective solver, retrained with budget conditioning on its own benchmark, is the strongest single addition.

## What is new in round 3
1. **Graph: bigger training hosts** (`graph/train3.py`). All graph policies have 256 labels and use f = k. The training host size N is drawn log-uniformly on 8 to 48 at every step, so each doubling of N gets equal weight (about 31% of steps still have N ≤ 14). Three arms:
   - `big`: as before otherwise (p uniform on [0.3, 0.85]). Modes ws, tch, bud, pen.
   - `bigNF`: as `big`, but the size input N/32 is set to 0 (`--nofeatN`). The rest of the network does not see N. Modes bud, pen.
   - `bigD`: as `big`, but p is uniform on [0.3, 1.0] (`--pmax 1.0`), so near-complete hosts appear in training. Modes bud, pen. For this arm, K_N with N ≤ 48 is close to the training distribution; only N ≥ 80 counts as transfer.
2. **Graph: checkpoints along training.** Each job saves at steps 2,000, 4,000, 8,000 and 12,000. Step 4,000 is the old default length. Every checkpoint is scored, which gives a length curve.
3. **Graph: diagnostics, logged every 100 steps.**
   - `ent`: the policy's mean entropy per vertex divided by log K (1 = uniform over labels).
   - `distinct`: the fraction of distinct (Susp, PC) outcomes among a host's 32 samples.
4. **Graph: a validation score that needs no exact front.** At each checkpoint the policy is sampled on 16 fixed held-out G(N, p) hosts, 8 at N = 48 and 8 at N = 96 (p uniform on [0.3, 0.85], generator seed 777, independent of training), with 21 conditions × 32 samples. On the Pareto envelope of all samples:
   - `val_dm_N<N>` is the mean, over 41 evenly spaced damage targets φ in [0, 1], of the best Susp/Susp_max with PC/C(N,2) ≤ φ;
   - `val_st_N<N>` is the same with the roles swapped;
   - a target nothing meets scores 1. Lower is better.
   - The question is whether this tracks K_N transfer. If it does, it can pick the training length without any exact front.
5. **Knapsack: a length curve and an entropy arm** (`kp/kp_learn.py`, new flags `--ent` and `--ckpt_at`).
   - Modes ws, tchI, bud and pen, plus `budE` and `penE`: bud and pen with an entropy bonus of 0.01 per item, matching the graph trainer. Rounds 1 and 2 used no entropy bonus on knapsack.
   - Checkpoints at steps 1,500, 3,000 (the old default), 6,000 and 15,000 (the old LONG).
   - The same `ent` and `distinct` diagnostics. For knapsack, `ent` is the entropy of each item choice divided by log(number of items that fit), averaged over decisions.
6. **Published model: PMOCO retrained with budget conditioning** (`pmoco/pmoco_budget.py`).
   - The model is PMOCO (Lin et al., ICLR 2022; github.com/Xi-L/PMOCO, commit 8e734c8, MIT licence in `pmoco/PMOCO_LICENSE`). It is a POMO-style attention model whose decoder weights come from a hypernetwork of a 2-dimensional preference input.
   - It runs on its own bi-objective knapsack benchmark: 50 items, weight and both values uniform on [0, 1], capacity 12.5.
   - Every run starts from the official pretrained KP50 checkpoint (`pmoco/pmoco_kp50_pretrained.pt`, 200 epochs of their training). It is then fine-tuned for 15,000 steps (batch 64, 50 sampled rollouts per instance, Adam learning rate 10⁻⁴, about 5% of the original training) under one of four conditionings:
     - `tch` (the control): PMOCO's own objective, maximise min_i pref_i·z_i with pref drawn as in their code. Its reference point is the origin, far below the front: the same situation as our old knapsack `tch`.
     - `tchI`: Tchebycheff to the ideal point, as our knapsack `tchI`. The hypernetwork input is (c, 1 − c).
     - `bud`: maximise z1 subject to z2 ≥ c·U2, with U2 the LP bound. An infeasible rollout scores −1 − 10·(violation). The hypernetwork input is (c, 1 − c).
     - `pen`: bud with the adaptive clamped penalty, as on our knapsack.
   - The one training change, applied to every mode including the control: the advantage (reward minus the mean over the 50 rollouts) is also divided by its standard deviation, because the budget reward jumps at the feasibility boundary.
   - Checkpoints at 5,000 and 15,000 steps.
   - **Evaluation.**
     - 40 fixed instances (generator seed 4242) with exact fronts (`pmoco/kp50_fronts.json`, from `kp_exact.py`). They average 46 Pareto points each, 78% of them unsupported.
     - 101 conditions, as PMOCO's default.
     - Three views: `greedy` is PMOCO's own test protocol, one argmax answer per condition. `sel` is the best of 50 sampled rollouts per condition, by the mode's own rule. `arch` is the Pareto envelope of everything.
     - The published model is scored too, as `orig`. On 8 of these instances our check gave it 5% unsupported recall (greedy) and anchored worst regret of 24% / 24%, against 17% / 20% for the exact λ-sweep. That matches our November pilot.

## Files
| File | What it does |
| --- | --- |
| `design3A.md` | This file. |
| `run_all3.sh` | Trains every missing job, scores every checkpoint, then summarises and tars. |
| `summarise3.py` | Prints the tables in `results/summary3.txt`. It also reads the diagnostics and validation values from the checkpoints into `results/diag3.json`. |
| `graph/train3.py` | Round-3 graph trainer: host-size curriculum, `--nofeatN`, `--pmax`, checkpoints, diagnostics, validation. |
| `graph/train.py` | The round-1/2 trainer; `train3.py` imports its host generator. |
| `graph/model.py` | The graph attacker network. Round 3 adds the `sizefeat` switch and `build(args)`, which rebuilds a network from a checkpoint. |
| `graph/tenv.py` | Exact, batched Susp and PC of an attack; the detector table f; the normalising Susp. |
| `graph/objectives.py` | The four graph conditioning modes as value functions. |
| `graph/evaluate.py`, `graph/evaluate2.py`, `graph/common.py` | Sampling the policies on the 48 test hosts, and the scores. |
| `graph/testset.json` | The 48 test hosts: adjacency matrices and exact Pareto fronts with supported flags. |
| `graph/kn_dp.py` | Exact front on K_N for f = k, by dynamic programming over block sizes. |
| `graph/kn_transfer.py` | Runs graph policies on K_N and scores them against `kn_dp`. It now takes `--device`. |
| `kp/kp_learn.py` | Knapsack instances, policy, training and evaluation. Round 3 adds `--ent`, `--ckpt_at` and the diagnostics. |
| `kp/kp_exact.py` | Exact bi-objective knapsack front by dynamic programming (numba). |
| `pmoco/pmoco_budget.py` | PMOCO fine-tuning (`train`), exact test fronts (`fronts`, already run) and scoring (`eval`). |
| `pmoco/MOKPModel.py` | PMOCO's knapsack model, unmodified from their repository. |
| `pmoco/pmoco_kp50_pretrained.pt` | PMOCO's official pretrained KP50 checkpoint (`saved_kp50_model/checkpoint_mokp-200.pt`). |
| `pmoco/kp50_fronts.json` | The 40 PMOCO test instances with exact fronts and supported flags. |
| `pmoco/kp_exact.py`, `pmoco/PMOCO_LICENSE` | Exact front DP (copy), and PMOCO's MIT licence. |

## Definitions (and where they live in the code)
- **Attack (graph).** Each vertex gets one of K = 256 block labels. Host edges between different labels are red (attacked); the other host edges stay blue.
- **PC.** The number of vertex pairs still connected in the blue graph, normalised by C(N,2). Connectivity is the true one: a label class may split into several blue components. Code: `tenv.susp_pc`.
- **Susp.** The sum, over all unordered vertex pairs {u, v}, of f(k), where k is the pair's red codegree (number of common red neighbours). Round 3 uses f(k) = k only. Susp is normalised by its value when every host edge is red (`tenv.ref_susp`). Both objectives are minimised: low Susp is stealthy, low PC is damaging.
- **Training hosts (graph).** Fresh G(N, p) graphs every step. N is log-uniform on 8 to 48 (`train3.draw_N`). p is uniform on [0.3, 0.85], or [0.3, 1.0] in arm `bigD`.
- **Test hosts (graph).** 48 G(N, p) graphs: N in {10, 11, 12, 13} × p in {0.5, 0.75}, 6 of each, with exact fronts from enumerating vertex partitions (`testset.json`).
- **Graph modes.** Each has a condition c, uniform on [0, 1]. Code: `objectives.value`.
  - `ws`: weighted sum μ·Susp + (1 − μ)·PC, with μ = sigmoid((2c − 1)·7).
  - `tch`: augmented Tchebycheff to the utopia (0, 0), which is the front's own ideal point, with the same μ.
  - `bud`: minimise Susp subject to PC ≤ c. An infeasible sample scores below every feasible one.
  - `pen`: Susp + ν·max(0, PC − c), with one price ν per budget bin (20 bins). After each step, ν × 1.10 if fewer than 95% of the bin's best samples are feasible, else ν × 0.97, clamped to [0.1, 10⁴]. The clamp matters: a signed price would make this a weighted sum, which reaches only the convex hull.
- **Graph model.** A message-passing GNN: 5 layers, width 96. Its inputs per vertex:
  - degree / (N − 1);
  - degree / mean degree;
  - N/32 (set to 0 in arm `bigNF`);
  - 8 random features, which break the symmetry between labels.
  - The condition c enters by FiLM in every layer. Output: logits over the K labels per vertex. Code: `model.Attacker`.
- **Graph training.** REINFORCE. Each step uses 32 hosts × 32 samples, with the advantage standardised within each host. Entropy bonus 0.01, Adam with learning rate 3·10⁻⁴, gradient clip 1.0, 12,000 steps.
- **Knapsack instances (our benchmark).** As in Charkhgard et al. (2025): c1, c2 ~ U{1, …, 100}, w = c1 + 10, W ~ U[0.25, 0.5]·Σw, n uniform on 25 to 50. Both objectives are maximised. Evaluation uses 10 fixed instances per n in {25, 30, …, 50} (generator seed 12345), with exact fronts from `kp_exact.py`.
- **Knapsack modes** (z_i normalised by Σc_i unless stated). Code: `kp_learn.reward`.
  - `ws`: c·z1 + (1 − c)·z2.
  - `bud`: maximise z1 subject to z2 ≥ c·U2, where U2 is the LP bound on z2. Infeasible scores −1 − 10·(violation).
  - `pen`: z1 − ν·(violation), with the same adaptive ν as on the graph.
  - `tchI`: −max(c·(1 − z1/U1), (1 − c)·(1 − z2/U2)) + 10⁻³·(z1/U1 + z2/U2), with U1 and U2 the LP bounds.
  - `budE`, `penE`: bud and pen with the entropy bonus.
- **Knapsack model and training.** A transformer encoder (3 layers, width 64, 4 heads) with FiLM conditioning, and a pointer decoder with a capacity mask, so every rollout is feasible and maximal. REINFORCE with a shared per-instance baseline, 16 instances × 32 samples per step, learning rate 3·10⁻⁴, 15,000 steps.
- **K_N exact front (f = k).** A vertex in a block of size s has red degree N − s, so Susp = Σ over blocks of s·C(N − s, 2) and PC = Σ C(s, 2). Both are sums over blocks, so the front is an unbounded-knapsack DP over (vertices used, PC), in O(N⁴). Code: `kn_dp.kn_best_dp`; `kn_dp.classify` gives the exact supported and extreme flags.
- **Evaluation sampling.**
  - Graph: 79 conditions × 128 samples per host.
  - Our knapsack: 41 × 64.
  - K_N: 41 × 64, or 41 × 32 when N > 100.
  - PMOCO: 101 conditions × (1 greedy + 50 sampled).
  - Each method is scored on its best sample per condition ("sel") and on the Pareto envelope of all its samples ("arch").
- **Per-budget regret.** At every exact Pareto breakpoint, the method gets that point's budget and is compared with the optimum.
  - Graph and K_N:
    - stealth budget (Susp ≤ b): extra PC, in units of C(N,2);
    - damage target (PC ≤ φ): extra Susp, in units of max Susp;
    - an infeasible budget is charged the trivial endpoint (all blue, or every edge red).
  - Knapsack (ours and PMOCO's):
    - r1 (z2 ≥ b): lost z1;
    - r2 (z1 ≥ b): lost z2;
    - both in units of the front's range;
    - an infeasible budget is charged 100%.
  - `*_max` is the worst over breakpoints, per instance, then averaged over instances. On K_N there is one instance.
  - **Anchored** (`*_anc_*`): the front's two lexicographic endpoints (two single-objective solves) are added to every method's answers before scoring. We use anchored knapsack numbers as the headline from now on.
  - `*_fail`: budgets with no feasible answer, summed over instances.
- **The oracle.** `oracle_ws` is the exact set of supported points: the best any weighted-sum sweep can do, learned or exact. "Beat" counts the seeds whose worst regret is below the oracle's. On K_N, beating means both directions at once.

## Settings (environment variables)
| Variable | Default | Meaning |
|---|---|---|
| `DEVICES` | `$DEVICE`, else `cpu` | Space-separated device list; jobs are assigned round-robin. |
| `P` | 4 | Parallel jobs. |
| `SEEDS` | `0 1 2 3 4` | Seeds. |
| `GRAPH`, `KP`, `PMOCO` | 1 | Set one to `0` to skip that part (training and evaluation). |
| `STEPS_G`, `CK_G` | 12000, `2000,4000,8000` | Graph training length and extra checkpoint steps. |
| `NMAX` | 48 | Largest training host. |
| `STEPS_K`, `CK_K` | 15000, `1500,3000,6000` | Knapsack length and checkpoints. |
| `MODES_KP`, `MODES_KPE` | `ws tchI bud pen`, `bud pen` | Knapsack modes without and with the entropy bonus. |
| `STEPS_P`, `CK_P`, `MODES_PM` | 15000, `5000`, `tch tchI bud pen` | PMOCO fine-tuning length, checkpoints, modes. |
| `SMOKE` | 0 | `1` gives a tiny end-to-end check. |

## Outputs
- `ckpt/`: checkpoints. Each is named after its job plus `_t<step>`:
  - graph: `g3_<arm>_<mode>_s<seed>_t<step>.pt`;
  - knapsack: `k3_<mode>[E]_s<seed>_t<step>.pt`;
  - PMOCO: `p_<mode>_s<seed>_t<step>.pt`.
- `logs/`: training and evaluation logs.
- `results/`:
  - `ev_g3_t<step>.json` (48 test hosts);
  - `kn3_N<N>_t<step>.json` (K_N);
  - `ev_kp3_<n>.json`;
  - `ev_pmoco_<mode>_t<step>.json`;
  - `diag3.json` (diagnostics and validation per checkpoint);
  - `summary3.txt` (the tables);
  - `summary3_all.json`.
- `results3A_*.tar.gz`: the `results/` and `logs/` folders [removed: workflow note].

## What we are checking
1. **Bigger hosts and K_N transfer.** Do policies trained on N ≤ 48 beat the exact λ-sweep on K_N in both directions for all 5 seeds up to N = 200? Look at the worst seed, not only the mean. Do they lose anything on the 48 small test hosts?
2. **Size input (`bigNF`) and density (`bigD`).** Does removing the size input, or showing near-complete hosts in training, make large-N transfer more robust than `big`?
3. **Length.** Across the checkpoints 2,000 to 12,000, does large-N transfer still get worse with longer training? Does the validation score (no exact fronts) move with it, so that it could choose the checkpoint?
4. **Knapsack entropy.** Do `ent` and `distinct` fall with training, and does the archive's unsupported recall fall with them? Does the entropy bonus (`budE`, `penE`) keep the archive at long training without hurting per-condition quality? Which length is best?
5. **PMOCO.**
   - After equal fine-tuning, do `bud`, `pen` and `tchI` raise PMOCO's per-condition unsupported recall and bring its anchored worst regret below the exact λ-sweep, while the `tch` control stays where the published model is?
   - Do the answers hold in PMOCO's own greedy protocol, not only with sampling?
