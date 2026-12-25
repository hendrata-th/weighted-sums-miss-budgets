# design4A: Paper A, round 4

7 Dec 2026. [removed: workflow note] Items 1-6 and 8 of the round-4 list that [removed: name] approved
on 7 Dec. Item 7 (a real network) waits for round 5. Everything below is unrefereed until the results are in.

## 0. What round 3 found, and what round 4 asks

Round 3 (design3A, run 5 Dec) found the following.

- Graph policies without the size input (bigNF) beat the exact lambda-sweep in both directions in 20/20
  (seed, checkpoint) pairs on K_N at every N up to 200. The arm with the size input (big) reached only 17/20 (bud) and
  11/20 (pen) at N = 200.
- On PMOCO, Tchebycheff to the ideal point (tchI) doubled unsupported recall and beat the sweep.
- Our budget and penalty losses did not work inside PMOCO in a 15k-step fine-tune: they produced many budget failures.
- Knapsack archives thinned with longer training (70 -> 57% unsupported recall). An entropy bonus of 0.01 did nothing.

Round 4 asks seven questions:

| item | question | runs |
|---|---|---|
| 1 | Does the budget loss work in PMOCO when trained from scratch, or with a long fine-tune? | 12 scratch + 6 long fine-tunes (GPU) |
| 2 | Head to head on PMOCO's own 40 KP50 instances: our knapsack model (trained on PMOCO's instance law) vs PMOCO tchI | 20 short runs (GPU) |
| 3 | Does the K_N result hold on large dense random hosts G(N, p), as Target 4 predicts? | 12 hosts, solver (CPU) + round-3 policies (GPU) |
| 4 | Two-block SBM hosts: weak and strong communities | 8 hosts, same pipeline |
| 5 | Every lambda-sweep oracle scored two ways: tie-counting (as before) and one answer per price | part of every evaluation |
| 6 | Is the size input the cause of the large-N failure? Clamp it at test time on the round-3 `big` checkpoints | evaluation only |
| 8 | Knapsack entropy retry at 0.1 and 0.3 | 20 short runs (GPU) |

## 1. How to run

```bash
unzip design4A.zip && cd scaled-run-4A
SMOKE=1 P=4 ./run_all4.sh            # 2-3 minutes on CPU; checks every code path (numbers are meaningless)
rm -rf ckpt results logs smoke_r3 results4A_*.tar.gz
R3=<project>/run3A DEVICES="<gpu list>" P=18 PCPU=8 \
  nohup ./run_all4.sh > run4A.log 2>&1 &
```

- `R3` is the round-3 run folder, the one that holds `ckpt/` and `results/`. The path above is the one in the round-3
  logs; change it if the folder moved.
  - Items 3, 4 and 6 need `R3/ckpt/g3_*_t{2000,4000,8000,12000}.pt`. Without them the script skips those items and
    says so.
  - If `R3/ckpt/p_tchI_s*_t15000.pt` and `R3/ckpt/k3_*` are there, they are re-scored next to the new models, so the
    comparisons are on identical instances.
  - `R3/results/kn3_*.json` and `ev_pmoco_*.json` supply the round-3 lines in the summary.
- `DEVICES`: the GPUs to use, assigned round-robin. `P`: concurrent GPU jobs. `PCPU`: concurrent CPU solver jobs, which
  run in the background during training.
- Each item can be switched off: `PM=0` (item 1), `H2H=0` (item 2), `BIG=0` (items 3-4), `CAP=0` (item 6),
  `ENT=0` (item 8).
- Re-running the script skips checkpoints and solver fronts that already exist, so a crash costs only the job that
  crashed.

**Time.** Estimates scale from the round-3 logs (PMOCO: 15k steps in about 30 min; knapsack: 15k steps in about 18 min).

| part | runs | each | total |
|---|---|---|---|
| Item 1, from scratch (160k steps) | 12 | about 5.3 h | 64 run-h |
| Item 1, long fine-tune (60k steps) | 6 | about 2 h | 12 run-h |
| Items 2 and 8 | 40 | about 20 min | 13 run-h |
| Solver | 20 hosts | measured 50 s at N = 50 and 7 min at N = 100; about 1 h at N = 200 (scales like N^3) | about 10 CPU-h |
| Evaluation | | | under 1 h |

With P = 18 everything trains at once, so the wall time is about 6 h if the GPUs keep up. With P = 12 it is about
7.5 h, because the long fine-tunes wait for the from-scratch runs. The solver needs about 1.5 h at PCPU = 8 (largest hosts
first, one BLAS thread each) and overlaps with training. To shorten the run, `STEPS_PS=100000` cuts the from-scratch runs to about 3.3 h, at the cost of
undertraining them (see the sanity gate in item 1).

[removed: workflow note] `results4A_<date>.tar.gz`. It holds `results/` and `logs/`, and `results/summary4.txt` is the
human-readable summary. Checkpoints are not in the tarball, and are not needed.

## 2. File map

```
scaled-run-4A/
  design4A.md            this file
  run_all4.sh            one command for the whole round (section 1)
  summarise4.py          writes results/summary4.txt: one section per item, each ending in its pre-stated prediction
                         and HELD / NOT HELD; also results/summary4_all.json, results/diag4.json
  graph/
    big_hosts.py         NEW (items 3-4): host specs, solver reference fronts, policy sampling, scoring (see docstring)
    stealthsolve.py      NEW copy of the framework solver (penalised sweep + constrained ILS), used by big_hosts solve
    kn_transfer.py       CHANGED: --size_cap (item 6; names get '-cap'), oracle_ext (item 5)
    model.py             CHANGED: net.size_cap (None = round-3 behaviour) clamps the size input N/32
    kn_dp.py             exact K_N fronts and classify(): supported / extreme flags of any finite front
    evaluate2.py         score(): recall, per-budget regret, anchored regret, failures (unchanged)
    train3.py, tenv.py, objectives.py, common.py, evaluate.py, testset.json   unchanged from round 3
  kp/
    kp_learn.py          CHANGED: --dist pmoco (item 2: PMOCO's instance law, n = 50, values/weights U[0,1],
                         capacity 12.5), evalpm (item 2: PMOCO's 40 instances and protocol), extreme(), oracle_ext,
                         entropy values other than 0.01 are named E<value> (item 8)
    kp_exact.py          unchanged
  pmoco/
    pmoco_budget.py      CHANGED: --init scratch|pretrained, --name sc|ftL|ft (item 1), oracle_ext in eval
    MOKPModel.py, PMOCO_LICENSE, pmoco_kp50_pretrained.pt, kp50_fronts.json, kp_exact.py   unchanged (PMOCO, MIT)
```

Result files (in `results/`):

- `ev_pm4_{sc,ftL}_<mode>_t<step>.json`: item 1.
- `ev_pm4_ft3_tchI_t15000.json`: round-3 PMOCO tchI, re-scored.
- `ev_kpm_t<step>.json`: item 2.
- `big_hosts.json`, `big_ref_<id>.json`, `big_pol_t12000_<id>.json`, `big_scores.json`: items 3-4.
- `kn4cap_N<N>_t<step>.json`: item 6.
- `ev_kp4_<n>.json`: item 8, with the round-3 knapsack checkpoints re-scored.

## 3. Core definitions (as in rounds 1-3)

- **Front.** Bi-objective minimisation. On graphs a point is (PC, Susp): PC is the number of vertex pairs still
  connected in the blue graph, and Susp is the alarm count with f(k) = k. On the knapsack it is (z1, z2), maximised.
- **Supported / unsupported.** A Pareto point is *supported* if it minimises some weighted sum
  lambda * Susp + PC, with ties included (a point on a hull edge counts). *Extreme* means a strict vertex of the
  lower convex hull.
- **Per-budget regret.** For every Pareto point (pc, s) of the reference front, two quantities are computed.
  - *Stealth direction* (st, knapsack r1): take budget Susp <= s. The best PC the method found within that budget,
    minus pc, divided by C(N, 2).
  - *Damage direction* (dm, knapsack r2): take target PC <= pc. The best Susp found, minus s, divided by the maximum
    Susp.
  - "Worst" means the maximum over budgets. A budget with nothing found inside it is a *failure* and is charged the
    worst value.
- **Anchored.** The two lexicographic endpoints of the front are added to every method's answers (two
  single-objective solves). The knapsack and PMOCO tables use anchored worst regret.
- **sel / arch / greedy.**
  - *sel*: one answer per condition, the best of S samples by the method's own rule.
  - *arch*: the Pareto envelope of every sample.
  - *greedy*: PMOCO's own test protocol, argmax decoding with one answer per condition.
- **The two lambda-sweep oracles (item 5).**
  - *ws*: the tie-counting sweep. It returns every supported point of the reference front. This is the oracle of
    rounds 1-3 and the stated definition in the step-3 kit. It is the harder one to beat.
  - *ext*: one answer per price. It returns only the extreme points, which is what a practical sweep with a
    deterministic tie-break returns.
  - On K_N the two differ a lot: in the limit, ws gives 1/6 st and 7/36 dm, while ext gives about 1/2 and 1/4. On
    random hosts and on the knapsack, exact ties are rare and the two should almost coincide.
- **Beat.** A seed (or a (seed, checkpoint) pair) whose worst regret is below the oracle's. "Both directions" means st
  and dm (or r1 and r2) at once.
- **Large-host reference front (items 3-4).** These hosts have no exact front. The reference is the Pareto envelope
  of everything found:
  - stealthsolve's penalised sweep (20 prices) and constrained solves (41 PC budgets, 4 ILS rounds);
  - every sample of every round-3 policy;
  - the two trivial attacks.

  Every regret there is therefore a LOWER bound on the true regret, for every method, the oracles included.
  `solver_pen` scores what stealthsolve's own penalised sweep returned, which is a real sweep with no oracle
  knowledge.

## 4. The items, with pre-stated predictions

Predictions were written before any run. `summarise4.py` prints each one with HELD / NOT HELD.

### Item 1: the budget loss inside PMOCO, trained from scratch or for longer

**Runs.**

- PMOCO's network from a random start, 160k steps (checkpoints at 40k and 80k), 3 seeds, four losses. 160k steps
  is about the training of the published checkpoint, which records epoch 29 and 164,115 Adam steps.
  - `tch`: PMOCO's own loss. This is the control: it shows whether our from-scratch training reproduces the
    published model.
  - `tchI`, `bud`, `pen`.
- Long fine-tune from the published checkpoint, 60k steps (checkpoints at 15k and 30k), 3 seeds, `bud` and `pen`.
- Evaluation as in round 3: 40 exact KP50 instances, 101 conditions, S = 50.

**Prediction 1.** From-scratch `bud` and `pen` (sel, final step) beat the ws sweep in both directions on every seed,
with total budget failures no higher than the from-scratch `tch` control.

**What the outcomes mean.**

| outcome | reading |
|---|---|
| Prediction holds | The round-3 failure was the fine-tune, not PMOCO. The paper can tell PMOCO users to retrain with the budget loss. |
| Long fine-tune fixes it but scratch does not | It is a training-length problem. Report failures against steps. |
| Both fail while `tchI-sc` works | PMOCO's preference-input design does not learn hard budgets at this training budget. The 7 Dec framing stands: tchI is the cheap fix for PMOCO, and budget training is the full fix in our architecture. |

**Sanity gate.** If `tch-sc` ends far below the published model (HV more than 0.01 lower, or clearly worse worst
regret), the from-scratch arm is undertrained and item 1 is inconclusive. It is not evidence against the budget loss.

### Item 2: head to head on PMOCO's instances

**Runs.** Our knapsack model (`kp_learn.py`) trained on PMOCO's instance law (n = 50; weights and both values U[0,1];
capacity 12.5) for 15k steps (checkpoint at 3k), 5 seeds, modes ws, tchI, bud and pen. It is then evaluated on
PMOCO's 40 instances with PMOCO's protocol (101 conditions, S = 50, greedy / sel / arch), with the same oracle as
item 1. The round-3 model is not usable here because it was trained on a different instance law. The rival is PMOCO
tchI fine-tuned in round 3 (re-scored in this run), and the round-4 `tchI-sc` and the published model are also shown.

**Prediction 2.** Our `bud` and `pen` (sel) beat PMOCO tchI-ft (sel, seed mean) in both directions on at least 4/5
seeds.

**What the outcomes mean.**

- If it holds, the paper earns the line "for hard budgets, consider our architecture".
- If it fails, the paper says the two are comparable on PMOCO's benchmark, and our advantage is on hard budgets and
  graphs.

### Item 3: large dense random hosts (Target 4)

**Runs.** G(N, p) with N in {50, 100, 200} and p in {0.5, 0.8}, 2 hosts each, f(k) = k. The reference front comes
from the solver plus every round-3 policy at 12k steps (all 8 arms x 5 seeds).

**Prediction 3a.** At the largest N, the ws-sweep worst stealth regret is at least 1/6 - 0.03 = 13.7% on every host.
Target 4 is stated as a lower bound. Random hosts break the exact two-block tie that gives K_N its 1/6, so the value
may be well above 1/6, toward the one-answer-per-price value of about 1/2. The level is not predicted, only the lower
bound.

**Prediction 3b.** On each N = 200 ER host, the bigNF-bud archive beats the ws sweep in both directions on at least
4/5 seeds.

**What the outcomes mean.** If both hold, the K_N transfer story extends to dense random hosts, which answers the
"beyond K_N" question with data as well as with the Target 4 sketch.

### Item 4: two-block SBM

**Runs.** N in {100, 200}, two equal communities, 2 hosts per cell:

- weak: p_in / p_out = 0.6 / 0.4;
- strong: p_in / p_out = 0.8 / 0.2.

Same pipeline as item 3. The limit values, from expected-objective fronts with ties counted [removed: pointer to working notes], are
about 36% (weak) and about 8% (strong).

**Prediction 4a.** On weak SBM, the ws-sweep worst stealth regret is at least 30% on every host.

**Prediction 4b.** Strong SBM has the lowest ws-sweep worst stealth regret of all the large hosts.

The policies may not beat the sweep on strong SBM. If so, that is the regime where a sweep is adequate, and the
paper reports it as the boundary.

### Item 5: both sweeps everywhere

Every evaluation now reports `oracle_ws` and `oracle_ext` side by side.

**Prediction 5.** ws is never easier to beat than ext: its worst regret is at most ext's in every comparison. The ws
beat counts therefore stay the headline (they are conservative), and ext is a supplementary column. On K_N
(N = 120, 200) ext should be near 50/25 against ws near 16.7/19.4.

### Item 6: clamp the size input

**Runs.** The round-3 checkpoints that have a size input (`big` with tch, bud and pen; `bigD` with bud and pen; all 4
steps, 5 seeds) are re-run on K_N at N = 120 and 200 with N/32 clamped at 1.5. That is its largest value in training,
where N <= 48. Nothing is retrained.

**Prediction 6.** Capped `big-bud` and `big-pen` beat the ws sweep in both directions in at least 18/20
(seed, checkpoint) pairs at N = 200. Uncapped in round 3, they reached 17/20 and 11/20.

**What the outcomes mean.**

- If it holds, the extrapolation of the size input is the mechanism. The paper can then say why removing the input
  works, and that clamping it is an alternative.
- If it fails, the size input is not the whole story. The paper reports that dropping it works, without claiming a
  mechanism.

### Item 8: knapsack entropy retry

**Runs.** `bud` and `pen` with entropy bonus 0.1 and 0.3 (round 3 used 0.01), 15k steps, checkpoints at 1.5k, 3k and
6k, 5 seeds. They are scored on the round-3 knapsack test set (n = 25-50, 10 instances per size) next to the re-scored
round-3 checkpoints (no bonus, and 0.01).

**Prediction 8.** With 0.1 or 0.3, archive unsupported recall at 15k is within 3 points of its value at 1.5k, and
worst per-condition (sel) regret rises by at most 1 point.

**What the outcomes mean.**

- If it holds, entropy stops the archive thinning, and long training with entropy becomes an option for the paper.
- If it fails, entropy is dropped for good, and the paper keeps the default length (1.5-3k).

## 5. Not in this round

- Item 7 (a real network) is deferred to round 5 [removed: workflow note].
- No change to the graph training recipe. Round 3's bigNF is the default.
- The KP entropy arm at 0.01 is not rerun.

## 6. Caveats to keep in mind when reading the results

- Large-host regrets (items 3-4) are lower bounds. The best known front includes the policies' own samples, so a
  policy that defines part of the front scores zero regret there. This favours every method equally only where the
  solver is strong. Check `solver_all` against the oracles: if the solver alone is far from the reference, the
  policies are shaping it.
- PMOCO from scratch at 160k steps matches the published model's step count, but not necessarily its batch size or
  learning-rate schedule, which the checkpoint does not record in full. The `tch-sc` control shows whether that
  matters.
- Preview, solver only, no policies (7 Dec, while packaging):
  - two ER hosts at N = 50, p = 0.5, gave ws-sweep worst stealth regret of 40% and 21%;
  - one weak-SBM host at N = 100 gave 41%;
  - on all three, ws and ext coincided, as expected with no exact ties.

  The solver-only fronts have about 42 points, and the policy samples make them much denser. Expect host-to-host
  spread, and read the per-host lines as well as the cell means.
- Seeds are few: 3 for item 1, 5 elsewhere. Read beat counts together with the [min, max] spread.
