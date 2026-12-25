# design7A: Paper A, round 7. A stronger reference on the large hosts, real networks with the budget-range fix, and two more published solvers

9 Dec 2026. [removed: workflow note] One command runs everything; [removed: workflow note]. Everything below
is unrefereed until the results are in.

## 0. Why this round

Round 6 [removed: pointer to working notes] left three things a reviewer will ask about.

1. **E4 has no exact front.** On the large hosts (N = 50 to 200, round 4) the reference front is the envelope of
   everything stealthsolve and the learned attackers found. The lambda-sweep's answers are read off that same
   envelope. A weak reference can make the sweep look worse than it is, or better.
2. **Learned attackers did not transfer to real networks** (G3 failed). No arm beat the sweep both ways on any host.
   Packaging this round turned up a concrete suspect: **budget coverage**, the knapsack lesson of rounds 4 and 5. The
   attacker is asked for budgets PC <= c * C(N,2) with c on [0, 1]. On a sparse grid a zero-suspicion attack already
   cuts most pairs, so the front ends at a small PC and most budgets ask for nothing.
3. **Only PMOCO has been scored by per-budget regret.** EMNH and NHDE-P (Chen et al., NeurIPS 2023) are the
   natural next two. Both have public code and pretrained knapsack and TSP models.

Previews computed while packaging (not predictions; they set the predictions below):

| what | value |
|---|---|
| ER N = 200, p = 0.5 (host 8), round-4 reference | sweep worst st/dm 25.1/14.0; bigNF-bud archive 5.1/7.6, beats the sweep both ways 5/5 |
| same host, + block search effort 1 (k = 1..3, 2 CPU-min) | sweep 13.5/14.0; bigNF-bud 5.3/7.8 (5/5); bigNF-pen 4.4/6.9 (5/5); big-bud 7.4/11.3 (4/5) |
| same host, + effort 2 (k = 1..3, 15 CPU-min) | unchanged: sweep 13.5/14.0, learned within 0.1 points |
| same host, effort-2 points alone (without effort 1) | sweep stealth 8.9. The sweep's number depends on which hull points the reference holds, so the reference levels below are cumulative |
| budgets that land on the front in round 6 (41 budgets on [0, 1]) | case30 10, case39 5, case57 6, case118 8, case300 18, karate 38, lesmis 33 |
| round-6 learned archives on the grids, worst stealth regret in range units | 69% to 342% (they never find the cheap zero-suspicion cut; karate and lesmis are fine on this count) |
| NHDE-P, 3 instances | KP50 r1/r2 17.3/10.0 vs exact sweep 20.8/20.1; TSP13 11.6/8.7 vs 27.4/17.7; unsupported recall 14% / 22% |

So the E4 sweep regret (25-36% stealth at N = 200 in round 4) is probably an overestimate, while the learned attackers'
regrets hardly move: the headline "learned attackers beat the sweep on large hosts" looks robust, but the size of the
sweep's loss there needs the stronger reference. On real networks the coverage numbers make the round-6 failure on
the grids unsurprising. Karate and lesmis are already covered, so coverage cannot explain those two.

## 1. How to run

```bash
unzip design7A.zip && cd scaled-run-7A
SMOKE=1 P=4 PCPU=2 ./run_all7.sh            # ~8 minutes on CPU; checks every code path (numbers meaningless)
rm -rf ckpt results logs smoke_r3 smoke_r6 results7A_*.tar.gz     # keep ext/ (the two cloned repositories)
R3=<project>/run3A R6=<project>/run6A \
  DEVICES="<gpu list>" P=24 PCPU=16 nohup ./run_all7.sh > run7A.log 2>&1 &
```

- **GPUs.** As in round 6, `DEVICES` must name real GPUs (e.g. `DEVICES="cuda:0 cuda:1 cuda:2"`) or be `DEVICES=auto`.
  A full run without it, or with a device that does not exist, stops at once with a message.
- **Python.** As in round 6: `PY=/path/to/python` if you set it; else an activated virtualenv; else a `venv/` or `.venv/`
  python in the launch folder, the package folder, or up to 3 folders above it; else `python3`. It must import torch,
  numpy, scipy and **numba** (item 1). The look-alike exact fronts use `scipy.optimize.milp` (scipy 1.9 or later). With
  an older scipy they are skipped, with a note in the log.
- **Run folders.**
  - `R3` is the round-3 run folder, holding `ckpt/g3_*_t12000.pt`.
  - `R6` is the round-6 run folder, holding `ckpt/g6_sparse_*_t12000.pt` (the round-6 logs show it is `run6A`).
  - A missing folder skips only what needs it.
- **Third-party code (item 3).** `run_all7.sh` clones EMNH and NHDE from GitHub at pinned commits into `ext/`. EMNH has
  no licence file, so it is not shipped. If the machine has no internet, clone them elsewhere and pass `EMNH=/path/to/EMNH
  NHDE=/path/to/NHDE` (the repository roots). Without them item 3 is skipped with a note; nothing fails.
  - EMNH: `git clone https://github.com/bill-cjb/EMNH && git -C EMNH checkout f5740a86a1747706efd9a85ac879e6481c30cc8b`
  - NHDE: `git clone https://github.com/bill-cjb/NHDE && git -C NHDE checkout f9bca1b7a2879d441c612e38355a38597171ee0c`
- **Cost.**
  - CPU, item 1: about 25-30 CPU-hours, almost all of it effort 3 on the eight N = 200 hosts (timed here: effort 2 on
    one N = 200 host is about 35 CPU-minutes over k = 1..12; effort 3 is about 4 times that). The longest single job is
    about 25 minutes.
  - CPU, item 2: up to about 25 CPU-hours more. The two N = 300 look-alikes take about 1 hour each for the solver.
    The six small look-alikes get exact fronts by MIP, capped at 4 hours each.
  - `PCPU=16` finishes the CPU side in about 4 hours, the MIP cap being the longest. Use fewer if the machine is
    shared.
  - GPU: 130 short training runs (3,000 steps on one host each) and 4 published-solver runs. 1 to 2 hours at `P=24` on
    3 GPUs.
- **Switches.** `I1=0`, `I2=0`, `I3=0` skip an item. Re-running the script skips finished training runs and finished
  block-search jobs.
- **What comes back.** `results7A_<date>.tar.gz` (results/ + logs/). `results/summary7.txt` has every table and the
  predictions with HELD / NOT HELD.

## 2. Definitions (as rounds 4-6)

- **Regret at one budget.**
  - Stealth regret: for a suspicion budget, the PC of the best answer the method returned within it, minus the best
    PC on the reference front.
  - Damage regret: for a PC target, the same with the roles swapped.
- **Worst regret** = the maximum over all budgets.
- **Units.**
  - Paper units: stealth regret over C(N,2); damage regret over Smax (all host edges red).
  - On real networks, stealth is also reported in range units: divided by the front's PC range. On a sparse host the
    front spans a small part of C(N,2).
- **The two sweeps.**
  - Generous sweep (`oracle_ws`): every supported point of the reference, so it counts ties.
  - Practical sweep (`oracle_ext`): only the extreme points, one answer per price.
- **Learned views.** `sel` = the best sample per budget; `arch` = the Pareto envelope of all samples.
- **Beat** = worst stealth AND worst damage strictly below the baseline's. Groups are mean [min, max] over seeds.
- **Lower bounds.** Where the reference is not a proved exact front, every regret is a lower bound on the true regret.
  The sweep's regret is read off the same reference and can move either way.

## 3. Item 1: E4 against stronger reference fronts (CPU)

**The solver.** `graph/blocksearch.py` is a dedicated reference solver for f(k) = k on dense hosts.

- Susp = sum over vertices of C(red degree, 2), so moving one vertex costs O(degree) to evaluate.
- On a dense host every block of a good attack is connected, so PC = sum of C(block size, 2) depends only on the
  block sizes.
- It therefore traces the front over size vectors "k near-equal blocks plus one block of size r", which is the
  shape of the K_N front. For each size vector it runs a swap local search (swaps keep the sizes) from:
  - a warm start (the previous size vector's best, with its cheapest vertex moved into the small block), and
  - R random starts,
  - each followed by iterated local search with `ils` rounds.
- Every point is re-evaluated from scratch, after splitting blocks into host components, so each one is an exact
  (PC, Susp) of a real attack.
- Efforts: e1 = (R 1, ils 2), e2 = (R 3, ils 8), e3 = (R 6, ils 20). k = 1..12, on all 20 E4 hosts. One CPU job per
  (host, k, effort).

**Scoring.** `graph/e4ref.py` re-scores round 4's own samples (shipped in `graph/r4/`: hosts, stealthsolve references,
the 40 round-3 nets sampled on each host). Nothing is re-sampled. The reference grows in four cumulative levels:

1. **r4**: round 4's reference.
2. **+e1**: r4 plus the effort-1 points.
3. **+e2**: plus effort 2.
4. **+e3**: plus effort 3.

Every baseline and net is scored at every level (`results/e4ref_scores.json`).

## 4. Item 2: real networks (GPU, plus CPU for the look-alikes)

**Hosts.** The 7 real hosts of round 6, and 10 new **sparse random look-alikes**.

- The look-alikes are `er_<grid>_<r>`: G(N, M) with exactly the grid's N and number of edges, two per grid, seeded and
  stored in `graph/hosts7.json` (`graph/make_hosts7.py`).
- They are in the same law as round 6's sparse training hosts (mean degree 2-5). So they tell sparsity apart from
  grid topology. Like sparse G(N, p), they have a few isolated vertices.

**The budget-range fix** (`grid_hosts.chi`).

- The budget is put on [0, chi(host)] instead of [0, 1], with chi = min(1, 1.6 * pc_top / C(N,2)).
- pc_top is the PC of the least suspicious answer of stealthsolve's penalised sweep. It is shipped in
  `graph/anchors7.json` and recomputed by `grid_hosts.py anchor` if missing.
- The network still sees the budget itself, so old checkpoints need no change.
- The 60% margin covers case300, the one host where the solver's least suspicious answer is not at zero suspicion
  (PC 12,423 at Susp 8, while a zero-suspicion attack at PC 19,459 exists).
- chi: case30 0.36, case39 0.16, case57 0.21, case118 0.45, case300 0.44, karate and lesmis 1 (already covered),
  look-alikes 0.24-0.86.

**Arms.**

| arm | what | evaluation tag |
|---|---|---|
| range fix, no retraining | every round-3 `g3_*_t12000` and round-6 `g6_sparse_*_t12000` net (60) sampled with budgets on [0, chi], on all 17 hosts | `r7m` |
| round-6 protocol on the look-alikes | the same 60 nets, budgets on [0, 1], on the 10 look-alikes (the real hosts' round-6 samples are shipped in `graph/r6/`) | `r6` |
| `ftR3` | per-host training from round-3 `g3_bigNF_bud_s<seed>_t12000`, budgets on [0, chi], seeds 0-4 | `ft` (and `ftu`) |
| `ftR6` | the same from round-6 `g6_sparse_bud_s<seed>_t12000` | `ft` (and `ftu`) |
| `scr` | the same from scratch | `ft` (and `ftu`) |
| `ftR3nm` | control: from round 3 with budgets on [0, 1] (grids only; karate and lesmis have chi = 1) | `ftu` (and `ft`) |

- Per-host training: `train3.py --host NAME --init CKPT --chi auto`, budget mode, 3,000 steps, checkpoints at 500,
  1,000, 2,000 and 3,000.
  - 32 budgets x 32 samples per step; 4 x 32 on the N > 100 hosts, for GPU memory.
  - Every checkpoint is sampled on its own host twice: with budgets on [0, chi] (`ft`) and on [0, 1] (`ftu`).
- References:
  - real hosts: round 6's (shipped), including the proved low-budget karate sub-front of 9 Dec;
  - look-alikes: stealthsolve (CPU), plus MIP exact fronts for the N = 30, 39 and 57 look-alikes.
- Scoring is `grid_hosts.py score` as in round 6. A net sampled under several tags is kept once per tag
  (`<net>@<tag>`).

## 5. Item 3: EMNH and NHDE-P on the exact fronts (GPU)

`published/pub_eval.py` runs each method with its own pretrained model and its own test protocol. It uses the same
40 KP50 instances (PMOCO's) and the same 40 TSP13 instances as rounds 4-6, with exact fronts. Scoring is
`kp_learn.metrics`, exactly as for PMOCO.

- **EMNH**: its hierarchical per-weight fine-tuning (MODE 2 of its code), then POMO rollouts for 101 weights.
  - `sel` = the rollout its weighted sum picks per weight (what EMNH returns).
  - `arch` = the envelope of every rollout.
  - On TSP the published model is n = 20 and is fine-tuned on random n = 13 instances, which is its protocol.
- **NHDE-P**: its tester with 40 preferences (the default). It returns an archive (`sel`).
- PMOCO's published numbers from rounds 4 and 6 are printed alongside (`published/ref/pmoco_published.json`):
  - KP50: greedy worst r1/r2 24.3/22.7, HV 0.949;
  - TSP13: 16.0/15.4, HV 0.978;
  - exact sweep: 18.5/20.1 (HV 0.973) and 24.6/22.8 (HV 0.959).

## 6. Predictions (stated before the run; summarise7.py prints HELD / NOT HELD)

| id | prediction |
|---|---|
| E1a | On the ER N = 200 hosts the generous sweep's worst stealth regret drops by more than 5 points from the round-4 reference to the strongest (+e3), on >= 3 of 4 hosts. |
| E1b | At the strongest reference the bigNF bud and pen archives each beat the generous sweep both ways on >= 8/10 (host, seed) pairs in each ER N = 200 cell (p = 0.5 and 0.8). Round 4: 10/10. |
| E1c | The bigNF bud/pen archives' worst regrets (mean over seeds) rise by less than 2 points from r4 to +e3 on every ER N = 200 host, in both directions. |
| E1d | The reference has settled: from +e2 to +e3 the sweep's worst stealth regret moves by at most 2 points on >= 3 of 4 ER N = 200 hosts. If not, E4 is reported as a range. |
| E2a | Budgets on the front's range alone (no retraining) cut the worst stealth regret (range units, archive) of bigNF-bud and sparse-bud by at least a third, on >= 3 of the 4 grids case30/39/57/118. |
| E2b | Per-host training with the range fix (ftR3 and ftR6, last checkpoint, archive) brings the worst stealth regret below 10% of the front's PC range on >= 4/5 seeds on case30, case39 and case57 (round 6: 69-342%). |
| E2c | The range fix matters: ftR3 has a lower worst stealth regret than ftR3nm (each evaluated on its own training range) on >= 4/5 seeds on each of case30, case39, case57. |
| E2d | On karate (sweep 23.0% stealth, certified) ftR3 or ftR6 beats the generous sweep both ways (paper units) on >= 3/5 seeds. Round 6: wins stealth (15 vs 23), loses damage (17 vs 4). |
| E2e | Per-host training beats the practical sweep (one answer per price) both ways (range units) on >= 4/5 seeds, for ftR3 or ftR6, on each of case30, case39, case57, case118. |
| E2f | Sparsity, not grid topology: the round-6 sparse-bud archive's worst stealth regret (range units, budgets on [0, 1]) on the look-alikes is at least half of that on the matching grid, for >= 4 of 5 grid sizes. |
| P3a | NHDE-P beats the exact sweep's worst regret in both directions on both KP50 and TSP13. |
| P3b | EMNH's returned set (weighted-sum selection) is no better than the exact sweep (worst r1 and r2 within 1 point, or worse) on both problems. |
| P3c | Unsupported recall: NHDE-P >= 10% and EMNH's returned set <= 5%, on both problems. |

**What each outcome means for the paper.**

- **E1a-E1d held:** E4 is reported at the strongest reference, as "the sweep loses about X%, learned attackers about
  5%". The round-4 25-36% is retired.
- **E1d not held:** E4 is reported as a range, with the learned-vs-sweep beat counts as the robust part.
- **E2a or E2b held:** the real-network failure becomes a coverage result. It connects to the coverage lemma (Target 5)
  and to the PMOCO budget-range fix of round 5, the same mechanism in a second domain.
- **E2a-E2c not held:** the claims stay scoped to random hosts, knapsack and TSP, and real networks remain a
  measurement of the gap. E2f then says whether to blame sparsity or grid structure.
- **E2d held:** karate is the one real host where a learned attacker beats the sweep both ways.
- **P3a-P3c held:** per-budget regret separates published solvers that differ in how they select answers, the
  "standard yardstick hides it" point with two more methods.

## 7. File map

- `run_all7.sh`, `job7.sh`: the run.
- `summarise7.py`: the summary and predictions.
- `graph/`
  - `blocksearch.py` (new), `e4ref.py` (new).
  - `grid_hosts.py`: new `anchor` subcommand, `--chi`, tag-aware scoring.
  - `train3.py`: new `--host`, `--init`, `--chi`.
  - `big_hosts.py`: sampling takes a budget range.
  - `make_hosts7.py`, `hosts7.json`, `anchors7.json`.
  - `r4/`: round 4's E4 inputs. `r6/`: round 6's real-network references, exact fronts and samples; karate has the
    proved low-budget sub-front merged in.
- `published/pub_eval.py` (new), `published/ref/pmoco_published.json`.
- `kp/`, `pmoco/kp50_fronts.json`, `tsp/tsp13_fronts.json`: the instances and exact fronts of rounds 4-6. PMOCO's
  licence is kept beside them.
