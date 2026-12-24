# design6A: Paper A, round 6. Seed parity, a second PMOCO benchmark with exact fronts, and real networks

8 Dec 2026. [removed: workflow note] One command runs everything, and [removed: workflow note]. Everything
below is unrefereed until the results are in.

## 0. Why this round

Round 5 [removed: pointer to working notes] settled the knapsack story. Budget conditioning works in PMOCO once
the budget is spread over the front's range. tchI (Tchebycheff from the ideal point) is still the strongest single
method in PMOCO. Three things a reviewer will ask remain open:

1. **Seed parity.** PMOCO's from-scratch `tch` and `tchI` controls have 3 seeds; everything else has 5.
2. **Breadth.** All learned results are on graphs and one knapsack benchmark. PMOCO's flagship benchmark is the
   bi-objective TSP. At n = 13 its exact front can be enumerated (13 s per instance), so every regret there is exact.
3. **Real networks.** Every graph host so far is random or complete.

Previews computed while packaging (not predictions; they set the predictions below):

| what | value |
|---|---|
| TSP, n = 13, 40 test instances | 36 Pareto points per instance on average, 75% unsupported |
| TSP, generous lambda-sweep, anchored worst regret | r1 24.6%, r2 22.8% of the front's range (knapsack: 18.5 / 20.1) |
| TSP, practical sweep (extreme points only) | the same, 24.6 / 22.8 (no ties) |
| 30-bus grid, exact front (MIP, 13 min on a busy CPU) | 46 Pareto points, 5 unsupported (11%) |
| 30-bus grid, generous sweep worst regret | stealth 1.4% of pairs (6.1% of the front's PC range); damage 1.0% |
| 30-bus grid, cheapest stealthy attack | zero suspicion already cuts connected pairs from 435 to 98 |
| 39-bus grid, exact front (MIP, 7 min) | 42 Pareto points, 3 unsupported (7%); sweep worst regret stealth 0.3% of pairs (2.7% of range), damage 2.4% |
| stealthsolve against the exact fronts | finds 45 of 46 exact points (30-bus) and 38 of 42 (39-bus) |
| grids, practical sweep (one extreme answer per price) | damage regret 18% (30-bus) and 17% (39-bus); stealth 2.3% and 1.1% |
| karate club, solver envelope (MIP runs in the round) | 53 points, 42% unsupported; sweep worst regret stealth 23.0% of pairs (24.4% of range), damage 13.4% |
| Les Miserables, solver envelope | 75 points, 52% unsupported; sweep worst regret stealth 5.7% of pairs (7.1% of range), damage 5.2% |

So the power grids look like a scope result for the generous sweep: on sparse grids the front is nearly convex and it
loses little. A practical sweep still loses 17-18% in damage there, because the grid fronts have long straight edges
whose inner points are supported but not extreme (the K_N two-block tie again). The two social graphs are denser and
are the contrast. The karate club shows a large gap; Les Miserables has many unsupported points but shallow scallops.
Envelope regrets are lower bounds.

## 1. How to run

```bash
unzip design6A.zip && cd scaled-run-6A
SMOKE=1 P=4 PCPU=2 ./run_all6.sh            # a few minutes on CPU; checks every code path (numbers meaningless)
rm -rf ckpt results logs smoke_r3 smoke_r4 smoke_r5 results6A_*.tar.gz
R3=<project>/run3A R4=<project>/run4A \
  R5=<project>/scaled-run-5A \
  DEVICES="<gpu list>" P=24 PCPU=8 nohup ./run_all6.sh > run6A.log 2>&1 &
```

- **GPUs.** `DEVICES` must name real GPUs, e.g. `DEVICES="cuda:0 cuda:1 cuda:2"` (jobs are spread over them
  round-robin), or be `DEVICES=auto` for every visible GPU. A full run without DEVICES, or with a device that does
  not exist, stops at once with a message. The second line of the log lists the devices used.
- **Python.** As in round 5: `PY=/path/to/python` if you set it; else an activated virtualenv; else a `venv/` or `.venv/`
  python in the launch folder, the package folder, or up to 3 folders above it; else `python3`. It must import torch,
  numpy and scipy. The exact fronts of item 3 use `scipy.optimize.milp` (scipy 1.9 or later). The 30- and 39-bus
  fronts are shipped, so with an older scipy only the 57-bus and karate-club fronts are skipped, with a note in the log.
- **Run folders.** `R3`, `R4` and `R5` are the round-3, -4 and -5 run folders (each holding `ckpt/`).
  - Item 1 re-scores R4's `tch`/`tchI` seeds 0-2 and R5's `budR`/`penR` seeds 0-4 next to the two new seeds.
  - Item 3 samples R3's round-3 graph policies.
  - A missing folder skips only what needs it; nothing fails.
- **Concurrency.** `P` is the number of concurrent GPU jobs. `PCPU` is the number of concurrent CPU jobs (item 3's
  solver and MIP), which run beside the GPU queue.
- **Switches.** `I1=0`, `I2=0` and `I3=0` skip an item. Re-running the script skips finished training and redoes the
  evaluations.
- **Time.**
  - The 4 knapsack runs (160k steps) take about 5.6 h, as in round 4, and start first.
  - The 50 TSP runs are lighter: about 0.5 h each fine-tuned (30k steps) and about 1.5-2 h from scratch (100k steps).
  - The 20 sparse graph runs take about 3 min each.
  - The CPU pool runs alongside. The 300-bus solver reference and the 57-bus and karate-club MIPs (each capped at
    6 h; the 57-bus one needs about 1-2 h) are the longest.
  - Expect 7-9 h in all at P = 24. For an early look, run `python3 summarise6.py` at any time; it summarises
    whatever files exist.
- [removed: workflow note] `results6A_<date>.tar.gz` (results/ and logs/). The summary is `results/summary6.txt`.

## 2. File map

```
scaled-run-6A/
  design6A.md        this file
  run_all6.sh        one command (section 1): a CPU pool (item 3), then GPU training, then GPU evaluation, then scoring
  job6.sh            one job (train or evaluate); called by run_all6.sh
  summarise6.py      results/summary6.txt: tables plus every prediction below with HELD / NOT HELD
  pmoco/             round 5's PMOCO knapsack code, unchanged (pmoco_budget.py, MOKPModel.py, kp50_fronts.json, ...)
  kp/                kp_learn.py (metrics shared by every item), kp_exact.py; unchanged
  tsp/pmoco_tsp.py   NEW. PMOCO on bi-objective TSP: train / eval / fronts (docstring has the details)
  tsp/MOTSPModel.py  PMOCO's TSP network, unchanged (MIT, PMOCO_LICENSE)
  tsp/pmoco_tsp20_pretrained.pt   PMOCO's published TSP20 checkpoint (saved_TSP20_model/checkpoint_motsp-200.pt; epoch 120)
  tsp/tsp13_fronts.json           40 instances, n = 13, exact Pareto fronts with the supported points marked
  tsp/tsp_exact.py   exact front by enumeration (numba; only needed to rebuild tsp13_fronts.json)
  graph/grid_hosts.py   NEW. Item 3 pipeline: solve (stealthsolve), policy (sampling), score
  graph/grid_exact.py   NEW. Exact front of a small host by MIP (scipy/HiGHS)
  graph/hosts6.json     NEW. Edge lists: case30, case39, case57, case118, case300 (MATPOWER), karate, lesmis
  graph/exact/          exact fronts computed while packaging (case30, case39)
  graph/train3.py       round 3's trainer plus --deg (sparse training hosts); otherwise unchanged
  graph/*.py            the rest of round 4's graph code, unchanged
```

## 3. Definitions (as in rounds 1-5 unless marked new)

- **Regret, oracle, beat, views (greedy, sel, arch), anchoring.** As in design5A.md section 3. The oracle is the
  tie-counting lambda-sweep: every supported point of the exact front. A seed *beats* it if its anchored worst regret
  is below the oracle's; "both" means both directions at once.
- **NEW, TSP.** PMOCO's instances: n cities, 4 coordinates U[0,1]. Objective 1 is the tour length in coordinates 0-1,
  objective 2 in coordinates 2-3, both minimised. r1 = budget on L2, minimise L1 (the direction `bud` is trained for);
  r2 = the reverse. Regrets are shares of the front's range in that objective, as for the knapsack.
- **NEW, TSP modes.**
  - `ws` is what PMOCO's released TSP trainer optimises. MOTSPTrainer.py line 176 overwrites the Tchebycheff reward
    with the weighted sum `(pref * reward).sum(dim=2)`.
  - `tch` is the Tchebycheff loss with reference z = 0 that the paper and tester state.
  - `tchI` measures from the ideal point.
  - `bud`/`pen` put the budget on L2, spread over the front's range: round 5's rule, here from two 2-opt tours.
  - No exact solver is used in training: the ideal point and the range come from 2-opt on the GPU, from every
    nearest-neighbour start.
  - Names: `<mode>-<ft|sc>-t<step>_s<seed>`. `ft` = fine-tuned from the published TSP20 model at n = 13; `sc` = from
    scratch at n = 13. `orig` = the published model, zero-shot, scored with PMOCO's tester rule (Tchebycheff, z = 0).
- **NEW, real hosts.** Graph objectives as before, f(k) = k: PC = connected pairs, Susp = red 2-paths. The reference
  front is exact where a MIP proved it (`exact`); otherwise it is the envelope of everything found (`envelope`), and
  then every regret is a lower bound. Graph regrets are reported in two units:
  - paper units: PC / C(N,2) and Susp / Smax;
  - range units (`_rng`): PC divided by the front's PC range. On a sparse grid a zero-suspicion attack already
    disconnects most pairs, so the front spans only a small part of C(N,2), and paper units make every regret look
    small.
- **NEW, sparse arm.** The round-3 recipe (bigNF: no size input, K = 256, N log-uniform on [8, 48], 12k steps). The
  only change is the training host law: G(N, d/(N-1)) with mean degree d ~ U[2, 5], against round 3's density
  p ~ U[0.3, 0.85].

## 4. Runs and pre-stated predictions

`summarise6.py` prints each prediction with HELD or NOT HELD. "Seeds" means at least 4/5.

### Item 1: seed parity on PMOCO's knapsack (GPU)

**Runs.** PMOCO from scratch, `tch` and `tchI`, seeds 3 and 4, 160k steps, exactly as round 4. One evaluation then
scores the following on the same 40 KP50 instances:
- `tch-sc` and `tchI-sc`, seeds 0-4;
- round 5's `budR-sc` and `penR-sc`, seeds 0-4;
- the published model.

- **P1a.** `tchI-sc` sel beats the sweep both ways on at least 4/5 seeds (round 4: 3/3).
- **P1b.** `tchI-sc` greedy (PMOCO's own protocol) beats the sweep both ways on at least 4/5 seeds (round 4: 3/3).
- **P1c.** `tch-sc` greedy beats the sweep both ways on at most 1/5 seeds (round 4: 0/3).
- **P1d.** `tch-sc` sel worst r1 is at least 3 points above `tchI-sc` sel (round 4: 18.0 vs 13.0).
- Indicative: `budR-sc` vs `tchI-sc` sel worst r1 (round 5: 15.9 vs 13.0).

### Item 2: PMOCO on bi-objective TSP with exact fronts (GPU)

**Runs.** Five modes: ws, tch, tchI, bud, pen.

| arm | steps | seeds |
|---|---|---|
| fine-tuned from the published TSP20 model at n = 13 | 30k (checkpoint at 10k) | 5 per mode |
| from scratch at n = 13 | 100k (checkpoint at 30k) | 5 per mode |
| published model, zero-shot | none | 1 |

Evaluation: 40 instances, 101 conditions, 52 samples per condition.

- **T1.** The published model and the `ws` arms (PMOCO's actual TSP loss) reach at most 15% of the unsupported points
  per condition (greedy and sel), and beat the sweep both ways on at most 1/5 seeds.
- **T2.** Fine-tuned `tchI`, `bud` and `pen` (sel, 30k) each beat the sweep both ways on at least 4/5 seeds.
- **T3.** `tch` (reference 0) reaches at least 10 points fewer unsupported points per condition than `tchI`
  (fine-tuned, 30k). This is the far-reference effect seen on the knapsack.
- **T4.** From scratch (100k), `tchI` and `bud` sel beat the sweep both ways on at least 4/5 seeds, and `ws` on at most
  1/5.

### Item 3: real networks (CPU and GPU)

**Hosts.**
- Five IEEE power-grid test cases from MATPOWER: 30, 39, 57, 118 and 300 buses, average degree 2.4-3.0.
- Two classic social networks, denser: Zachary's karate club (N = 34, average degree 4.6) and Les Miserables
  co-appearances (N = 77, average degree 6.6).

**References.**
- Exact fronts by MIP: the 30- and 39-bus grids are shipped; the 57-bus grid and the karate club are computed in the
  run, each capped at 6 h. A front that does not finish joins the envelope.
- stealthsolve on every host. Its PC budgets now span the front's PC range, not all of C(N,2).

**Policies.**
- Every round-3 policy at 12k steps (all arms, from R3), as in round 4.
- The new sparse arm: ws, tch, bud and pen, 5 seeds each.

- **G1.** On every power grid, the generous sweep's worst stealth regret is at most 5% of pairs (paper units) and at
  most 30% of Pareto points are unsupported. This is the scope statement: the gap is small on sparse grids.
- **G2.** On at least one social graph, the sweep's worst stealth regret is at least 10% of pairs.
- **G3.** On every host, the sparse-trained `bud` attacker (arch) comes within 1 point of the sweep or better, in both
  directions (range units), on at least 4/5 seeds. The table also lists the dense-trained `bigNF` attackers for
  comparison; no prediction is made for them.

## 5. What the outcomes mean

| outcome | reading |
|---|---|
| P1a-P1d hold | The knapsack ordering is seed-robust: tchI > budR > tch in r1, and the published-style tch never beats the sweep under PMOCO's own protocol. |
| T1-T4 hold | The knapsack story transfers to PMOCO's flagship benchmark with exact fronts. The published TSP model (trained on a weighted sum) sees only the hull; ideal-point and front-range budget conditioning reach the unsupported 75%. |
| T2 fails for bud/pen but holds for tchI | On TSP, conditioning on the budget is harder than on the direction. Write tchI as the default fix and budgets as the graph-side fix. |
| G1 holds | Unsupported points barely matter on sparse power grids. The paper should say so; the gap is a property of dense or community-structured hosts, consistent with the theory (dense quasirandom hosts) and the SBM results. |
| G1 fails | Real grids have scallops too: a stronger external-validity result than expected. |
| G2 holds | Real, denser networks show the gap; that is the real-network example for the paper. |
| G3 fails while bigNF does no better | The learned attacker does not transfer to sparse real hosts at this training budget; report the sweep result alone for item 3. |

## 6. Caveats

- The TSP fronts are exact only at n = 13. Larger n would need a reference envelope, so regrets would become lower
  bounds; not in this round.
- The published TSP20 checkpoint records epoch 120 of PMOCO's 200. It is what the repository ships.
- A MIP front is exact only if every solve was proved optimal; the JSON says `"exact": true` only then. On the karate
  club (and, less likely, the 57-bus grid) the MIP may stop at its 6-hour cap. Its points still join the envelope,
  and the host is then scored against the envelope.
- Envelope regrets (118- and 300-bus grids, Les Miserables, possibly karate) are lower bounds for every method,
  including the sweep.
