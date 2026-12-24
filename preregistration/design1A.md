# Paper A scaled run: weighted-sum vs budget-conditioned learners

This is the 27 Nov beam-vs-budget test, scaled up.

It covers:
- 5 seeds instead of 3;
- 4 training modes instead of 2;
- both test problems;
- an optional transfer test on exact K_N fronts.

Everything is one script, `run_all.sh`. It writes a text summary and a tarball. [removed: workflow note]

## How to run
[removed: workflow note]

Then, from this folder:

1. Install the requirements.
   `python3 -m pip install torch numpy numba`
   - Python 3.10 or newer.
   - Tested here with torch 2.15, numpy 2.5 and numba 0.68 on Python 3.13.
2. Run the smoke test. It takes about 2 minutes and needs no GPU.
   `SMOKE=1 P=4 ./run_all.sh`
   - It must end with `done: results/summary.txt and results_*.tar.gz`.
   - Then delete its outputs with `rm -rf ckpt results logs results_*.tar.gz graph/smoke.json`.
   - The script skips checkpoints that already exist, so a smoke checkpoint left behind would be reused by the full run.
3. Run the full test.
   `P=<number of parallel jobs> ./run_all.sh`
   - Run it in the background or under `nohup`. It is safe to re-run after an interruption, because finished checkpoints are kept and skipped.
4. [removed: workflow note]

## What it runs
There are 60 training jobs: 5 seeds × 4 modes × 3 problems.

The 3 problems:
- graph, detector f = k (`lin`);
- graph, detector f = k² (`sq`);
- bi-objective knapsack.

The 4 modes:
- `ws`: weighted sum. It can reach only the convex hull of the front.
- `bud`: budget-conditioned, with a lexicographic penalty. This was the winner on 27 Nov.
- `pen`: budget-conditioned with an adaptive exact penalty. The objective is Susp + ν·(PC − budget)₊, with one price ν per budget bin. After each step, ν is raised by 10% where the best sample is still infeasible more than 5% of the time, and lowered by 3% otherwise. The penalty is clamped on purpose: a signed price ν·(PC − budget) would make it a weighted sum again.
- `tch`: Tchebycheff scalarisation. This is the standard choice in published neural MOCO (PMOCO and others).

Evaluation:
- Graph: 48 hosts with exact fronts, both detectors.
- Knapsack: 60 instances, n = 25 to 50, with exact fronts (10 per size).
- K_N transfer (`KN=1`, the default): every f = k graph policy on the complete host K_N, for N = 20, 40, 80, 120 and 200, against the exact front from the block-size DP. The policies were trained on graphs of 14 vertices or fewer.

Each method is reported two ways:
- "sel": the best sample per condition.
- "arch": the Pareto envelope of all samples.

The metrics, all against the exact front:
- supported recall and unsupported recall;
- hypervolume ratio;
- per-budget regret in both directions, mean and worst case.

## Settings (environment variables)
| Variable | Default | Meaning |
|---|---|---|
| `P` | 4 | Parallel jobs. Each training job uses one CPU thread, so on a CPU machine set P to about the number of cores. |
| `DEVICE` | cpu | `cuda` to train and evaluate on a GPU. The GPU path is untested: no GPU was available here. The models are small, so many CPU jobs may be as fast as a GPU. |
| `SEEDS` | `0 1 2 3 4` | Seeds to train. |
| `MODES` | `ws bud pen tch` | Training modes. |
| `LONG` | 0 | `1` trains 5× longer: 20,000 graph steps and 15,000 knapsack steps. Run it as a second phase, in a fresh copy of the folder, after the default run is back. |
| `STEPS_G`, `STEPS_K` | 4000, 3000 | Override the training lengths directly. |
| `KN` | 1 | `0` skips the K_N transfer test. `KNS="20 40"` restricts its sizes. |
| `SMOKE` | 0 | `1` gives a tiny end-to-end check: 1 seed, 2 modes, a few steps. |

## How long it takes (CPU, measured here on one thread per job)
- One graph job: about 20 to 25 minutes. One knapsack job: about 35 minutes.
- In all, roughly 30 CPU-hours of training. That is about 2 hours with P = 16, or about 4 hours with P = 8.
- Evaluation adds well under an hour.
- The K_N transfer adds only a few minutes: one policy at N = 200 takes about 11 seconds on one thread.
- `LONG=1` multiplies the training time by 5.

## Outputs
- `ckpt/`: checkpoints, named `g_<mode>_<f>_s<seed>.pt` and `k_<mode>_s<seed>.pt`.
- `logs/`: training and evaluation logs.
- `results/ev_lin.json`, `ev_sq.json` and `ev_kp_<n>.json`: per-instance scores.
- `results/kn_transfer_N<N>.json`: per-N transfer scores.
- `results/summary.txt`: one line per method, as the mean [min, max] over seeds. The `oracle_ws` row is the exact set of supported points, which is the best any weighted-sum sweep can do.
- `results_*.tar.gz`: the `results/` and `logs/` folders [removed: workflow note]. Checkpoints are left out because they are large; keep them in case we need them.

## What we are checking
The 27 Nov test, with 3 seeds and 2 modes, found that budget conditioning beat the weighted sum on unsupported recall:
- 44% vs 14% on the graph with f = k (best per condition);
- 69% vs 56% on knapsack (archive).

There were two open problems:
- large variance between seeds;
- on knapsack, a worse worst-case regret in the budget's own direction (26% vs 17%).

This run should settle three questions:
1. Does the gap survive 5 seeds?
2. Does `pen` fix the knapsack worst case?
3. Does `tch`, the published default, behave like `ws` or like `bud`?
