# knapsack_own_model

The comparison of conditionings on a second problem, with our own model: the bi-objective 0/1 knapsack on the
instance law of Charkhgard et al. (2025) (n = 25..50 items, both values U{1..100}, weight = first value + 10,
capacity 25-50% of the total weight). One small pointer-network policy conditioned on one scalar
(`src/kp/kp_learn.py`) is trained with a weighted sum (`ws`), Tchebycheff from the far point "every item" (`tch`),
Tchebycheff from the ideal point (`tchI`), a hard budget on the second value (`bud`) or an adaptive penalty for
that budget (`pen`; `penX` is `pen` with training conditions from the arcsine law). It is scored against exact
fronts on 60 test instances, 10 per size n = 25, 30, ..., 50. With one answer per condition (`sel`) the weighted
sum reaches 9.7% of the unsupported Pareto points, `bud` and `pen` about a quarter and `tchI` 37%; `bud` and `pen`
are the modes whose worst per-budget regret is below the exact weighted-sum sweep's in both directions in all five
seeds.

Paper: Table 8 and Section 7.3, "Our model"; Appendix G.2, "Anchoring", "Training length and archive thinning"
(the knapsack half) and the last sentence of "Budget range on PMOCO".

The test set is not a data file. Every evaluation draws the instances (CPU generator, seed 12345, restarted for
each size) and computes their exact fronts on the spot with `exact/kp_exact.py`.

## Parts

Seeds 0-4 everywhere; training batch 16 instances × 32 samples, learning rate 3e-4.

| Part | Round | Trained | Scored, result files |
|---|---|---|---|
| `r1` | 1 | `ws bud pen tch`, 3000 steps = 20 policies `round01/k_<mode>_s<seed>.pt` | `round01/ev_kp_<n>.json` (20 policies) |
| `r2` | 2 | `tchI penX`, 3000 steps = 10 policies `round02/k_<mode>_s<seed>.pt` | `round02/ev_kp_<n>.json`: these and the 20 round-1 policies. Table 8 |
| `r2long` | 2, long | all six modes from scratch, 15000 steps = 30 policies `round02_long/k_<mode>_s<seed>.pt` | `round02_long/ev_kp_<n>.json` |
| `r3` | 3 | 15000 steps with checkpoints at 1500, 3000, 6000, 15000: `ws tchI bud pen` without entropy bonus, `bud pen` with bonus 0.01 (`budE`, `penE`) = 30 runs `round03/k3_<mode>_s<seed>_t<step>.pt` | `round03/ev_kp3_<n>.json` (120 checkpoints) |
| `r4` | 4, item 8 | `bud pen` with entropy bonus 0.1 and 0.3, same schedule = 20 runs `round04/k4_<mode>E<bonus>_s<seed>_t<step>.pt` | `round04/ev_kp4_<n>.json`: these 80 checkpoints and the 80 round-3 checkpoints of `bud`, `budE`, `pen`, `penE` |
| `r5` | 5 | part B: `bud pen` with budgets drawn from the front's range (`--brange front`), 3000 steps, checkpoint at 1500 = 10 runs `round05/k5R_<mode>_s<seed>_t<step>.pt` | part A: `round05/ev_kp5_A_<n>.json`, the round-3 `bud` and `pen` checkpoints at 1500 and 3000 steps, as trained and with their budgets spread over the front's range (`--remap`, names `bud+R`, `pen+R`); part B: `round05/ev_kp5_B_<n>.json` (20 checkpoints, names `budR`, `penR`) |

`<n>` is 25, 30, 35, 40, 45, 50: every evaluation is one job and one file per size, `kp_learn.py eval` with 10
instances, 41 conditions × 64 samples per instance and policy. A file holds, per instance and per policy, the view
`sel` (the best sample per condition) and `arch` (the Pareto envelope of all samples), and the rows `oracle_ws`
(the exact sweep, every supported point) and `oracle_ext` (extreme points only).

The repository keeps one `kp_learn.py`, the latest. It trains and scores exactly as each round's version did (same
flags, same seed: identical weights and identical numbers). Later rounds only added to the output, so a rerun of
`r1` also carries the metrics `*_fail`, `*_feas_max`, `*_anc_*` that round 2 introduced, and a rerun of `r1`, `r2`,
`r2long` and `r3` carries the row `oracle_ext` that round 4 introduced.

`round04/diag4.json` and `round05/diag5.json` (entropy and distinct-sample fraction, read from the training logs
inside the checkpoints of those rounds, the PMOCO ones included) are not written here:
`tables/summarise/summarise04.py` and `summarise05.py` write them when given `--ckpt`.

Read by: `tables/table08_knapsack_own_model.py`, `table01_knapsack_tsp_rows.py` and `text_sec7_3_knapsack.py`
(`round02/ev_kp_*.json`); `tables/text_appG2_knapsack_tsp.py` (`round02`, `round02_long`, `round03/ev_kp3_*`,
`round04/ev_kp4_*`, `round05/ev_kp5_*`); `tables/summarise/summarise01.py` to `summarise05.py` (each round's
summary).

## Run

    DEVICES="cuda:0 cuda:1" P=8 experiments/knapsack_own_model/run.sh
    SMOKE=1 experiments/knapsack_own_model/run.sh                      # CPU, about a minute
    PARTS="r1 r2" DEVICES=auto P=8 experiments/knapsack_own_model/run.sh

`r2` needs the round-1 policies, `r4` and part A of `r5` score round-3 checkpoints: run the parts in order, or use
the release checkpoints.

Evaluation only, from the release checkpoints: unpack them and point `CKPT` at the folder that holds `round01/`
to `round05/`. A run whose final checkpoint exists is not trained again.

    CKPT=/path/to/checkpoints DEVICES=cuda:0 experiments/knapsack_own_model/run.sh

The release archives `ckpt_roundNN.tar` hold only the final step of every training run. From them alone `r1`, `r2` and `r2long` write
the same files as the original runs. `r3`, `r4` and part B of `r5` score all steps of a run in one file, so they
run on what exists: the stored `ev_kp3_<n>.json`, `ev_kp4_<n>.json` and `ev_kp5_B_<n>.json` were scored with every
step present, and a rerun from the final steps alone holds only the rows of step 15000 (`ev_kp3`, `ev_kp4`) or
3000 (`ev_kp5_B`). Part A of `r5` needs `k3_<mode>_s<seed>_t1500.pt` and `_t3000.pt`, which are earlier steps: it
is skipped with a notice. The earlier steps are in the separate archives `ckpt_round03_steps.tar`,
`ckpt_round04_steps.tar` and `ckpt_round05_steps.tar`. To train them here instead: `PARTS="r3 r4 r5"` with a `CKPT`
folder that does not hold those rounds' release checkpoints (the default `CKPT` of a fresh `OUT` will do).

Samples depend on the device and on the order of the checkpoints in a job. A rerun therefore differs from the
stored files by sampling noise; the `oracle_ws` rows are exact. As a measure: scoring the original checkpoints
again on a CPU (n = 25) gave the oracle rows of the stored files exactly and the unsupported recall of `sel` and
`arch`, pooled over a file, within a point.

## Original runs

Wall-clock of the whole round, which also held that round's graph and PMOCO jobs:

| Round | Wall-clock | GPUs | One training run here | One evaluation job |
|---|---|---|---|---|
| 1 | 17 minutes | 3 | 4-9 minutes | 0.2-0.3 minute |
| 2 | 12 minutes | 3 | 2-6 minutes | 0.3-0.6 minute |
| 2, long | 63 minutes | 4 | 9-16 minutes | 0.3-0.4 minute |
| 3 | 93 minutes | 5 | 11-32 minutes | 0.8-1.2 minutes |
| 4 | 6.8 hours (set by its PMOCO runs) | 3 | 18-50 minutes | 1.5-2.0 minutes |
| 5 | 4.0 hours (set by its PMOCO runs) | 8 | 3-5 minutes | not logged |

## See also

[PREDICTIONS.md](PREDICTIONS.md); the designs written before each round:
[design1A.md](../../preregistration/design1A.md), [design2A.md](../../preregistration/design2A.md),
[design3A.md](../../preregistration/design3A.md), [design4A.md](../../preregistration/design4A.md) (item 8),
[design5A.md](../../preregistration/design5A.md).
