# graph_small_hosts

Learned attackers on the stealthy-attack graph problem, scored on 48 small hosts whose exact fronts are known
(`data/graph/testset.json`: hosts G(N, ρ), N = 10..13, ρ = 0.5 and 0.75, six per cell; fronts by enumeration of
every vertex partition). The question: can a learned attacker reach the unsupported Pareto points that a
weighted-sum sweep cannot? A policy conditioned on a weighted sum (`ws`) stays near 10% unsupported recall;
budget-type conditionings (`bud`, `pen`) and ideal-point Tchebycheff (`tch`) reach about half.

Paper: Table 5 and Section 7.2, "Small hosts with exact fronts"; Appendix G.2, "Squared service" (`ev_sq.json`)
and "Training length and archive thinning" (the long run); set-up in Appendix F.1.

This script also trains every graph policy of rounds 1-3 (`g_*`, `g3_*`). `experiments/graph_kn_transfer` and the
other experiments that score these policies need it first, or the release checkpoints.

## Parts

| Part | Round | Trained | Scored, result files |
|---|---|---|---|
| `r1` | 1 | small set-up: 16 labels, hosts N = 8..14, 4000 steps; modes `ws bud pen tch` × detectors f = k (`lin`), f = k² (`sq`) × seeds 0-4 = 40 policies `round01/g_<mode>_<f>_s<seed>.pt` | `round01/ev_lin.json`, `ev_sq.json` (20 policies each) |
| `r2` | 2 | 256 labels, f = k: 4 modes × seeds 0-4 = 20 policies `round02/g_<mode>_lin_K256_s<seed>.pt`, 4000 steps | `round02/ev_lin.json`, `ev_sq.json`: the round-1 policies again; `round02/ev_linK.json`: the 256-label policies |
| `r2long` | 2, long | all 60 policies of `r1` and `r2` from scratch, 20000 steps, `round02_long/g_*.pt` | `round02_long/ev_lin.json`, `ev_sq.json`, `ev_linK.json` |
| `r3` | 3 | large set-up (`train3.py`): 256 labels, hosts N = 8..48 log-uniform, 12000 steps, checkpoints at 2000, 4000, 8000, 12000; arms `big` (`ws tch bud pen`), `bigNF` (no size input; `bud pen`), `bigD` (ρ up to 1; `bud pen`) × seeds 0-4 = 40 runs, `round03/g3_<arm>_<mode>_s<seed>_t<step>.pt` | `round03/ev_g3_t<step>.json` (40 checkpoints each) |
| `exact` | – | – | `exact/testset.json`: the test set computed again with `exact/partitions/make_testset.py` and compared with `data/graph/testset.json` (the log ends with "identical ... apart from the timing field: True"). Runs only when `PARTS` names it; about 4 minutes with `PCPU=4`. |

Every evaluation is `src/graph/evaluate2.py` with 79 conditions × 128 samples per host on all 48 hosts. A result
file holds, per host and per policy, the view `sel` (the best sample per condition) and `arch` (the Pareto
envelope of all samples), and the row `oracle_ws` (the exact sweep).

Round 1 scored its policies with fewer metrics; round 2 scored the same checkpoints again with the metrics
`*_fail`, `*_feas_max` and `*_anc_*` added. The repository keeps one `evaluate2.py`, the later one, so `r1` and
`r2` run the same command on the round-1 checkpoints and the `r1` files carry the added metrics too. The metrics
both rounds have are computed identically.

## Who reads the result files

| File | Read by |
|---|---|
| `round01/ev_lin.json` | `tables/table05_small_hosts.py` (Table 5, small set-up), `table01_graph_rows.py`, `table02_top_graph_rows.py`, `text_appG2_graph.py`, `summarise/summarise01.py` |
| `round01/ev_sq.json` | `tables/text_appG2_graph.py` (squared service), `summarise/summarise01.py` |
| `round02/ev_lin.json`, `ev_sq.json`, `ev_linK.json` | `tables/summarise/summarise02.py`; `ev_linK.json` also `table05_small_hosts.py`, `ev_lin.json` also `text_appG2_graph.py` |
| `round02_long/ev_lin.json`, `ev_sq.json`, `ev_linK.json` | `tables/summarise/summarise02.py`; `ev_lin.json` and `ev_linK.json` also `table05_small_hosts.py`, `ev_lin.json` also `text_appG2_graph.py` |
| `round03/ev_g3_t<step>.json` | `tables/table05_small_hosts.py` (Table 5, large set-up: all four steps), `summarise/summarise03.py` |

## Run

    DEVICES="cuda:0 cuda:1" P=8 experiments/graph_small_hosts/run.sh
    SMOKE=1 experiments/graph_small_hosts/run.sh                      # CPU, about a minute
    PARTS="r3" DEVICES=auto P=8 experiments/graph_small_hosts/run.sh
    PARTS="exact" PCPU=4 experiments/graph_small_hosts/run.sh

Evaluation only, from the release checkpoints: unpack them and point `CKPT` at the folder that holds `round01/`,
`round02/`, `round02_long/` and `round03/`. A run whose final checkpoint exists is not trained again.

    CKPT=/path/to/checkpoints DEVICES=cuda:0 experiments/graph_small_hosts/run.sh

The release archives `ckpt_roundNN.tar` hold only the final step of every training run. From them alone `r1`, `r2` and `r2long` write
all their files and `r3` writes `ev_g3_t12000.json`; `ev_g3_t2000.json`, `ev_g3_t4000.json` and `ev_g3_t8000.json`
are skipped with a notice, because they score the checkpoints of the earlier steps
(`g3_<arm>_<mode>_s<seed>_t2000.pt` and so on). Those are in the separate archive `ckpt_round03_steps.tar`. To
train them here instead, run `PARTS=r3` with a `CKPT` folder that does not hold the round-3 release checkpoints
(the default `CKPT` of a fresh `OUT` will do).

Samples depend on the device and on the order of the checkpoints in a job. A rerun therefore differs from the
stored files by sampling noise; the `oracle_ws` rows are exact. Scoring the original checkpoints again on a CPU
moved a single policy's unsupported recall by up to 4 points and its worst regrets by up to 1.4 points; the seed
means of Table 5 moved by at most 2 points of recall and 0.2 point of regret, and for f = k no seed changed
sides against the exact sweep. For f = k² one did: the worst damage regrets of two `bud` seeds (5.2% and 5.7%)
lie close to the sweep's 5.7%, and in the CPU rescoring one of them came out at 5.8%, so 4 of 5 `bud` seeds beat
the sweep in both directions there against 5 of 5 in the stored run.

## Original runs

Wall-clock of the whole round, which also held that round's knapsack jobs:

| Round | Wall-clock | GPUs | One graph training run | One evaluation |
|---|---|---|---|---|
| 1 | 17 minutes | 3 | 0.5-1.9 minutes | 0.4 minute |
| 2 | 12 minutes | 3 | 0.7-4.0 minutes (256 labels) | 0.5-0.6 minute |
| 2, long | 63 minutes | 4 | 2.4-10.6 minutes | 0.4 minute |
| 3 | 93 minutes | 5 | 1.9-2.7 minutes; `pen` 7.2-10.2 minutes | 1.0 minute |

## See also

[PREDICTIONS.md](PREDICTIONS.md); the designs written before each round:
[design1A.md](../../preregistration/design1A.md), [design2A.md](../../preregistration/design2A.md),
[design3A.md](../../preregistration/design3A.md).
