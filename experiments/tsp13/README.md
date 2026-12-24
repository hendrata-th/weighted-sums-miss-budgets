# tsp13

A second published benchmark, with another problem: PMOCO (Lin et al., 2022) on its bi-objective TSP, at n = 13,
where the exact front of an instance can be found by enumerating every tour. Cities have four coordinates
U[0, 1]; objective 1 is the tour length in the first two coordinates, objective 2 in the last two. PMOCO's
published TSP20 model is scored zero-shot and fine-tuned, and PMOCO's network is trained from scratch, under five
training losses: `ws` (weighted sum, what PMOCO's released TSP trainer optimises), `tch` (Tchebycheff from the
origin, what its paper states), `tchI` (Tchebycheff from the ideal point), `bud` and `pen` (budget on objective 2).
With one sampled answer per condition (`sel`), fine-tuning with the weighted sum reaches 7.1% of the unsupported
Pareto points and its worst regret stays next to the exact weighted-sum sweep's (24.7 / 24.2 against 24.6 / 22.8);
`tch`, `tchI`, `bud` and `pen` reach 27-37% and beat the sweep in both directions in all five seeds.

Paper: Table 11 and Section 7.5; the published TSP20 model's rows of Table 3.

Test set: `data/tsp/tsp13_fronts.json`, 40 instances with their exact fronts. The instances were drawn here from
PMOCO's instance law with a CPU generator, seed 4243 (`src/tsp/pmoco_tsp.py fronts`), and each front is the
enumeration of all 12!/2 = 239.5 million tours (`exact/tsp_exact.py`); PMOCO's own test script draws fresh
instances at every run, so there is no test file of PMOCO's to reuse. The part `exact` makes the file again and
compares. The ideal point and the budget range used in training come from 2-opt tours, not from an exact solver.

PMOCO's code and published checkpoints are not in this repository: `src/fetch_third_party.sh PMOCO` fetches them
into `ext/`, and the script stops with that hint when they are missing.

## Parts

| Part | Round | Trained | Scored, result files |
|---|---|---|---|
| `r6` | 6, item 2 | modes `ws tch tchI bud pen` × seeds 0-4, batch 64 instances × 13 rollouts, learning rate 1e-4: fine-tuned from the published TSP20 model, 30000 steps, checkpoint at 10000 = 25 runs `round06/t_ft_<mode>_s<seed>_t<step>.pt`; from scratch, 100000 steps, checkpoint at 30000 = 25 runs `round06/t_sc_<mode>_s<seed>_t<step>.pt` | `round06/ev_tsp6_orig.json` (the published model); `round06/ev_tsp6_ft_<mode>_t<step>.json` (step 10000, 30000) and `ev_tsp6_sc_<mode>_t<step>.json` (step 30000, 100000), five seeds each |
| `exact` | – | – | `exact/tsp13_fronts.json`: the 40 instances and fronts computed again and compared with `data/tsp/tsp13_fronts.json`. Runs only when `PARTS` names it; about 4 minutes on one core. |

Every evaluation is `src/tsp/pmoco_tsp.py eval` on all 40 instances with 101 conditions. A result file holds, per
instance and per policy, the views `greedy` (PMOCO's protocol: greedy decoding from every start city, one answer
per condition), `sel` (the best of 52 samples per condition) and `arch` (the Pareto envelope of all samples), and
the rows `oracle_ws` (the exact sweep, every supported point) and `oracle_ext` (extreme points only).

Read by: `tables/table11_tsp13.py` (`ev_tsp6_orig.json`, `ev_tsp6_ft_<mode>_t30000.json`,
`ev_tsp6_sc_{tchI,ws}_t100000.json`); `tables/table03_published_kp50_tsp13.py`, `table01_knapsack_tsp_rows.py`,
`table02_top_kp50_tsp13_rows.py` and `text_sec7_1_published.py` (`ev_tsp6_orig.json`);
`tables/text_sec7_5_tsp.py` and `text_appG2_knapsack_tsp.py` (all `ev_tsp6_*.json`, the earlier steps included);
`tables/summarise/summarise06.py` (the round's summary).

## Run

    src/fetch_third_party.sh PMOCO                        # once
    DEVICES="cuda:0 cuda:1" P=8 experiments/tsp13/run.sh
    SMOKE=1 experiments/tsp13/run.sh                      # CPU, under a minute
    PARTS="exact" experiments/tsp13/run.sh

Evaluation only, from the release checkpoints: unpack them and point `CKPT` at the folder that holds `round06/`.
A run whose final checkpoint exists is not trained again.

    CKPT=/path/to/checkpoints DEVICES=cuda:0 experiments/tsp13/run.sh

The release archive `ckpt_round06.tar` holds only the final step of every training run (`t_ft_*_t30000.pt`,
`t_sc_*_t100000.pt`). From it alone the script writes `ev_tsp6_orig.json`, `ev_tsp6_ft_<mode>_t30000.json` and
`ev_tsp6_sc_<mode>_t100000.json`, which is everything Table 11 reads; `ev_tsp6_ft_<mode>_t10000.json` and
`ev_tsp6_sc_<mode>_t30000.json` are skipped with a notice, because they score the checkpoints of the earlier
steps. Those are in the separate archive `ckpt_round06_steps.tar`. To train them here instead, run the script with
a `CKPT` folder that does not hold the round-6 release checkpoints of this experiment (the default `CKPT` of a
fresh `OUT` will do).

Samples depend on the device and on the order of the checkpoints in a job. A rerun therefore differs from the
stored files by sampling noise in the views `sel` and `arch`; the oracle rows are exact and the `greedy` rows are
deterministic. As a measure: scoring the original checkpoints again on a CPU gave every `greedy` and oracle number
of the stored files exactly, and five-seed means of `sel` and `arch` within 0.8 point of unsupported recall and
0.9 point of worst regret. The `ws` rows sit within a point of the sweep, so their count of seeds that beat it in
both directions moved as well (fine-tuned, `sel`: 2/5 where Table 11 has 0/5; from scratch: 3/5 where it has 4/5).

## Original run

Round 6 took 6.1 hours on 3 GPUs, 24 jobs at a time; it also held four PMOCO knapsack runs of 5 hours and the
real-network jobs.

| Job | Time |
|---|---|
| one from-scratch run, `ws`, `tch` | 49-66 minutes |
| one from-scratch run, `tchI`, `bud`, `pen` (2-opt on every batch) | 3.0-3.6 hours |
| one fine-tune, `ws`, `tch` | 15-18 minutes |
| one fine-tune, `tchI`, `bud`, `pen` | 42-65 minutes |
| one evaluation job (5 nets) | 15-16 minutes |
| the published model's evaluation | 4 minutes |

## See also

[PREDICTIONS.md](PREDICTIONS.md); the design written before the round:
[design6A.md](../../preregistration/design6A.md) (item 2).
