# matched_controls

Is it the reference point? The ideal-point loss `tchI` differs from PMOCO's loss in three things at once: the
reference point, the scaling of each objective by its LP bound, and a small augmentation term. This experiment
fine-tunes PMOCO's published KP50 model (Lin et al., 2022) with four losses that form a 2 x 2 design, so that within
each loss the two arms differ in the reference point only:

| | reference: the origin | reference: the LP-estimated ideal point U |
|---|---|---|
| PMOCO's loss (raw values, no augmentation) | `tch`: maximise min_i p_i z_i | `tchU`: maximise -max_i p_i (U_i - z_i) |
| our loss (values divided by U, augmentation 1e-3 sum_i z_i/U_i) | `tchS`: maximise min_i p_i z_i/U_i + aug. | `tchI`: maximise -max_i p_i (1 - z_i/U_i) + aug. |

It is run at three objectives (the benchmark of
[`experiments/knapsack_three_objectives`](../knapsack_three_objectives/README.md)) and at two (PMOCO's KP50
benchmark with 40 exact fronts). Moving the reference point to the ideal side multiplies the interior-answer share
at three objectives by 8.3 with PMOCO's loss and by 5.0 with ours, and roughly doubles unsupported recall at two
objectives; scaling and augmentation change little.

Paper: Appendix F.5; the matched rows of Table 10 and Appendix F.4; the matched-control paragraphs of Sections 7.3
and 7.4. What was stated before the run: [PREDICTIONS.md](PREDICTIONS.md), quoted from
[design11A.md](../../preregistration/design11A.md).

## Parts

| Part | Round | Trained | Scored, result files |
|---|---|---|---|
| `r11`, three objectives | 11 | the published KP50 model widened to three objectives (`src/pmoco/pmoco3.py train`), 30,000 steps, learning rate 1e-4, 64 instances per step, 50 rollouts per instance, checkpoints at 10,000 and 20,000; `tch tchS tchU tchI`, seeds 0 1 2. `round11/p11m3_<loss>_s<seed>_t<step>.pt` (36 files) | every checkpoint on the 40 instances and 1,105 preferences of `data/kp3/kp3_exact.json`, 50 sampled rollouts per preference (`pmoco3.py eval`): `round11/ev11m3_p11m3_<loss>_s<seed>_t<step>.json`, one file per checkpoint (36 files) |
| `r11`, two objectives | 11 | the published KP50 model (`src/pmoco/pmoco_budget.py train --name ft`), same settings; `tch tchS tchU tchI`, seeds 0 1 2 3 4. `round11/p11m2_<loss>_s<seed>_t<step>.pt` (60 files) | the published model (`orig`) and all 20 checkpoints of a step on the 40 instances of `data/kp/kp50_fronts.json`, 101 conditions, 50 samples per condition (`pmoco_budget.py eval --orig`): `round11/ev11m2_t10000.json`, `ev11m2_t20000.json`, `ev11m2_t30000.json` |
| `exact` | 11 | – | `exact/kp3_exact11.json`: the exact answers of the two new scalarisations at three objectives, computed again by `exact/kp3_exact11.py`. Runs only when `PARTS` names it |

At three objectives all four losses draw preferences uniformly on the simplex. At two objectives `tch` and `tchU`
keep PMOCO's sampler and are evaluated at PMOCO's 101 preferences (1 - t, t); `tchS` and `tchI` draw c uniformly
on [0, 1] and are evaluated at c = t, t = 0, 0.01, ..., 1. The `tch` and `tchI` runs at three objectives repeat
those of `experiments/knapsack_three_objectives` with the same seeds and reproduced their checkpoints and answers
bit for bit.

The three-objective files have the layout described in the README of `knapsack_three_objectives`: answers only
(`greedy`, `sel`, `arch` as item sets), scored later against `data/kp3/kp3_exact.json` and `kp3_exact11.json`. A
two-objective file holds, per instance (`rows`) and averaged (`summary`), the scores of every network in the views
`greedy` (PMOCO's protocol: one argmax answer per condition), `sel` (the best of 50 sampled rollouts per condition
under the network's own loss) and `arch` (the Pareto envelope of all rollouts), the exact weighted-sum sweep
(`oracle_ws`, `oracle_ext`), and every answer as an objective vector (`answers`). Networks are named
`<loss>-ft-t<step>_s<seed>`. `tables/summarise/summarise11.py` scores both parts.

## Run

    src/fetch_third_party.sh PMOCO           # PMOCO's code and its published KP50 checkpoint, into ext/
    DEVICES="cuda:0 cuda:1" P=8 experiments/matched_controls/run.sh
    SMOKE=1 experiments/matched_controls/run.sh        # CPU, under a minute

Original run: 2.0 hours on 5 GPUs with 15 jobs at once (32 fine-tunes of 32 to 48 minutes, 39 evaluations of 1 to 2
minutes, 4.2 minutes of scoring on 8 CPU processes).

Evaluation only, from the release checkpoints: unpack them and point `CKPT` at the folder that holds `round11/`.
Checkpoints that exist are not trained again.

    CKPT=/path/to/checkpoints DEVICES=cuda:0 experiments/matched_controls/run.sh

An evaluation whose checkpoints are not in `$CKPT` is skipped with a notice. The release archives `ckpt_roundNN.tar` hold only
the final step of every run, so with them alone these files are skipped: the 24 files
`ev11m3_p11m3_<loss>_s<seed>_t10000.json` and `..._t20000.json` (they feed the training curves of Appendix F.4),
`ev11m2_t10000.json` and `ev11m2_t20000.json`. They need the earlier-step checkpoints, which are in `ckpt_round11_steps.tar` and which
training with this script writes.

The `greedy` view does not depend on sampling. `sel` and `arch` depend on the device's random stream, and in a
two-objective file also on the order of the networks (one stream per file; the script keeps the order of the
original run), so a rerun differs from the stored files by sampling noise. Checked on a CPU with final checkpoints
of seed 0: all 44,200 greedy item sets of `tchU` and of `tchS` at three objectives, and all 4,040 greedy answers
of the published model and of each of the four losses at two objectives, equal the stored ones, which were written
on GPUs.

## Exact part

    PARTS=exact PCPU=4 experiments/matched_controls/run.sh       # about an hour on 4 cores

`data/kp3/kp3_exact11.json` is the output of `exact/kp3_exact11.py --exact data/kp3/kp3_exact.json`. It reads the
40 instances, the 1,105 preferences, the LP bounds and the pair fronts from `data/kp3/kp3_exact.json` (origin: the
README of `knapsack_three_objectives`) and solves two more scalarisations exactly with the same solver at
transformed weights: `farS` (maximise min_i p_i z_i/U_i: the origin, values divided by U; the exact counterpart of
`tchS`) and `idealR` (minimise max_i p_i (U_i - z_i): the LP bound, raw values; the exact counterpart of `tchU`).
Top level: `source`, `n_pref` 1105, `kinds`, and `rows`, one per instance, with `answers`, `boundary` and `tvalue`
under the keys `farS` and `idealR` (per preference: the objective vector of the exact answer, whether it lies on
the boundary of the front, its Tchebycheff value), `unsolved` (0 for every instance) and `secs` (the stored times
sum to 4.5 CPU-hours). The part writes its file to `$OUT/matched_controls/exact/`, never into `data/`. We checked
instances 0 to 3 with scipy 1.18.1: the recomputed rows equal the shipped ones in every field but the time.

`data/kp/kp50_fronts.json`, the 40 two-objective instances with their exact fronts, belongs to
`experiments/knapsack_pmoco_kp50`.
