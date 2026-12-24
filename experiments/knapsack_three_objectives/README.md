# knapsack_three_objectives

The coverage window at three objectives. A Tchebycheff scalarisation can return a point off the boundary of the
front only for preferences inside a window that depends on its reference point (Proposition 21). On a
three-objective version of PMOCO's KP50 benchmark (Lin et al., 2022) the window of PMOCO's reference point, the
origin, holds 2.3% of the preference simplex, and that of the LP-estimated ideal point 94%. Solved exactly, 0.32% of
random preferences get an interior answer from the origin and 27.1% from the ideal point. PMOCO's published KP50
model, widened to three objectives and fine-tuned, shows an effect of the same size: 27.8% interior answers with the
ideal-point loss against 3.6% and 3.3% for the two controls that keep PMOCO's loss.

Paper: Section 7.4 and Table 10; Appendix F.4. What was stated before the run: [PREDICTIONS.md](PREDICTIONS.md),
quoted from [design10A.md](../../preregistration/design10A.md).

Losses: `tch` (PMOCO's loss, preferences uniform on the simplex), `tchP` (PMOCO's loss with PMOCO's own preference
sampler), `tchI` (Tchebycheff from the LP-estimated ideal point, uniform preferences). The other two learned rows of
Table 10, `tchU` and `tchS`, are trained by [`experiments/matched_controls`](../matched_controls/README.md), which
also trains `tch` and `tchI` again with the same seeds; those reruns reproduced the checkpoints and answers of this
experiment bit for bit.

## Parts

| Part | Round | Trained | Scored, result files |
|---|---|---|---|
| `r10` | 10 | PMOCO's published KP50 model widened to three objectives (`src/pmoco/pmoco3.py train`), 30,000 steps, learning rate 1e-4, 64 instances per step, 50 rollouts per instance, checkpoints at 10,000 and 20,000; `tch`, `tchP`, `tchI`, seeds 0 1 2. `round10/p10_<loss>_s<seed>_t<step>.pt` (27 files) | every checkpoint on the 40 instances and 1,105 preferences of `data/kp3/kp3_exact.json`, 50 sampled rollouts per preference (`pmoco3.py eval`): `round10/ev10_p10_<loss>_s<seed>_t<step>.json`, one file per checkpoint (27 files) |
| `exact` | 10 | – | `exact/kp3_exact.json`: the exact part, computed again by `exact/kp3_exact.py`. Runs only when `PARTS` names it |

A result file holds no scores, only answers: for its checkpoint (`nets/<loss>-t<step>_s<seed>`) the fields `greedy`
(40 x 1,105: the argmax answer to every preference, PMOCO's protocol), `sel` (40 x 1,105: of 50 sampled rollouts,
the best under the checkpoint's own loss), `arch` (per instance, the Pareto envelope of everything the checkpoint
produced) and `distinct_samples` (per instance, the mean number of distinct item sets among the 50 samples of a
preference). Every answer is an item set stored as an integer (item j is bit j); objective values are recomputed
from the instance in double precision when the answers are scored. Scoring needs one exact program per distinct
point and is done by `tables/summarise/summarise10.py`; Table 10 scores these files together with those of
`experiments/matched_controls` against one best front.

## Run

    src/fetch_third_party.sh PMOCO           # PMOCO's code and its published KP50 checkpoint, into ext/
    DEVICES="cuda:0 cuda:1" P=8 experiments/knapsack_three_objectives/run.sh
    SMOKE=1 experiments/knapsack_three_objectives/run.sh        # CPU, under a minute

Original run: 52 minutes on 3 GPUs with 9 jobs at once (33 to 40 minutes per fine-tune, 1 to 5 minutes per
evaluated checkpoint, 2.4 minutes of scoring on 8 CPU processes).

Evaluation only, from the release checkpoints: unpack them and point `CKPT` at the folder that holds `round10/`.
Checkpoints that exist are not trained again, and evaluation alone does not need PMOCO's checkpoint in `ext/`.

    CKPT=/path/to/checkpoints DEVICES=cuda:0 experiments/knapsack_three_objectives/run.sh

An evaluation whose checkpoint is not in `$CKPT` is skipped with a notice. The release archives `ckpt_roundNN.tar` hold only
the final step of every run, so with them alone the 18 files `ev10_p10_<loss>_s<seed>_t10000.json` and `..._t20000.json` are
skipped. They feed the training curves of Appendix F.4 ("Over training (10k, 20k, 30k steps) ...") and need the
earlier-step checkpoints, which are in `ckpt_round10_steps.tar` and which training with this script writes.

The `greedy` answers do not depend on sampling. `sel` and `arch` depend on the device's random stream, so a rerun
differs from the stored files by sampling noise. Checked on a CPU with the final checkpoints of `tch` and `tchI`,
seed 0: all 44,200 greedy item sets of each equal the stored ones, which were written on GPUs.

## Exact part

    PARTS=exact PCPU=4 experiments/knapsack_three_objectives/run.sh       # about an hour on 4 cores

`data/kp3/kp3_exact.json` is the output of `exact/kp3_exact.py --inst 40` (default lattice H = 13 and 1,000 random
weights). It was computed before the learned runs, and the predictions were written from it. Top level: `n` 50,
`cap` 12.5, `m` 3, `grid_H` 13, `n_grid` 105, `n_rand` 1000, `seeds`, `prefs` (1,105 x 3: the lattice weights of
spacing 1/13 first, then 1,000 weights uniform on the simplex, `numpy.random.default_rng(4311)`), and `rows`, one
per instance:

- `X` (50 x 4: weight and three values, all U[0,1], drawn with `numpy.random.default_rng(4310)` and rounded to
  single precision), `U` (the LP bound of each objective, our estimate of the ideal point), `ideal` (the exact
  single-objective optima), `pair_fronts` (the exact bi-objective front of each pair of objectives, from the dynamic
  program of `exact/kp_exact.py`);
- `answers`, `boundary`, `tvalue`, each with the keys `far` (PMOCO's scalarisation, maximise min_i p_i z_i) and
  `ideal` (minimise max_i p_i (1 - z_i/U_i)): per preference, the objective vector of the exact answer (two
  mixed-integer programs, `scipy.optimize.milp`), whether it lies on the boundary of the front, and its Tchebycheff
  value; `unsolved` (programs the solver failed on: 0 for every instance);
- `nadir_est` (the smallest value of each objective over the Pareto points found, which can only overestimate the
  nadir) and `secs` (the stored times sum to 3.7 CPU-hours).

The part writes its file to `$OUT/knapsack_three_objectives/exact/`, never into `data/`. It does not reproduce the
shipped file in two of its 88,400 answers, and this is intended. The shipped file was computed before the guard at the
end of `tcheb` existed (keep the first-stage answer when the tie-breaking second solve worsens the Tchebycheff
value; Appendix F.4, "Checks"). With the guard, the answers of instance 2 to the preferences 151 and 572 (counted
from 0), ideal side, are the first-stage points; their boundary flags and Tchebycheff values are unchanged. We
checked instances 0 to 3 with scipy 1.18.1: `exact/kp3_exact.py` reproduces instances 0, 1 and 3 in every field
but the time and differs on instance 2 in those two answers only; the solver without the guard reproduces all four
instances exactly. The shipped file is kept as computed, because every stored result was scored against it.
