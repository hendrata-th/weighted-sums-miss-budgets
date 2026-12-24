# knapsack_100_200

The bi-objective knapsack at 100 and 200 items. PMOCO's published KP100 and KP200 models (Lin et al., 2022) are
fine-tuned with the paper's scalarisations and scored per budget against exact fronts on the first 40 instances of
NHDE's KP100 and KP200 test sets (PMOCO's instance law, capacity 25). At 100 items the fix scales: the fine-tunes
beat the exact weighted-sum sweep in both directions. At 200 items they still lose at the ends of the front, and
longer training, denser conditions and end-weighted conditions do not close the gap.

Paper: Section 7.3, "At 100 and 200 items"; Appendix G.1 with Tables 13 and 14; the PMOCO rows of Table 4; the
KP100 / KP200 rows of Tables 1 and 2.

Arms: `tchI` (Tchebycheff from the ideal point), `budR` (budgets over the front's range), `tch` (PMOCO's own loss,
the control), and in round 9 `tchIe`, `budRe` (as `tchI`, `budR`, with training conditions drawn from the arcsine
law, denser near both ends of the front).

## Parts

| Part | Round | Trained | Scored, result files |
|---|---|---|---|
| `r8` | 8 | fine-tunes of the published models, learning rate 1e-4, 100 rollouts per instance. n = 100: 10,000 steps, batch 64, checkpoints at 2,000 and 5,000; `tchI`, `budR` seeds 0-4, `tch` seeds 0-2. n = 200: 5,000 steps, batch 32, checkpoint at 2,000; `tchI`, `budR`, `tch` seeds 0-2. `round08/p8_<n>_<arm>_s<seed>_t<step>.pt` | `round08/ev8_pm<n>_orig.json`: the published model. `ev8_pm<n>_ft_t<step>.json`: all fine-tunes of size n at one step. `ev8_pm<n>_zs.json`: the KP50-trained `tchI` and `budR` models, zero-shot. 101 conditions |
| `r9` | 9 | 30,000 steps, checkpoints at 5,000, 10,000, 20,000, otherwise as round 8. n = 200: `tchI budR tchIe budRe tch`, seeds 0-2. n = 100: `tchI tchIe` seeds 0-4, `tch` seeds 0-2. `round09/p9_<n>_<arm>_s<seed>_t<step>.pt` | `round09/ev9_r8_<n>_{u101,a101,u201}.json`: round 8's final checkpoints and the published model under 101 uniform, 101 arcsine-spaced, 201 uniform conditions. `ev9_cap100_12.5.json`, `ev9_cap200_50.json`: the KP50-trained models and the published one on the same instances at capacity 12.5 (n = 100) and 50 (n = 200). `ev9_p9_<n>_t<step>_{u101,a101}.json`: the 30k fine-tunes at every checkpoint step, both spacings |
| `exact` | – | – | `exact/kp100_fronts.json`, `kp200_fronts.json`, `kp100c12.5_fronts.json`, `kp200c50_fronts.json`, computed again and compared with `data/kp/`. Runs only when `PARTS` names it |

Every evaluation is `src/pmoco/pmoco_budget.py eval` on 40 instances. A result file holds, per instance and per
model, the views `greedy` (PMOCO's protocol: one argmax answer per condition), `sel` (the best of n sampled
rollouts per condition) and `arch` (the Pareto envelope of all rollouts), the exact sweep (`oracle_ws`), and every
answer (`answers`). Objective values are recomputed in double precision from the chosen items, so no float32
matching is needed.

The zero-shot and capacity evaluations score checkpoints trained by `experiments/knapsack_pmoco_kp50`:
`round04/psc_tchI_s{0,1,2}_t160000.pt`, `round06/psc_tchI_s{3,4}_t160000.pt` and `round05/pRsc_bud_s{0..4}_t160000.pt`.
Run that script first (parts `r4 r5 r6`), or unpack the release checkpoints into `$CKPT`. The same holds for a
smoke run: the smoke run of `knapsack_pmoco_kp50` writes them at step 4, and without them `ev8_pm<n>_zs.json` and
`ev9_cap*.json` are skipped with a notice.

Tables that read these files: `tables/table13_kp100_kp200_finetune.py`, `table14_kp100_kp200_30k.py`,
`table04_published_kp100_kp200.py`, `table01_kp100_kp200_rows.py`, `text_sec7_3_kp100_kp200.py`,
`text_sec7_1_published.py`, `text_appG1_kp100_kp200.py`, `text_appG1_conditions.py`, `text_appG1_capacity.py`,
`text_appG1_learning_curves.py`, `text_appG1_end_test.py`.

## Run

    src/fetch_third_party.sh PMOCO           # PMOCO's code and published KP100 / KP200 checkpoints, into ext/
    DEVICES="cuda:0 cuda:1" P=8 experiments/knapsack_100_200/run.sh
    SMOKE=1 experiments/knapsack_100_200/run.sh       # CPU, about two minutes
    PARTS="r9" DEVICES=auto P=12 experiments/knapsack_100_200/run.sh

Evaluation only, from the release checkpoints: unpack them and point `CKPT` at the folder that holds `round04/`,
`round05/`, `round06/`, `round08/` and `round09/`. Checkpoints that exist are not trained again.

    CKPT=/path/to/checkpoints DEVICES=cuda:0 experiments/knapsack_100_200/run.sh

An evaluation whose checkpoints are not in `$CKPT` is skipped with a notice. The release archives `ckpt_roundNN.tar`
hold only the final step of every run, so with them alone these files are skipped: `ev8_pm100_ft_t2000.json`, `ev8_pm100_ft_t5000.json`,
`ev8_pm200_ft_t2000.json` and `ev9_p9_<n>_t{5000,10000,20000}_{u101,a101}.json`. They need the earlier-step
checkpoints, which are in `ckpt_round08_steps.tar` and `ckpt_round09_steps.tar` and which training with this script
writes.

The `greedy` view does not depend on sampling; `sel` and `arch` depend on the device and on the order of the
checkpoints in a file, so a rerun differs from the stored files by sampling noise (a few tenths of a point).

## Exact fronts

    src/fetch_third_party.sh NHDE
    PARTS=exact PCPU=4 experiments/knapsack_100_200/run.sh

`data/kp/kp100_fronts.json` and `kp200_fronts.json` hold the first 40 instances of NHDE's knapsack test sets
(`NHDE-P/MOKP/POMO/data/testdata_kp_size100.pt` and `testdata_kp_size200.pt` in NHDE's repository, MIT licence:
`data/kp/NHDE_LICENSE`) with their exact fronts at capacity 25, from `exact/make_fronts8.py` (a dynamic program over
(weight, value 1, value 2) states with dominance pruning, `exact/kp_exact.py`). `kp100c12.5_fronts.json` and
`kp200c50_fronts.json` are the same instances at capacity 12.5 and 50, from `exact/make_fronts9.py`. The part
computes all four again into `$OUT/knapsack_100_200/exact/` and compares instances, Pareto values and supported
flags with the shipped files. One instance takes about 2 seconds at n = 100 (under a second at capacity 12.5), 0.5
to 2.5 minutes at n = 200 and 1 to 3.5 minutes at n = 200 with capacity 50.

## Original runs

Each on 3 GPUs with 12 jobs at a time.

| Round | Wall-clock | One fine-tune | One evaluation |
|---|---|---|---|
| 8 | 71 minutes for the whole round, which also held the published solvers | 28 to 34 minutes (n = 100, 10k steps), 18 to 23 minutes (n = 200, 5k steps) | 0.4 to 3.0 minutes |
| 9 | 5.1 hours | 2.0 to 2.3 hours (n = 200), 0.9 to 1.7 hours (n = 100) | 3 to 12 minutes |

## See also

[PREDICTIONS.md](PREDICTIONS.md); the designs written before each round:
[design8A.md](../../preregistration/design8A.md), [design9A.md](../../preregistration/design9A.md).
