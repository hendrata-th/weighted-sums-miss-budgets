# knapsack_pmoco_kp50

A published solver on its own benchmark: PMOCO (Lin et al., 2022) on the bi-objective knapsack with 50 items,
against exact fronts. PMOCO's published KP50 model, trained with Tchebycheff scalarisation from the origin, reaches
6.3% of the unsupported Pareto points with its own protocol (`greedy`) and 9.7% with the best of 50 samples
(`sel`). The same network retrained from scratch reaches 7.9% / 11.1% with PMOCO's own loss (`tch`, the control),
16.0% / 24.9% with Tchebycheff from the ideal point (`tchI`) and about 20% (`sel`) with a budget on the second
value (`bud`, `pen`) when the budgets are drawn from the front's range; with budgets on [0, U2] the budget loss
stays at 12.7%. Our own small knapsack model (`src/kp/kp_learn.py`), trained on PMOCO's instance law, is scored
on the same instances with the same protocol.

Paper: Table 9 and Section 7.3, "A published solver: PMOCO"; Appendix G.2, "Budget range on PMOCO"; the published
model's rows of Tables 2 and 3.

Test set: `data/kp/kp50_fronts.json`, 40 instances of PMOCO's instance law (50 items, weight and both values
U[0, 1], capacity 12.5) with their exact fronts. The instances were drawn here with a CPU generator, seed 4242
(`src/pmoco/pmoco_budget.py fronts`), and the fronts computed with `exact/kp_exact.py`; PMOCO's own test script
draws fresh instances of the same law at every run, so there is no test file of PMOCO's to reuse. The part
`exact` makes the file again and compares.

PMOCO's code and published checkpoints are not in this repository: `src/fetch_third_party.sh PMOCO` fetches them
into `ext/`, and the script stops with that hint when they are missing.

## Parts

PMOCO runs: batch 64 instances × 50 rollouts, learning rate 1e-4. Modes: `tch` (PMOCO's loss), `tchI`, `bud`, `pen`.

| Part | Round | Trained | Scored, result files |
|---|---|---|---|
| `r3` | 3 | the published model fine-tuned, 15000 steps, checkpoint at 5000: 4 modes × seeds 0-4 = 20 runs `round03/p_<mode>_s<seed>_t<step>.pt` | `round03/ev_pmoco_<mode>_t<step>.json` (5 seeds each; step 5000, 15000) |
| `r4` | 4, item 1 | PMOCO from scratch, 160000 steps, checkpoints at 40000, 80000: 4 modes × seeds 0-2 = 12 runs `round04/psc_<mode>_s<seed>_t<step>.pt`; long fine-tune, 60000 steps, checkpoints at 15000, 30000: `bud pen` × seeds 0-2 = 6 runs `round04/pftL_<mode>_s<seed>_t<step>.pt` | `round04/ev_pm4_sc_<mode>_t<step>.json`, `ev_pm4_ftL_<mode>_t<step>.json` (3 seeds each); `ev_pm4_ft3_tchI_t15000.json` (the round-3 `tchI` fine-tunes again) |
| | 4, item 2 | our model on PMOCO's law (`--dist pmoco`), 15000 steps, checkpoint at 3000: `ws tchI bud pen` × seeds 0-4 = 20 runs `round04/kpm_<mode>_s<seed>_t<step>.pt` | `round04/ev_kpm_t<step>.json` (20 checkpoints each; step 3000, 15000) |
| `r5` | 5, part A | – | checkpoints of rounds 3-4 scored as trained and with their budgets spread over the front's range (`--remap`, names `bud+R`, `pen+R`): `round05/ev_pm5_orig.json` (the published model), `ev_pm5_A_sc_<mode>.json` (`psc` at 160000), `ev_pm5_A_ft3_<mode>.json` (`p` at 15000), mode = `bud pen tchI`; `ev_pm5_A_ftL_<mode>_t<step>.json` (`pftL` at 30000, 60000); `ev_kpm5_A_t<step>.json` (`kpm`, modes `bud pen tchI`) |
| | 5, part B | budgets drawn from the front's range in training (`--brange front`), `bud pen` × seeds 0-4: PMOCO from scratch, 160000 steps = 10 runs `round05/pRsc_*`; PMOCO fine-tuned, 30000 steps, checkpoint at 15000 = 10 runs `round05/pRft_*`; our model, 15000 steps, checkpoint at 3000 = 10 runs `round05/kpmR_*` | `round05/ev_pm5_B_pRsc_<mode>_t<step>.json`, `ev_pm5_B_pRft_<mode>_t<step>.json` (5 seeds each), `ev_kpm5_B_t<step>.json` (10 checkpoints each) |
| `r6` | 6, item 1 | seeds 3 and 4 of the from-scratch `tch` and `tchI` runs = 4 runs `round06/psc_<mode>_s<seed>_t<step>.pt` | `round06/ev_pm6_parity.json`: one joint evaluation of the published model and 20 from-scratch runs at 160000 steps (`tch`, `tchI` of rounds 4 and 6; `bud`, `pen` over the front range of round 5). Table 9 |
| `r8` | 8, item 1 | – | our model on PMOCO's law at 15000 steps, scored again with its float32 answers matched to the exact front (`--snap 1e-4`): `round08/ev8_kpm_r4.json` (`kpm_*`), `ev8_kpm_r5.json` (`kpmR_*`) |
| `exact` | – | – | `exact/kp50_fronts.json`: the 40 instances and fronts computed again and compared with `data/kp/kp50_fronts.json`. Runs only when `PARTS` names it; under a minute. |

Every evaluation uses all 40 instances with 101 conditions. A result file holds, per instance and per policy, the
views `greedy` (PMOCO's protocol: one greedy answer per condition), `sel` (the best of 50 samples per condition)
and `arch` (the Pareto envelope of all samples), and the rows `oracle_ws` (the exact sweep, every supported point)
and `oracle_ext` (extreme points only; from round 4 on). The published model (`orig`) is scored inside
`round03/ev_pmoco_tch_t5000.json`, `round04/ev_pm4_sc_tch_t40000.json` (the evaluation behind Tables 2 and 3),
`round05/ev_pm5_orig.json` and `round06/ev_pm6_parity.json`.

Code versions. Training uses `src/pmoco/pmoco_budget.py`, the latest version; with the same flags and seed it gives
the same weights as the versions of rounds 3 to 6. PMOCO checkpoints are scored with
`src/pmoco/legacy/pmoco_budget_round06.py`, the evaluator of rounds 5 and 6: it walks the test instances one by
one, as the evaluators of rounds 3 and 4 did, and gives the same numbers as those for the same inputs (a rerun of
`r3` also carries the row `oracle_ext`). The latest `pmoco_budget.py` scores all instances of a condition in one
batch, which changes the sampling stream (`sel` and `arch` differ by sampling noise, `greedy` and the oracle rows
are identical), and it has no `--remap`. Our model is trained and scored with the one `src/kp/kp_learn.py`.

`diag4.json` and `diag5.json` in `results/knapsack_own_model/` also cover this experiment's checkpoints; see the
README there.

Read by: `tables/table09_pmoco_kp50.py` (`round06/ev_pm6_parity.json`, `round04/ev_pm4_sc_bud_t160000.json`,
`round05/ev_pm5_B_pRft_{bud,pen}_t30000.json`, `round05/ev_pm5_orig.json`, `round08/ev8_kpm_r4.json`,
`ev8_kpm_r5.json`); `tables/table01_knapsack_tsp_rows.py` and `table02_top_kp50_tsp13_rows.py`
(`ev_pm6_parity.json`); `tables/table02_published_recall.py`, `table03_published_kp50_tsp13.py` and
`text_sec7_1_published.py` (the `orig` rows of `round04/ev_pm4_sc_tch_t40000.json`); `tables/text_sec7_3_knapsack.py`
and `text_appG2_knapsack_tsp.py` (the files above and `round05/ev_pm5_A_*`, `ev_pm5_B_pRsc_*`);
`tables/summarise/summarise03.py` to `summarise08.py` (each round's summary).

## Run

    src/fetch_third_party.sh PMOCO                                      # once
    DEVICES="cuda:0 cuda:1" P=8 experiments/knapsack_pmoco_kp50/run.sh
    SMOKE=1 experiments/knapsack_pmoco_kp50/run.sh                      # CPU, about a minute
    PARTS="r6" DEVICES=auto P=8 experiments/knapsack_pmoco_kp50/run.sh
    PARTS="exact" experiments/knapsack_pmoco_kp50/run.sh

The parts build on each other: `r4` and `r5` score checkpoints of the earlier rounds when they are there, `r6`
stops unless the from-scratch runs of `r4` and `r5` exist, `r8` scores the `kpm_*` and `kpmR_*` runs of `r4` and
`r5`. Run them in order, or use the release checkpoints.

Evaluation only, from the release checkpoints: unpack them and point `CKPT` at the folder that holds `round03/`
to `round06/`. A run whose final checkpoint exists is not trained again.

    CKPT=/path/to/checkpoints DEVICES=cuda:0 experiments/knapsack_pmoco_kp50/run.sh

The release archives `ckpt_roundNN.tar` hold only the final step of every training run. Every file that Table 9
reads scores final steps, so it is written as in the original runs (`r6` and `r8` entirely). Without the
earlier-step archives `ckpt_roundNN_steps.tar`, these evaluations of earlier steps are skipped with a notice:

- `r3`: `ev_pmoco_<mode>_t5000.json`, except `ev_pmoco_tch_t5000.json`, which is written with the published model
  alone;
- `r4`: `ev_pm4_sc_<mode>_t40000.json` and `_t80000.json` (`ev_pm4_sc_tch_t40000.json` is written with the
  published model alone, which is what Tables 2 and 3 read), `ev_pm4_ftL_<mode>_t15000.json` and `_t30000.json`,
  `ev_kpm_t3000.json`;
- `r5`: `ev_pm5_A_ftL_<mode>_t30000.json`, `ev_kpm5_A_t3000.json`, `ev_pm5_B_pRsc_<mode>_t40000.json` and
  `_t80000.json`, `ev_pm5_B_pRft_<mode>_t15000.json`, `ev_kpm5_B_t3000.json`.

To get them, train here: run the part with a `CKPT` folder that does not hold that round's release checkpoints.

Samples depend on the device and on the order of the checkpoints in a job. A rerun therefore differs from the
stored files by sampling noise in the views `sel` and `arch`; the oracle rows are exact and the `greedy` rows are
deterministic. As a measure: scoring the original checkpoints again on a CPU gave every `greedy` and oracle number
of the stored files exactly, and seed means of `sel` and `arch` within about half a point of unsupported recall
and of worst regret.

## Original runs

Wall-clock of the whole round, which also held that round's other jobs:

| Round | Wall-clock | GPUs | One training run here | One evaluation job |
|---|---|---|---|---|
| 3 | 93 minutes | 5 | fine-tune 17-31 minutes | 11-18 minutes (5 nets) |
| 4 | 6.8 hours | 3 | from scratch 5.1-6.3 hours; long fine-tune 2.0-2.4 hours; our model 0.5-1.8 hours | 15-23 minutes (3 nets); our model 3 minutes |
| 5 | 4.0 hours | 8 | from scratch 2.9-3.7 hours; fine-tune 41-51 minutes; our model 22-41 minutes | not logged |
| 6 | 6.1 hours | 3 | from scratch 4.9-5.1 hours | the joint evaluation 52 minutes |
| 8 | 71 minutes | 3 | – | 1-2 minutes |

## See also

[PREDICTIONS.md](PREDICTIONS.md); the designs written before each round:
[design3A.md](../../preregistration/design3A.md), [design4A.md](../../preregistration/design4A.md) (items 1-2),
[design5A.md](../../preregistration/design5A.md), [design6A.md](../../preregistration/design6A.md) (item 1),
[design8A.md](../../preregistration/design8A.md) (item 1).
