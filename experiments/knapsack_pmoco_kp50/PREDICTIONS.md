# knapsack_pmoco_kp50: what was stated before each run
**Paper:** Section 7.3 "A published solver: PMOCO", Table 9; Appendix G.2 "Budget range on PMOCO".

This file collects what the design documents said about this experiment before each batch of runs: the questions, and the predictions with their thresholds. Every block quote is a verbatim extract from the scrubbed documents in [`preregistration/`](../../preregistration/README.md); the line numbers are those of the files there, and `[removed: ...]` marks a redaction. The quotes were not edited after the runs; only this compilation is new. Outcomes are not judged here. The last section points to where the paper reports them.

`design3A.md` states questions only. `design4A.md` states Predictions 1 and 2, `design5A.md` A1, A2, B1 to B3 and the indicative C, `design6A.md` P1a to P1d, and `design8A.md` R1e (re-scoring of our model on PMOCO's instances). The matched control on this benchmark is in `../matched_controls/PREDICTIONS.md`.

## Batches that ran this experiment

| Design document | Written | Run started | Run finished | What it ran for this experiment |
|---|---|---|---|---|
| [`design3A.md`](../../preregistration/design3A.md) | 2026-12-05 (file timestamp) | 2026-12-05 | 2026-12-05 | PMOCO's published KP50 model fine-tuned for 15,000 steps under four conditionings; scored on 40 instances with exact fronts |
| [`design4A.md`](../../preregistration/design4A.md) | 2026-12-07 (stated in the document) | 2026-12-07 | 2026-12-07 | PMOCO trained from scratch (160k steps) and in a long fine-tune with budget losses; our knapsack model trained on PMOCO's instance law |
| [`design5A.md`](../../preregistration/design5A.md) | 2026-12-08 (stated in the document) | 2026-12-08 | 2026-12-08 | Budgets drawn from the front's range: old checkpoints re-scored, PMOCO and our model retrained |
| [`design6A.md`](../../preregistration/design6A.md) | 2026-12-08 (stated in the document) | 2026-12-08 | 2026-12-08 | Two more seeds for PMOCO's from-scratch `tch` and `tchI`, and one joint evaluation of every from-scratch arm |
| [`design8A.md`](../../preregistration/design8A.md) | 2026-12-10 (stated in the document) | 2026-12-10 | 2026-12-10 | Our model on PMOCO's instances re-scored after the float32 matching fix |

"Round" in the quotes means batch. The sources of the dates are explained in [`preregistration/README.md`](../../preregistration/README.md).

## Stated before the runs

### `preregistration/design3A.md` (written 2026-12-05; run started 2026-12-05)

"What is new in round 3", item 6 (lines 67-81):

> 6. **Published model: PMOCO retrained with budget conditioning** (`pmoco/pmoco_budget.py`).
>    - The model is PMOCO (Lin et al., ICLR 2022; github.com/Xi-L/PMOCO, commit 8e734c8, MIT licence in `pmoco/PMOCO_LICENSE`). It is a POMO-style attention model whose decoder weights come from a hypernetwork of a 2-dimensional preference input.
>    - It runs on its own bi-objective knapsack benchmark: 50 items, weight and both values uniform on [0, 1], capacity 12.5.
>    - Every run starts from the official pretrained KP50 checkpoint (`pmoco/pmoco_kp50_pretrained.pt`, 200 epochs of their training). It is then fine-tuned for 15,000 steps (batch 64, 50 sampled rollouts per instance, Adam learning rate 10⁻⁴, about 5% of the original training) under one of four conditionings:
>      - `tch` (the control): PMOCO's own objective, maximise min_i pref_i·z_i with pref drawn as in their code. Its reference point is the origin, far below the front: the same situation as our old knapsack `tch`.
>      - `tchI`: Tchebycheff to the ideal point, as our knapsack `tchI`. The hypernetwork input is (c, 1 − c).
>      - `bud`: maximise z1 subject to z2 ≥ c·U2, with U2 the LP bound. An infeasible rollout scores −1 − 10·(violation). The hypernetwork input is (c, 1 − c).
>      - `pen`: bud with the adaptive clamped penalty, as on our knapsack.
>    - The one training change, applied to every mode including the control: the advantage (reward minus the mean over the 50 rollouts) is also divided by its standard deviation, because the budget reward jumps at the feasibility boundary.
>    - Checkpoints at 5,000 and 15,000 steps.
>    - **Evaluation.**
>      - 40 fixed instances (generator seed 4242) with exact fronts (`pmoco/kp50_fronts.json`, from `kp_exact.py`). They average 46 Pareto points each, 78% of them unsupported.
>      - 101 conditions, as PMOCO's default.
>      - Three views: `greedy` is PMOCO's own test protocol, one argmax answer per condition. `sel` is the best of 50 sampled rollouts per condition, by the mode's own rule. `arch` is the Pareto envelope of everything.
>      - The published model is scored too, as `orig`. On 8 of these instances our check gave it 5% unsupported recall (greedy) and anchored worst regret of 24% / 24%, against 17% / 20% for the exact λ-sweep. That matches our November pilot.

"What we are checking", question 5 (lines 189-191):

> 5. **PMOCO.**
>    - After equal fine-tuning, do `bud`, `pen` and `tchI` raise PMOCO's per-condition unsupported recall and bring its anchored worst regret below the exact λ-sweep, while the `tch` control stays where the published model is?
>    - Do the answers hold in PMOCO's own greedy protocol, not only with sampling?

No numeric prediction was stated.

### `preregistration/design4A.md` (written 2026-12-07; run started 2026-12-07)

Section 0, the questions of the batch (rows for items 1 and 2) (lines 19-22):

> | item | question | runs |
> |---|---|---|
> | 1 | Does the budget loss work in PMOCO when trained from scratch, or with a long fine-tune? | 12 scratch + 6 long fine-tunes (GPU) |
> | 2 | Head to head on PMOCO's own 40 KP50 instances: our knapsack model (trained on PMOCO's instance law) vs PMOCO tchI | 20 short runs (GPU) |

Section 4, "The items, with pre-stated predictions", opening line (line 147):

> Predictions were written before any run. `summarise4.py` prints each one with HELD / NOT HELD.

Section 4, "Item 1: the budget loss inside PMOCO, trained from scratch or for longer" (lines 151-173):

> **Runs.**
>
> - PMOCO's network from a random start, 160k steps (checkpoints at 40k and 80k), 3 seeds, four losses. 160k steps
>   is about the training of the published checkpoint, which records epoch 29 and 164,115 Adam steps.
>   - `tch`: PMOCO's own loss. This is the control: it shows whether our from-scratch training reproduces the
>     published model.
>   - `tchI`, `bud`, `pen`.
> - Long fine-tune from the published checkpoint, 60k steps (checkpoints at 15k and 30k), 3 seeds, `bud` and `pen`.
> - Evaluation as in round 3: 40 exact KP50 instances, 101 conditions, S = 50.
>
> **Prediction 1.** From-scratch `bud` and `pen` (sel, final step) beat the ws sweep in both directions on every seed,
> with total budget failures no higher than the from-scratch `tch` control.
>
> **What the outcomes mean.**
>
> | outcome | reading |
> |---|---|
> | Prediction holds | The round-3 failure was the fine-tune, not PMOCO. The paper can tell PMOCO users to retrain with the budget loss. |
> | Long fine-tune fixes it but scratch does not | It is a training-length problem. Report failures against steps. |
> | Both fail while `tchI-sc` works | PMOCO's preference-input design does not learn hard budgets at this training budget. The 7 Dec framing stands: tchI is the cheap fix for PMOCO, and budget training is the full fix in our architecture. |
>
> **Sanity gate.** If `tch-sc` ends far below the published model (HV more than 0.01 lower, or clearly worse worst
> regret), the from-scratch arm is undertrained and item 1 is inconclusive. It is not evidence against the budget loss.

Section 4, "Item 2: head to head on PMOCO's instances" (lines 177-190):

> **Runs.** Our knapsack model (`kp_learn.py`) trained on PMOCO's instance law (n = 50; weights and both values U[0,1];
> capacity 12.5) for 15k steps (checkpoint at 3k), 5 seeds, modes ws, tchI, bud and pen. It is then evaluated on
> PMOCO's 40 instances with PMOCO's protocol (101 conditions, S = 50, greedy / sel / arch), with the same oracle as
> item 1. The round-3 model is not usable here because it was trained on a different instance law. The rival is PMOCO
> tchI fine-tuned in round 3 (re-scored in this run), and the round-4 `tchI-sc` and the published model are also shown.
>
> **Prediction 2.** Our `bud` and `pen` (sel) beat PMOCO tchI-ft (sel, seed mean) in both directions on at least 4/5
> seeds.
>
> **What the outcomes mean.**
>
> - If it holds, the paper earns the line "for hard budgets, consider our architecture".
> - If it fails, the paper says the two are comparable on PMOCO's benchmark, and our advantage is on hard budgets and
>   graphs.

Section 6, "Caveats to keep in mind when reading the results" (the two that concern PMOCO) (lines 275-277, 285):

> - PMOCO from scratch at 160k steps matches the published model's step count, but not necessarily its batch size or
>   learning-rate schedule, which the checkpoint does not record in full. The `tch-sc` control shows whether that
>   matters.
>
> - Seeds are few: 3 for item 1, 5 elsewhere. Read beat counts together with the [min, max] spread.

### `preregistration/design5A.md` (written 2026-12-08; run started 2026-12-08)

Section 0, "Why this round": the diagnosis and the fix (lines 16-35):

> **Diagnosis**, checked on the instances. Until now the budget was z2 >= c * U2 for c in [0, 1], with U2 the LP bound on
> z2. How much of that range lies on the front varies by instance law:
>
> | instance law | z2 range of the front, in units of U2 | conditions that land on the front |
> |---|---|---|
> | PMOCO's (values and weights U[0,1], n = 50, capacity 12.5) | about [0.77, 1.00] | 23% |
> | ours (rounds 1-4) | from 0.44 | 56% |
> | graphs | the budget range is the front's PC range | 100% |
>
> On PMOCO's law, the other 77% of conditions all collapse onto the max-z1 end. Training spends most of its samples
> there, and evaluation (101 conditions) has only about 23 conditions for about 46 Pareto points.
>
> **Fix.** Set the budget as z2 >= lo + c (hi - lo), using two LP (fractional-knapsack) solves:
>
> - hi = U2;
> - lo = the value of z2 at the LP optimum of z1, pulled 20% of the range lower.
>
> No exact solver is involved. With this range, 81% of conditions land on the front on PMOCO's law (worst instance 50%)
> and 72% on ours. On 3 of the 40 PMOCO instances the range starts slightly above the front's low end; anchoring covers
> that end.

Section 3, "Definitions": the new condition kinds (lines 95-100):

> - **NEW condition kinds**, for bud and pen only. tchI, tch and ws are unchanged.
>   - `unit` (rounds 1-4): the budget is z2 >= c * U2, and the network receives c.
>   - `front` (trained this way, name suffix `R`, e.g. `budR-sc`, `pm-penR`): the budget is
>     z2 >= lo + c (hi - lo), and the network receives c.
>   - `remap` (a unit-trained model scored with the budgets spread over the range, suffix `+R`, e.g. `bud+R-sc`): same
>     budgets as front, and the network receives the budget fraction it was trained on, (lo + c (hi - lo)) / U2.

Section 4, "Runs" (lines 104-123):

> **Part A: re-score old checkpoints, no training.** Each budget checkpoint is scored both as trained (`unit`) and
> remapped (`+R`), with the same instances and protocol.
>
> - PMOCO:
>   - round-4 from scratch: bud and pen at 160k, plus the tchI control;
>   - round-4 long fine-tune: bud and pen at 30k and 60k;
>   - round-3 fine-tune: bud, pen and tchI at 15k;
>   - the published model.
> - Our model on PMOCO's law (round 4): bud and pen at 3k and 15k, plus the tchI control.
> - Our model on our own law (round 3): bud and pen at 1.5k and 3k. This shows whether the remap helps or hurts where
>   coverage was already 56%.
>
> **Part B: retrain with the front range (`--brange front`).** All are scored on the same instances as part A.
>
> | item | model | steps | seeds |
> |---|---|---|---|
> | B1 | PMOCO from scratch, budR and penR | 160k (checkpoints at 40k and 80k), as in round 4 | 5 |
> | B2 | PMOCO fine-tuned from the published model, budR and penR | 30k (checkpoint at 15k) | 5 |
> | B3 | our model on PMOCO's law, budR and penR | 15k (checkpoint at 3k), as in round 4 | 5 |
> | B4 | our model on our own law, budR and penR | 3k (checkpoint at 1.5k; the default length) | 5 |

Section 5, "Pre-stated predictions" (the whole section; A3 and B4 concern our own instance law) (lines 127-143):

> `summarise5.py` prints each one with HELD or NOT HELD. "Seeds" means at least 80% of seeds, i.e. 4/5.
>
> - **A1 (PMOCO, remap only).** For every unit-trained bud and pen checkpoint, remapping at test time at least halves
>   the r1 failures and lowers the anchored worst r1 (sel) by at least 2 points.
> - **A2 (our model on PMOCO's law, remap only).** The same as A1.
> - **A3 (our law, indicative).** The same check, reported but not pre-judged. Coverage was already 56% there, so the
>   effect should be small.
> - **B1.** PMOCO from scratch, budR and penR (sel, final step), beats the sweep in both directions on at least 4/5
>   seeds.
> - **B2.** PMOCO fine-tune, budR and penR (sel, final step), beats the sweep in both directions on at least 4/5 seeds.
> - **B3.** Our model on PMOCO's law, budR and penR (sel, 15k), beats the sweep in both directions on at least 4/5
>   seeds.
> - **B4 (no harm on our law).** budR and penR (sel, 3k) still beat the sweep in both directions on 5/5 seeds. Against
>   the unit-trained model at the same step, the worst per-condition regret is at most 1 point higher, and the archive
>   unsupported recall at most 3 points lower.
> - **C (indicative).** Our pm-budR and pm-penR come within 1 point of pm-tchI in both directions. This is reported,
>   but it is not a pass/fail claim.

Section 6, "What the outcomes mean" (lines 147-152):

> | outcome | reading |
> |---|---|
> | A1/A2 hold | The failure was mostly evaluation resolution. Spreading the budget at test time fixes old models for free. |
> | B1-B3 hold | The failure was the budget range. One deployable change, two LP solves per instance, makes budget training work on PMOCO's benchmark in both architectures. The paper's rule becomes: "condition on a parameter that spreads over the front". tchI (direction from the ideal point) and the front-range budget are two instances of it. |
> | B fails but A partly helps | Coverage explains part of it. Something else is left in the r1 direction, for example the end of the z2 range, where the budget nearly equals the single-objective optimum of z2. The next step is to look at where the worst r1 budgets sit. |
> | B4 fails | The new range trades off against what worked on our law. Keep `unit` there, and report the range as law-dependent. |

### `preregistration/design6A.md` (written 2026-12-08; run started 2026-12-08)

Section 0, "Why this round", item 1 (line 12):

> 1. **Seed parity.** PMOCO's from-scratch `tch` and `tchI` controls have 3 seeds; everything else has 5.

Section 4, "Runs and pre-stated predictions", opening line (line 129):

> `summarise6.py` prints each prediction with HELD or NOT HELD. "Seeds" means at least 4/5.

Section 4, "Item 1: seed parity on PMOCO's knapsack (GPU)" (lines 133-143):

> **Runs.** PMOCO from scratch, `tch` and `tchI`, seeds 3 and 4, 160k steps, exactly as round 4. One evaluation then
> scores the following on the same 40 KP50 instances:
> - `tch-sc` and `tchI-sc`, seeds 0-4;
> - round 5's `budR-sc` and `penR-sc`, seeds 0-4;
> - the published model.
>
> - **P1a.** `tchI-sc` sel beats the sweep both ways on at least 4/5 seeds (round 4: 3/3).
> - **P1b.** `tchI-sc` greedy (PMOCO's own protocol) beats the sweep both ways on at least 4/5 seeds (round 4: 3/3).
> - **P1c.** `tch-sc` greedy beats the sweep both ways on at most 1/5 seeds (round 4: 0/3).
> - **P1d.** `tch-sc` sel worst r1 is at least 3 points above `tchI-sc` sel (round 4: 18.0 vs 13.0).
> - Indicative: `budR-sc` vs `tchI-sc` sel worst r1 (round 5: 15.9 vs 13.0).

Section 5, "What the outcomes mean" (row P1a to P1d) (lines 190-192):

> | outcome | reading |
> |---|---|
> | P1a-P1d hold | The knapsack ordering is seed-robust: tchI > budR > tch in r1, and the published-style tch never beats the sweep under PMOCO's own protocol. |

### `preregistration/design8A.md` (written 2026-12-10; run started 2026-12-10)

Section 3, "Items", item 1 (lines 66-69):

> 1. **Re-scoring (cheap).** EMNH and NHDE-P on KP50 and TSP13 again, exactly as round 7, now storing every raw answer;
>    the summary scores each run both ways (round-7 scoring and snapped) from the same answers. Our PMOCO-law knapsack
>    models (round 4 `kpm_{ws,tchI,bud,pen}`, round 5 `kpmR_{bud,pen}`, 15k steps, 5 seeds) re-evaluated with `--snap 1e-4`
>    (the unsnapped scores are kept beside them, keys `~raw`).

Section 6, "Predictions (stated before the run; checked by summarise8.py)": R1e (R1a to R1d concern EMNH and NHDE-P, see `../published_solvers/PREDICTIONS.md`) (lines 118, 123-124):

> Item 1 (re-scoring, KP50 and TSP13):
>
> - **R1e.** Our PMOCO-law models (tchI; bud over the front range), sel: snapping lowers worst regret by at least 1 point
>   in at least one direction, for each.

Section 7, "What the outcomes mean for the paper", first item (lines 147-149):

> - R1 held: Table 1, tab:E1b and the E6 "Ours" rows are replaced by the snapped numbers, and the "4 to 9 times" sentence
>   becomes whatever the snapped ratios give (likely "3 to 9 times"). R1d failing would weaken that sentence and the
>   abstract has to say it differently.

## Outcome as reported in the paper

The sentences below are quoted from the text of the paper (line breaks removed; the text extraction writes subscripts on the line, so K_N appears as KN and r_st as rst). They are pointers, not a complete account: see the sections and tables named above. Section 7.7 of the paper collects the predictions that failed.

- Section 7.3, "A published solver: PMOCO":

  > The control reproduces the published model. In the sel view it already beats the sweep in both directions on 4 of 5 seeds, but narrowly: 18.4/17.6% against 18.5/20.1%, a margin of 0.1 points in r1. The clean contrast is PMOCO’s own greedy protocol, where the control beats the sweep on 0 of 5 seeds.

- Section 7.3:

  > Moving the Tchebycheff reference point to the LP-estimated ideal point, the LP bound of each objective (two LP solves per instance), is a one-line change to the loss, which also divides each objective by that bound and adds a small augmentation term (Appendix F). It more than doubles unsupported recall, lifts hypervolume above the exact sweep’s, and beats the sweep in both directions on 5 of 5 seeds in the greedy protocol, and by a wide margin in the sel view (13.3/13.9%).

- Section 7.3:

  > Budgets need one more change. Drawn from [0, U2], they beat the sweep in r2 on every run but in both directions on only 1 of 8, in PMOCO and in our model alike, so the architecture is not the cause. Lemma 20 explains why: only 23% of those conditions land on the front. Drawn from the front’s range, budgets beat the sweep in both directions on 5 of 5 seeds (previously 0 of 3), and a 30k-step fine-tune of the published model is enough (4 of 5 seeds for bud, 5 of 5 for pen; Table 9). Ideal-point Tchebycheff remains the strongest fix on knapsack. It is about 3 points better than budgets in r1, and the only fix that wins on most seeds in PMOCO’s greedy protocol (5 of 5, against 1 of 5 for budgets). Both fixes follow the same rule: spread the conditions over the front.

- Appendix G.2, "Budget range on PMOCO":

  > Re-scoring the old checkpoints over the front range, without retraining, lowers the worst r1 regret by 3–5 points but leaves the failures at the top of the range; retraining removes most of them (budgets with no feasible answer fall from 39 to 22 for bud and from 100 to 22 for pen). On the knapsack law of Section 7.3 the new range does no harm.
