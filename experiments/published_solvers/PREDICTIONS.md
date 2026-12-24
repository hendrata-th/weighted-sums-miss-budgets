# published_solvers: what was stated before each run
**Paper:** Section 7.1 "Published solvers miss unsupported points", Tables 2, 3 and 4; Appendix F.2 "Matching float32 values"; Appendix G.2 "Published checkpoints in three views".

This file collects what the design documents said about this experiment before each batch of runs: the questions, and the predictions with their thresholds. Every block quote is a verbatim extract from the scrubbed documents in [`preregistration/`](../../preregistration/README.md); the line numbers are those of the files there, and `[removed: ...]` marks a redaction. The quotes were not edited after the runs; only this compilation is new. Outcomes are not judged here. The last section points to where the paper reports them.

`design7A.md` states P3a to P3c (EMNH and NHDE-P at n = 50 and on TSP). `design8A.md` states R1a to R1d (the same runs after the float32 matching fix) and S1 to S5 (published solvers and NSGA-II at n = 100 and 200). In `design6A.md` the one prediction about a published checkpoint is T1, on TSP. Earlier batches scored PMOCO's published KP50 model as a reference row without a prediction about it.

## Batches that ran this experiment

| Design document | Written | Run started | Run finished | What it ran for this experiment |
|---|---|---|---|---|
| [`design6A.md`](../../preregistration/design6A.md) | 2026-12-08 (stated in the document) | 2026-12-08 | 2026-12-08 | PMOCO's published KP50 model and its published TSP20 model (zero-shot at n = 13), scored against exact fronts beside the retrained arms |
| [`design7A.md`](../../preregistration/design7A.md) | 2026-12-09 (stated in the document) | 2026-12-09 | 2026-12-09 | EMNH and NHDE-P, each with its own pretrained model and test protocol, on the same 40 KP50 and 40 TSP13 instances |
| [`design8A.md`](../../preregistration/design8A.md) | 2026-12-10 (stated in the document) | 2026-12-10 | 2026-12-10 | The same EMNH and NHDE-P runs with every raw answer stored and scored both ways; PMOCO, EMNH, NHDE-P and NSGA-II at n = 100 and 200 |

"Round" in the quotes means batch. The sources of the dates are explained in [`preregistration/README.md`](../../preregistration/README.md).

## Stated before the runs

### `preregistration/design6A.md` (written 2026-12-08; run started 2026-12-08)

Section 4, "Item 2: PMOCO on bi-objective TSP with exact fronts (GPU)": T1 (the rest of the item is in `../tsp13/PREDICTIONS.md`) (lines 157-158):

> - **T1.** The published model and the `ws` arms (PMOCO's actual TSP loss) reach at most 15% of the unsupported points
>   per condition (greedy and sel), and beat the sweep both ways on at most 1/5 seeds.

### `preregistration/design7A.md` (written 2026-12-09; run started 2026-12-09)

Section 0, "Why this round", item 3 (lines 17-18):

> 3. **Only PMOCO has been scored by per-budget regret.** EMNH and NHDE-P (Chen et al., NeurIPS 2023) are the
>    natural next two. Both have public code and pretrained knapsack and TSP models.

Section 0, previews (row for NHDE-P) (lines 20, 22-23, 30):

> Previews computed while packaging (not predictions; they set the predictions below):
>
> | what | value |
> |---|---|
> | NHDE-P, 3 instances | KP50 r1/r2 17.3/10.0 vs exact sweep 20.8/20.1; TSP13 11.6/8.7 vs 27.4/17.7; unsupported recall 14% / 22% |

Section 5, "Item 3: EMNH and NHDE-P on the exact fronts (GPU)" (lines 166-178):

> `published/pub_eval.py` runs each method with its own pretrained model and its own test protocol. It uses the same
> 40 KP50 instances (PMOCO's) and the same 40 TSP13 instances as rounds 4-6, with exact fronts. Scoring is
> `kp_learn.metrics`, exactly as for PMOCO.
>
> - **EMNH**: its hierarchical per-weight fine-tuning (MODE 2 of its code), then POMO rollouts for 101 weights.
>   - `sel` = the rollout its weighted sum picks per weight (what EMNH returns).
>   - `arch` = the envelope of every rollout.
>   - On TSP the published model is n = 20 and is fine-tuned on random n = 13 instances, which is its protocol.
> - **NHDE-P**: its tester with 40 preferences (the default). It returns an archive (`sel`).
> - PMOCO's published numbers from rounds 4 and 6 are printed alongside (`published/ref/pmoco_published.json`):
>   - KP50: greedy worst r1/r2 24.3/22.7, HV 0.949;
>   - TSP13: 16.0/15.4, HV 0.978;
>   - exact sweep: 18.5/20.1 (HV 0.973) and 24.6/22.8 (HV 0.959).

Section 6, "Predictions (stated before the run; summarise7.py prints HELD / NOT HELD)" (rows P3a to P3c) (lines 182-183, 194-196):

> | id | prediction |
> |---|---|
> | P3a | NHDE-P beats the exact sweep's worst regret in both directions on both KP50 and TSP13. |
> | P3b | EMNH's returned set (weighted-sum selection) is no better than the exact sweep (worst r1 and r2 within 1 point, or worse) on both problems. |
> | P3c | Unsupported recall: NHDE-P >= 10% and EMNH's returned set <= 5%, on both problems. |

Section 6, "What each outcome means for the paper" (lines 198, 208-209):

> **What each outcome means for the paper.**
>
> - **P3a-P3c held:** per-budget regret separates published solvers that differ in how they select answers, the
>   "standard yardstick hides it" point with two more methods.

### `preregistration/design8A.md` (written 2026-12-10; run started 2026-12-10)

Section 1, "Why this round" (lines 7-13):

> 1. **Scale.** Every published-solver number in the draft is on KP50 and TSP13. Neural MOCO papers report KP100 and KP200,
>    and a reviewer will ask whether the gap survives there. Exact fronts at those sizes turned out to be cheap (section 2),
>    so we can score the published models of those sizes, NSGA-II and our fixes against exact fronts.
> 2. **A scoring bug, found while packaging [removed: workflow note].** EMNH and NHDE-P report float32 objective values. Round 7 compared
>    them with the float64 exact fronts at tolerance 1e-9, so a Pareto value found exactly usually counted as a miss (and
>    could miss its own budget). The same holds for our own knapsack model on PMOCO's law (`kp_learn.py evalpm`).
>    Item 1 re-scores all of it.

Section 2, "Facts found while packaging (not predictions)" (lines 17-30, 32-44, 51-62):

> **Exact fronts.** NHDE ships 200 test instances per size (`NHDE-P/MOKP/POMO/data/testdata_kp_size{100,200}.pt`, MIT; the
> same law as PMOCO: weights and values U[0,1], capacity 25). The 3-D dominance DP (`kp_exact.py`) gives the exact front
> of the first 40 in about 2 s (n = 100) and 20 to 50 s (n = 200) per instance. They are shipped as
> `pmoco/kp100_fronts.json` and `pmoco/kp200_fronts.json`, and `run_all8.sh` checks them against NHDE's files.
>
> | | Pareto values / instance | unsupported | exact sweep worst r1 / r2 | exact sweep HV ratio |
> |---|---|---|---|---|
> | KP50 (PMOCO's 40) | 46 | 77.8% | 18.5 / 20.1% | 0.973 |
> | KP100 (NHDE's first 40) | 145 | 87.0% | 13.9 / 12.2% | 0.984 |
> | KP200 (NHDE's first 40) | 334 | 91.4% | 9.8 / 9.7% | 0.988 |
>
> More of the front is unsupported as n grows, but the exact sweep's worst regret, in units of the front's range, falls.
> The gaps between supported points get narrower relative to the range. So the question at scale is whether the solvers
> people use come anywhere near the exact sweep, not how large the sweep's own gap is.
>
> **The float32 bug, measured (NHDE-P on CPU here, 40 instances).**
>
> | | sup recall | uns recall | worst r1 / r2 |
> |---|---|---|---|
> | KP50, round-7 scoring | 50.2% | 14.2% | 16.4 / 13.3 |
> | KP50, snapped | 76.0% | 23.7% | 14.9 / 12.1 |
> | TSP13, round-7 scoring | 83.7% | 37.7% | 9.0 / 10.5 |
> | TSP13, snapped | 99.7% | 61.5% | 7.9 / 7.4 |
>
> The fix (`kp_learn.snap`) replaces an answer by the exact Pareto value within 1e-4 in max-norm. The float32 error is at
> most 5e-6 at n = 50 and 3e-5 at n = 200, and the smallest gap between two Pareto values of any test instance is 1.9e-3
> (n = 50), 1.2e-3 (n = 100) and 2.5e-4 (n = 200). So the rule is unambiguous. On the NHDE-P runs every answer was either
> within 1e-5 of a Pareto value or more than 1e-3 away, except one answer that is genuinely 8.5e-4 below one.
>
> **Previews seen while packaging.**
> - NHDE-P on KP100, snapped: supported 68%, unsupported 18%, worst 8.5 / 7.5 against the sweep's 13.9 / 12.2.
> - PMOCO's published KP100 model, greedy, on 5 instances: worst 17.5 / 16.3 against the sweep's 13.7 / 11.1 on those 5.
> - NSGA-II (run here, all 40 instances):
>
> | settings | KP50 | KP100 | KP200 |
> |---|---|---|---|
> | pop 100 x 400 | 10.1 / 8.8 | 29.8 / 34.3 | 48.5 / 46.9 |
> | pop 200 x 1000 | 1.6 / 2.2 | 18.3 / 21.2 | 37.5 / 34.5 |
>
>   At n = 200, 40k evaluations do not reach the ends of the front. The pop 200 x 5000 runs had not been seen when the
>   predictions were written.

Section 3, "Items", items 1 to 3 (lines 66-73):

> 1. **Re-scoring (cheap).** EMNH and NHDE-P on KP50 and TSP13 again, exactly as round 7, now storing every raw answer;
>    the summary scores each run both ways (round-7 scoring and snapped) from the same answers. Our PMOCO-law knapsack
>    models (round 4 `kpm_{ws,tchI,bud,pen}`, round 5 `kpmR_{bud,pen}`, 15k steps, 5 seeds) re-evaluated with `--snap 1e-4`
>    (the unsnapped scores are kept beside them, keys `~raw`).
> 2. **Published solvers at n = 100 and 200**, each with its own published model of that size and its own protocol:
>    PMOCO (greedy = its protocol, 101 preferences; sel and arch over n samples per preference), EMNH (sel, arch), NHDE-P.
> 3. **NSGA-II** at n = 50, 100, 200 with pop 100 x 400, 200 x 1000 and 200 x 5000 (pymoo; skipped if the venv has no
>    pymoo; [removed: workflow note]).

Section 5, "How the summary scores" (lines 112-114):

> Worst = anchored worst per-budget regret averaged over the 40 instances (as in round 7 and tab:E1b). A model or seed
> *beats* the exact sweep if its worst regret is lower in both directions. Recall = share of the front's supported or
> unsupported values that some answer reaches. Fine-tuned rows are means over seeds, with the number of seeds that beat.

Section 6, "Predictions (stated before the run; checked by summarise8.py)": items 1 to 3 (R1e concerns our own model, see `../knapsack_pmoco_kp50/PREDICTIONS.md`) (lines 118-124, 126-132):

> Item 1 (re-scoring, KP50 and TSP13):
> - **R1a.** Snapping raises the KP50 supported recall of NHDE-P sel and EMNH sel by at least 15 points each.
> - **R1b.** NHDE-P sel, snapped, beats the exact sweep in both directions on KP50 and on TSP13.
> - **R1c.** EMNH sel: snapping lowers its KP50 worst regret by at least 1 point in both directions.
> - **R1d.** Snapped, the supported/unsupported recall ratio is at least 3 for EMNH sel and NHDE-P sel on KP50.
> - **R1e.** Our PMOCO-law models (tchI; bud over the front range), sel: snapping lowers worst regret by at least 1 point
>   in at least one direction, for each.
>
> Items 2-3 (published solvers and NSGA-II at scale):
> - **S1.** PMOCO's published model, greedy (its own protocol), loses to the exact sweep in at least one direction at both
>   n = 100 and n = 200.
> - **S2.** The supported/unsupported recall ratio is at least 3 for PMOCO greedy, EMNH sel and NHDE-P sel at n = 100 and 200.
> - **S3.** NHDE-P sel beats the exact sweep in both directions at n = 100 and 200.
> - **S4.** EMNH sel does not beat the exact sweep in both directions at n = 200.
> - **S5.** NSGA-II with pop 200 x 5000 loses to the exact sweep in at least one direction at n = 200.

Section 7, "What the outcomes mean for the paper" (lines 147-153, 156-157):

> - R1 held: Table 1, tab:E1b and the E6 "Ours" rows are replaced by the snapped numbers, and the "4 to 9 times" sentence
>   becomes whatever the snapped ratios give (likely "3 to 9 times"). R1d failing would weaken that sentence and the
>   abstract has to say it differently.
> - S1 + S2 held: the measurement claim ("published solvers find supported points several times more often, and the
>   standard yardstick hides it") holds at the sizes those papers report.
> - S3 held: NHDE-P, which already conditions on the front's geometry, is the published method that closes the gap; the
>   paper says so, and our contribution there is the explanation (coverage lemma), not a new method.
>
> - The sweep's own gap shrinks with n in range units (section 2). The paper should report this plainly: the unsupported
>   share rises, the exact sweep's worst regret falls, and practical solvers sit far above both.

## Outcome as reported in the paper

The sentences below are quoted from the text of the paper (line breaks removed; the text extraction writes subscripts on the line, so K_N appears as KN and r_st as rst). They are pointers, not a complete account: see the sections and tables named above. Section 7.7 of the paper collects the predictions that failed.

- Section 7.1:

  > All three neural solvers find supported points 3 to 6 times more often than unsupported ones at n = 50, and 3.5 to 11 times more often at n = 100 and 200 (Table 4).

- Section 7.1:

  > EMNH keeps, for each weight, the rollout that its weighted sum prefers, so what it returns stays close to a sweep. Its unsupported recall is 13–17%, and its worst regrets are only 2.5 to 3.7 points below the exact sweep’s, although its hypervolume is higher on both problems. NHDE-P returns a diverse archive and beats the sweep in both directions on both problems, by 4 to 17 points. PMOCO’s knapsack model loses to the sweep in its own protocol (Section 7.3).

- Section 7.1, "At 100 and 200 items":

  > With size, the ratio of supported to unsupported recall rises from 6 to 9 for PMOCO and from 6 to 11 for EMNH. It stays between 3 and 4 for NHDE-P, and between 1.0 and 1.3 for NSGA-II. More of the front is unsupported (87% and 91%), yet the exact sweep’s worst regret falls, from 18.5/20.1% at n = 50 to 13.9/12.2% and 9.8/9.7%, because the gaps between supported points shrink relative to the front’s range. PMOCO’s published models still lose to the sweep in both directions at both sizes in their own protocol, and EMNH’s returned set is within a point of it at n = 200. NHDE-P beats the sweep at every size, by more than half at n = 200, and so does every archive of rollouts.

- Section 7.7:

  > Twice we predicted that EMNH’s returned set would not beat the sweep, and twice it did by a small margin, the second time at n = 200 by 0.6 and 0.5 points.

- Appendix F.2, "Matching float32 values":

  > Without it, a Pareto value found exactly counts as a miss: for EMNH’s returned set on KP50, supported recall is 55% unmatched and 82% matched.

- Appendix G.2, "Published checkpoints in three views":

  > On KP50 the published model is worse than the exact sweep in its own protocol and matches it only once every sample is kept.
