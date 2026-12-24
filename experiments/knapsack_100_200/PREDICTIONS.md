# knapsack_100_200: what was stated before each run
**Paper:** Section 7.3 "At 100 and 200 items"; Appendix G.1, Tables 13 and 14.

This file collects what the design documents said about this experiment before each batch of runs: the questions, and the predictions with their thresholds. Every block quote is a verbatim extract from the scrubbed documents in [`preregistration/`](../../preregistration/README.md); the line numbers are those of the files there, and `[removed: ...]` marks a redaction. The quotes were not edited after the runs; only this compilation is new. Outcomes are not judged here. The last section points to where the paper reports them.

`design8A.md` states F1 to F6 and Z1 (fine-tuned fixes and zero-shot transfer). `design9A.md` states 15 predictions for the 30k-step follow-up: A1 to A4, L1 to L7 with L4b, M1, Z2a and Z2b. The predictions of `design8A.md` about published solvers at these sizes (S1 to S5) are in `../published_solvers/PREDICTIONS.md`.

## Batches that ran this experiment

| Design document | Written | Run started | Run finished | What it ran for this experiment |
|---|---|---|---|---|
| [`design8A.md`](../../preregistration/design8A.md) | 2026-12-10 (stated in the document) | 2026-12-10 | 2026-12-10 | PMOCO's published KP100 and KP200 models fine-tuned with `tchI`, `budR` and the control `tch` (10k steps at n = 100, 5k at n = 200); KP50-trained models scored zero-shot |
| [`design9A.md`](../../preregistration/design9A.md) | 2026-12-10 (stated in the document) | 2026-12-11 | 2026-12-11 | 30k-step fine-tunes, training conditions packed near the ends of the front, three sets of evaluation conditions, and zero-shot transfer at other capacities |

"Round" in the quotes means batch. The sources of the dates are explained in [`preregistration/README.md`](../../preregistration/README.md).

## Stated before the runs

### `preregistration/design8A.md` (written 2026-12-10; run started 2026-12-10)

Section 1, "Why this round", item 1 (lines 7-9):

> 1. **Scale.** Every published-solver number in the draft is on KP50 and TSP13. Neural MOCO papers report KP100 and KP200,
>    and a reviewer will ask whether the gap survives there. Exact fronts at those sizes turned out to be cheap (section 2),
>    so we can score the published models of those sizes, NSGA-II and our fixes against exact fronts.

Section 2, "Facts found while packaging (not predictions)": exact fronts and previews (lines 17-30, 51-62):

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

Section 3, "Items", items 4 and 5 (lines 74-80):

> 4. **The fixes at scale.** PMOCO's published KP100 and KP200 models fine-tuned with `tchI` (Tchebycheff from the ideal
>    point) and `budR` (budgets over the front's range), plus the control `tch` (PMOCO's own loss, same steps).
>    n = 100: 10k steps, batch 64, checkpoints at 2k and 5k; tchI and budR 5 seeds, tch 3 seeds.
>    n = 200: 5k steps, batch 32, checkpoint at 2k; 3 seeds each. 100 rollouts per instance in training.
>    Every checkpoint is scored on the exact fronts (greedy, sel, arch).
> 5. **Zero-shot transfer.** The KP50-trained PMOCO `tchI` (round 4 seeds 0-2 + round 6 seeds 3-4) and `budR` (round 5)
>    from-scratch models at 160k steps, scored at n = 100 and 200.

Section 5, "How the summary scores" (lines 112-114):

> Worst = anchored worst per-budget regret averaged over the 40 instances (as in round 7 and tab:E1b). A model or seed
> *beats* the exact sweep if its worst regret is lower in both directions. Recall = share of the front's supported or
> unsupported values that some answer reaches. Fine-tuned rows are means over seeds, with the number of seeds that beat.

Section 6, "Predictions (stated before the run; checked by summarise8.py)": items 4 and 5 (lines 134-143):

> Items 4-5 (fixes at scale):
> - **F1.** tchI fine-tune, sel: beats the exact sweep in both directions on at least 4 of 5 seeds at n = 100.
> - **F2.** tchI fine-tune, sel: at least 2 of 3 seeds at n = 200.
> - **F3.** budR fine-tune, sel: at least 4 of 5 seeds at n = 100 and at least 2 of 3 at n = 200.
> - **F4.** The control (PMOCO's own loss, same fine-tune), greedy: beats the sweep in both directions on at most 1 seed at
>   each size, so the gain comes from the loss and not from extra training.
> - **F5.** tchI fine-tune, greedy: at least twice the unsupported recall of PMOCO's published model (greedy) at both sizes.
> - **F6.** tchI fine-tune, archive: within 1 point of NHDE-P sel, or better, in both directions at n = 100 and 200.
> - **Z1.** KP50-trained tchI (from scratch), zero-shot at n = 100, greedy: beats PMOCO's published KP100 model (greedy) in
>   both directions on at least 3 of its 5 seeds.

Section 7, "What the outcomes mean for the paper" (lines 154-157):

> - F1-F4 held: the "one-line change" claim holds at n = 100 and 200, not only on KP50. F4 failing (the control also wins)
>   would mean extra training alone closes the gap at scale, and the E6 claim must be limited to KP50.
> - The sweep's own gap shrinks with n in range units (section 2). The paper should report this plainly: the unsupported
>   share rises, the exact sweep's worst regret falls, and practical solvers sit far above both.

### `preregistration/design9A.md` (written 2026-12-10; run started 2026-12-11)

Section 1, "Why this round" (lines 7-17):

> Round 8 left one open cell: at n = 200 items, no fine-tune (tchI, budR; 5k steps) beat the exact weighted-sum sweep,
> and the draft now says so in the scope sentence, in tab:E6b and in the limitations. The post-hoc diagnosis (in the
> draft, labelled post hoc) was that the fine-tunes are fine in the middle of the front and fail at its ends: their
> worst budget sits at 97 to 98% of the range, and over the first 95% of the range tchI sel scores 5.3 / 5.7 against the
> sweep's 8.6 / 8.5. This round tests that diagnosis with stated predictions and tries the two obvious fixes:
>
> 1. **More training** (30k steps instead of 5k at n = 200; 30k instead of 10k at n = 100).
> 2. **End-weighted training conditions** (arcsine sampling, more training conditions near both ends of the front).
>
> It also checks a third candidate that turns out not to be one (section 2): denser evaluation conditions near the ends.
> And it tests round 8's other loose end: why the KP50-trained models collapse zero-shot at n = 200 but not at n = 100.

Section 2, "Facts found while packaging (not predictions)": the conclusion drawn from round 8's stored answers (lines 37-38):

> So the problem is the extreme answer itself, not the gaps between conditions. Packing more conditions near the ends
> should not help (predictions A1 and A2 say so). Item 1 checks this on round 8's checkpoints because it costs minutes.

Section 3, "Items" (lines 58-73):

> 1. **Spacing check (minutes).** Round 8's final fine-tunes (n = 100: 10k steps, tchI and budR 5 seeds, tch 3 seeds;
>    n = 200: 5k steps, 3 seeds each) and PMOCO's published model re-scored under three condition sets: uniform 101
>    (round 8's), arcsine 101 (t_j = sin^2(pi j / 200), same count, packed near both ends: 13 of the 101 conditions fall
>    in the first 4% of the condition range instead of 5), and uniform 201.
> 2. **Long fine-tunes.** PMOCO's published model of each size fine-tuned for 30k steps (`ftL`), learning rate 1e-4,
>    checkpoints at 5k, 10k and 20k, 100 rollouts per instance, as in round 8.
>    - n = 200 (batch 32): tchI, budR, tchIe, budRe and the control tch, seeds 0-2 (15 runs).
>    - n = 100 (batch 64): tchI and tchIe seeds 0-4, the control tch seeds 0-2 (13 runs). budR is left out at n = 100
>      because it already beat the sweep on 5 of 5 seeds at 10k.
>    - `tchIe` / `budRe` = tchI / budR with the training condition drawn as sin^2(pi U / 2), U uniform (the arcsine
>      law, density 1 / (pi sqrt(c (1 - c)))): about 13% of training conditions fall within 0.04 of each end (26% in all), against 4% (8%).
> 3. **Learning curves.** Every round-9 checkpoint (5k, 10k, 20k, 30k) scored on the exact fronts with uniform 101 and
>    arcsine 101 conditions (greedy, sel, arch).
> 4. **Capacity test.** The KP50-trained from-scratch models of round 8's zero-shot item (tchI: round 4 seeds 0-2 and
>    round 6 seeds 3-4; budR: round 5 seeds 0-4; 160k steps) and PMOCO's published model of the same size, scored on KP100
>    at capacity 12.5 and on KP200 at capacity 50 (uniform 101).

Section 5, "How the summary scores" (lines 107-114):

> As in round 8: worst = anchored worst per-budget regret, % of the front's range, averaged over the 40 instances, then
> over seeds; a seed *beats* the exact sweep if its worst regret is lower in both directions. New columns, all computed
> from the stored answers:
> - **in95**: the same worst regret over budgets in the first 95% of the range only (r1: budgets below 95% of the z2
>   range; r2: likewise for z1). This is round 8's post-hoc interior number, now in every row.
> - **short**: how far the answers stop short of the z1 end and of the z2 end, % of the range (0 = the end is reached).
> - **ends**: distinct answers within 5% of each end (the sweep line gives the exact front's count there: 41 and 41 of
>   334 at n = 200).

Section 6, "Predictions (stated before the run; checked by summarise9.py)" (the whole section) (lines 118-143):

> Item 1 (spacing, round 8's checkpoints):
> - **A1.** Spacing alone does not fix the end: arcsine 101 changes the worst regret of round 8's tchI and budR fine-tunes
>   (sel, n = 200) by less than 2 points in each direction, compared with uniform 101.
> - **A2.** Nor do more conditions: uniform 201 changes them by less than 2 points in each direction.
> - **A3.** Arcsine spacing does not hurt the middle: in95 rises by at most 1 point (tchI and budR sel, n = 200, both
>   directions).
> - **A4.** With arcsine spacing, PMOCO's published model (greedy and sel) still loses to the sweep, and the control (tch)
>   beats it on at most 1 seed, at n = 100 and 200.
>
> Items 2-3 (long and end-weighted fine-tunes; uniform 101 unless stated):
> - **L1.** tchI at 30k, sel: beats the exact sweep in both directions on at least 2 of 3 seeds at n = 200.
> - **L2.** budR at 30k, sel: at least 2 of 3 seeds at n = 200.
> - **L3.** The control tch at 30k (greedy and sel) beats the sweep on at most 1 seed at n = 100 and at n = 200.
> - **L4.** tchIe beats tchI at n = 200 (30k, sel) on worst regret in both directions, with in95 within 1 point of tchI's.
> - **L4b.** budRe lowers budR's worst r1 at n = 200 (30k, sel) by at least 2 points, with r2 not worse by more than 1.
> - **L5.** tchI at 30k, sel: beats the sweep on at least 4 of 5 seeds at n = 100 (round 8 at 10k: 3 of 5).
> - **L6.** The better of the tchI and tchIe archives at 30k is within 1 point of NHDE-P sel at n = 200 (3.7 / 4.3), or
>   better, in both directions.
> - **L7.** tchI sel worst r1 at n = 200 falls by at least 3 points from 5k to 30k steps.
> - **M1.** End coverage drives the worst regret at n = 200: over every tchI / tchIe / budR / budRe seed and checkpoint
>   (sel, uniform 101, round 8's included), the Spearman correlation of worst r1 with the z2-end shortfall is at least
>   0.6, and likewise for worst r2 with the z1-end shortfall.
>
> Item 4 (capacity):
> - **Z2a.** KP50-trained tchI (greedy) collapses on KP100 at capacity 12.5: HV ratio below 0.9 on at least 3 of 5 seeds.
> - **Z2b.** It does not collapse on KP200 at capacity 50: HV ratio at least 0.97 on at least 3 of 5 seeds.

Section 7, "What the outcomes mean for the paper" (lines 147-162):

> - **M1 held**: the end-coverage diagnosis in the E6 paragraph at 100 and 200 items stops being post hoc. The draft can
>   say that the learned fixes fail at n = 200 only at the ends of the front, with the pre-stated test as evidence.
> - **A1-A3 held**: a reviewer's first suggestion (evaluate at more or better-placed preferences) is answered in one
>   sentence: the extreme answers themselves stop short, so spacing does not help.
> - **L1 or L2 held** (with L3): the fixes hold at n = 200 given longer training. tab:E6b gets the 30k rows, the scope
>   sentence and the n = 200 limitation shrink, and the "loss, not compute" argument (L3) carries over.
> - **L1 and L2 fail, L4 or L4b holds**: end-weighted training is the missing ingredient, which the method section
>   should then use at every size (a cheap change). We would re-run n = 50/100 with it later.
> - **All of L1, L2, L4, L4b fail**: n = 200 stays open in the paper, as now. We report the in95 result as the honest
>   middle-of-the-front statement and keep the limitation.
> - **L6 held**: our archive matches the strongest published solver at n = 200, which strengthens the E6 n = 200 paragraph.
> - **Z2a and Z2b held**: zero-shot transfer across sizes fails when the capacity ratio changes, not because of the item
>   count. One sentence in E6 (and a caution in the limitations: these models do not transfer across constraint
>   tightness). If Z2a fails and Z2b holds, item count and ratio both matter; if Z2b fails, the ratio story is wrong.
>   PMOCO's published model of the same size is scored at the new capacity too: if it also drops, no model of this kind
>   transfers across constraint tightness, and the sentence is about the architecture, not about our training.

## Outcome as reported in the paper

The sentences below are quoted from the text of the paper (line breaks removed; the text extraction writes subscripts on the line, so K_N appears as KN and r_st as rst). They are pointers, not a complete account: see the sections and tables named above. Section 7.7 of the paper collects the predictions that failed.

- Section 7.7:

  > At 100 and 200 items (Section 7.3 and Appendix G.1) we predicted that the fine-tuned fixes would beat the sweep on most seeds at both sizes. They did at n = 100 for budgets (5 of 5) but not for tchI (3 of 5, against the 4 we predicted), and not at all at n = 200 after 5k steps. We also predicted that tchI’s archive would come within a point of NHDE-P; it trails by 1.1–1.4 points at n = 100 and by more at n = 200. Of the 15 predictions stated before the 30k-step follow-up (Appendix G.1), 10 held, including the end diagnosis and both capacity predictions. The 5 that failed are these: with uniform conditions, tchI and the budget loss did not beat the sweep on most seeds at n = 200 in the sel view (1 and 0 of 3); training on end-packed conditions did not lower the worst regret of either at n = 200; and tchI’s archive stayed about 5 points behind NHDE-P in r1 rather than within 1.

- Appendix G.1:

  > At n = 100, in the sel view, the budget loss beats the exact sweep in both directions on 5 of 5 seeds and tchI on 3 of 5, while the control beats it on none. Unsupported recall rises from 3.8% for the control to 11–15%.

- Appendix G.1:

  > After the run we computed one diagnostic, the worst regret over budgets in the first 95% of each range. There tchI’s sel view at n = 200, with PMOCO’s 101 conditions, scores 5.3/5.7%, against 8.6/8.5% for the sweep and 11.9/11.9% for the control.

- Appendix G.1:

  > The KP50-trained tchI models of Table 9, applied at n = 100, beat PMOCO’s published KP100 model in its own greedy protocol in both directions on all 5 seeds. At n = 200, where the capacity is a quarter of the total weight rather than half, they collapse (HV ratio 0.65–0.84). The follow-up shows that the capacity share, not the size, is the cause.

- Appendix G.1:

  > A follow-up tested this with 15 predictions stated before the run, of which 10 held (Section 7.7).

- Appendix G.1:

  > Over every tchI and budget seed and checkpoint, the worst regret ranks with the shortfall at the end (Spearman 0.74 and 0.73; we predicted at least 0.6). Longer training helps but does not suffice. After 30k steps tchI’s worst r1 falls from 14.3 to 9.9%, yet in the sel view it beats the sweep in both directions on 1 of 3 seeds, and the budget loss on none.

- Appendix G.1:

  > Scored with end-packed conditions, the same 30k-step models beat the sweep on 3 of 3 seeds (budgets) and 2 of 3 (tchI). The same re-scoring changed the 5k-step models by under 2 points, because their answers had not reached the end. Training on end-packed conditions does not help at n = 200 and changes little at n = 100 (Table 14).

- Appendix G.1:

  > The KP50-trained models were trained with a capacity of half the expected total weight. As predicted, they collapse on KP100 instances with the capacity halved to 12.5 (greedy HV ratio 0.73–0.87 for tchI, below 0.9 on all 5 seeds) and transfer to KP200 instances with the capacity doubled to 50 (0.975–0.983).

- Appendix G.1:

  > We report the 30k checkpoint, the one named in the predictions.
