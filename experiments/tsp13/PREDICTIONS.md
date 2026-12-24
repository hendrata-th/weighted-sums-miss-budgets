# tsp13: what was stated before each run
**Paper:** Section 7.5 "Bi-objective TSP with exact fronts", Table 11; Appendix G.2 "TSP from scratch".

This file collects what the design documents said about this experiment before each batch of runs: the questions, and the predictions with their thresholds. Every block quote is a verbatim extract from the scrubbed documents in [`preregistration/`](../../preregistration/README.md); the line numbers are those of the files there, and `[removed: ...]` marks a redaction. The quotes were not edited after the runs; only this compilation is new. Outcomes are not judged here. The last section points to where the paper reports them.

`design6A.md` states four predictions, T1 to T4. It lists previews that were computed before the predictions were written; they are quoted with them.

## Batches that ran this experiment

| Design document | Written | Run started | Run finished | What it ran for this experiment |
|---|---|---|---|---|
| [`design6A.md`](../../preregistration/design6A.md) | 2026-12-08 (stated in the document) | 2026-12-08 | 2026-12-08 | PMOCO on bi-objective TSP at n = 13 with five losses: fine-tuned from the published TSP20 model (30k steps) and trained from scratch (100k steps), 5 seeds each, and the published model zero-shot; 40 instances with exact fronts |

"Round" in the quotes means batch. The sources of the dates are explained in [`preregistration/README.md`](../../preregistration/README.md).

## Stated before the runs

### `preregistration/design6A.md` (written 2026-12-08; run started 2026-12-08)

Section 0, "Why this round", item 2 (lines 13-14):

> 2. **Breadth.** All learned results are on graphs and one knapsack benchmark. PMOCO's flagship benchmark is the
>    bi-objective TSP. At n = 13 its exact front can be enumerated (13 s per instance), so every regret there is exact.

Section 0, previews (rows for TSP) (lines 17, 19-23):

> Previews computed while packaging (not predictions; they set the predictions below):
>
> | what | value |
> |---|---|
> | TSP, n = 13, 40 test instances | 36 Pareto points per instance on average, 75% unsupported |
> | TSP, generous lambda-sweep, anchored worst regret | r1 24.6%, r2 22.8% of the front's range (knapsack: 18.5 / 20.1) |
> | TSP, practical sweep (extreme points only) | the same, 24.6 / 22.8 (no ties) |

Section 3, "Definitions": TSP and its modes (lines 103-115):

> - **NEW, TSP.** PMOCO's instances: n cities, 4 coordinates U[0,1]. Objective 1 is the tour length in coordinates 0-1,
>   objective 2 in coordinates 2-3, both minimised. r1 = budget on L2, minimise L1 (the direction `bud` is trained for);
>   r2 = the reverse. Regrets are shares of the front's range in that objective, as for the knapsack.
> - **NEW, TSP modes.**
>   - `ws` is what PMOCO's released TSP trainer optimises. MOTSPTrainer.py line 176 overwrites the Tchebycheff reward
>     with the weighted sum `(pref * reward).sum(dim=2)`.
>   - `tch` is the Tchebycheff loss with reference z = 0 that the paper and tester state.
>   - `tchI` measures from the ideal point.
>   - `bud`/`pen` put the budget on L2, spread over the front's range: round 5's rule, here from two 2-opt tours.
>   - No exact solver is used in training: the ideal point and the range come from 2-opt on the GPU, from every
>     nearest-neighbour start.
>   - Names: `<mode>-<ft|sc>-t<step>_s<seed>`. `ft` = fine-tuned from the published TSP20 model at n = 13; `sc` = from
>     scratch at n = 13. `orig` = the published model, zero-shot, scored with PMOCO's tester rule (Tchebycheff, z = 0).

Section 4, "Runs and pre-stated predictions", opening line (line 129):

> `summarise6.py` prints each prediction with HELD or NOT HELD. "Seeds" means at least 4/5.

Section 4, "Item 2: PMOCO on bi-objective TSP with exact fronts (GPU)" (lines 147-163):

> **Runs.** Five modes: ws, tch, tchI, bud, pen.
>
> | arm | steps | seeds |
> |---|---|---|
> | fine-tuned from the published TSP20 model at n = 13 | 30k (checkpoint at 10k) | 5 per mode |
> | from scratch at n = 13 | 100k (checkpoint at 30k) | 5 per mode |
> | published model, zero-shot | none | 1 |
>
> Evaluation: 40 instances, 101 conditions, 52 samples per condition.
>
> - **T1.** The published model and the `ws` arms (PMOCO's actual TSP loss) reach at most 15% of the unsupported points
>   per condition (greedy and sel), and beat the sweep both ways on at most 1/5 seeds.
> - **T2.** Fine-tuned `tchI`, `bud` and `pen` (sel, 30k) each beat the sweep both ways on at least 4/5 seeds.
> - **T3.** `tch` (reference 0) reaches at least 10 points fewer unsupported points per condition than `tchI`
>   (fine-tuned, 30k). This is the far-reference effect seen on the knapsack.
> - **T4.** From scratch (100k), `tchI` and `bud` sel beat the sweep both ways on at least 4/5 seeds, and `ws` on at most
>   1/5.

Section 5, "What the outcomes mean" (rows for TSP) (lines 190-191, 193-194):

> | outcome | reading |
> |---|---|
> | T1-T4 hold | The knapsack story transfers to PMOCO's flagship benchmark with exact fronts. The published TSP model (trained on a weighted sum) sees only the hull; ideal-point and front-range budget conditioning reach the unsupported 75%. |
> | T2 fails for bud/pen but holds for tchI | On TSP, conditioning on the budget is harder than on the direction. Write tchI as the default fix and budgets as the graph-side fix. |

Section 6, "Caveats" (the two that concern TSP) (lines 202-204):

> - The TSP fronts are exact only at n = 13. Larger n would need a reference envelope, so regrets would become lower
>   bounds; not in this round.
> - The published TSP20 checkpoint records epoch 120 of PMOCO's 200. It is what the repository ships.

## Outcome as reported in the paper

The sentences below are quoted from the text of the paper (line breaks removed; the text extraction writes subscripts on the line, so K_N appears as KN and r_st as rst). They are pointers, not a complete account: see the sections and tables named above. Section 7.7 of the paper collects the predictions that failed.

- Section 7.5:

  > A weighted-sum loss stays at the sweep’s level, with 7–10% unsupported recall and 23–26% worst regret; its from-scratch “wins” are within one point of the sweep. Every other loss beats the sweep in both directions on 5 of 5 seeds once fine-tuned.

- Section 7.5:

  > The published TSP model already beats the sweep zero-shot, and behaves like our Tchebycheff fine-tunes rather than the weighted-sum ones

- Section 7.5:

  > Moving the reference point matters less than on knapsack (31% → 37% recall), as Lemma 20 predicts.

- Section 7.7:

  > Two TSP predictions failed for reasons we now understand: the published model was not weighted-sum-like, and measuring Tchebycheff from the estimated ideal point added 6 rather than 10 points of recall (Section 7.5).

- Appendix G.2, "TSP from scratch":

  > From scratch is noisier than fine-tuning: one seed each of bud, pen and tchI fails at the top of the range (r2 up to 26–37%). Two pre-stated TSP predictions failed: that the published TSP model would stay at the sweep’s level (it behaves like a Tchebycheff model, Section 7.5), and that moving the reference point would add at least 10 points of unsupported recall (it adds 6, consistent with the wider window of Lemma 20).
