# knapsack_own_model: what was stated before each run
**Paper:** Section 7.3 "Our model", Table 8; Appendix G.2 "Anchoring", "Training length and archive thinning" and "Budget range on PMOCO" (last sentence).

This file collects what the design documents said about this experiment before each batch of runs: the questions, and the predictions with their thresholds. Every block quote is a verbatim extract from the scrubbed documents in [`preregistration/`](../../preregistration/README.md); the line numbers are those of the files there, and `[removed: ...]` marks a redaction. The quotes were not edited after the runs; only this compilation is new. Outcomes are not judged here. The last section points to where the paper reports them.

`design1A.md` to `design3A.md` state questions only. `design4A.md` states Prediction 8 (entropy bonus). `design5A.md` states B4 (the front-range budget does no harm on this instance law) and the indicative check A3. Runs of the same model on PMOCO's instance law are in `../knapsack_pmoco_kp50/PREDICTIONS.md`.

## Batches that ran this experiment

| Design document | Written | Run started | Run finished | What it ran for this experiment |
|---|---|---|---|---|
| [`design1A.md`](../../preregistration/design1A.md) | 2026-12-01 (file timestamp) | 2026-12-02 | 2026-12-02 | Four training modes, 5 seeds each, 3,000 steps, scored on 60 instances with exact fronts |
| [`design2A.md`](../../preregistration/design2A.md) | 2026-12-02 (file timestamp) | 2026-12-03 | 2026-12-03 | Anchored scoring; two new modes (`tchI`, `penX`); every job retrained five times longer |
| [`design3A.md`](../../preregistration/design3A.md) | 2026-12-05 (file timestamp) | 2026-12-05 | 2026-12-05 | A length curve (checkpoints from 1,500 to 15,000 steps) and an entropy bonus of 0.01 |
| [`design4A.md`](../../preregistration/design4A.md) | 2026-12-07 (stated in the document) | 2026-12-07 | 2026-12-07 | Entropy bonuses of 0.1 and 0.3 |
| [`design5A.md`](../../preregistration/design5A.md) | 2026-12-08 (stated in the document) | 2026-12-08 | 2026-12-08 | Budgets drawn from the front's range: old checkpoints re-scored, and `bud` and `pen` retrained |

"Round" in the quotes means batch. The sources of the dates are explained in [`preregistration/README.md`](../../preregistration/README.md).

## Stated before the runs

### `preregistration/design1A.md` (written 2026-12-01; run started 2026-12-02)

"What it runs": the problems and the four modes (lines 33-44):

> There are 60 training jobs: 5 seeds × 4 modes × 3 problems.
>
> The 3 problems:
> - graph, detector f = k (`lin`);
> - graph, detector f = k² (`sq`);
> - bi-objective knapsack.
>
> The 4 modes:
> - `ws`: weighted sum. It can reach only the convex hull of the front.
> - `bud`: budget-conditioned, with a lexicographic penalty. This was the winner on 27 Nov.
> - `pen`: budget-conditioned with an adaptive exact penalty. The objective is Susp + ν·(PC − budget)₊, with one price ν per budget bin. After each step, ν is raised by 10% where the best sample is still infeasible more than 5% of the time, and lowered by 3% otherwise. The penalty is clamped on purpose: a signed price ν·(PC − budget) would make it a weighted sum again.
> - `tch`: Tchebycheff scalarisation. This is the standard choice in published neural MOCO (PMOCO and others).

"What we are checking" (the whole section) (lines 88-99):

> The 27 Nov test, with 3 seeds and 2 modes, found that budget conditioning beat the weighted sum on unsupported recall:
> - 44% vs 14% on the graph with f = k (best per condition);
> - 69% vs 56% on knapsack (archive).
>
> There were two open problems:
> - large variance between seeds;
> - on knapsack, a worse worst-case regret in the budget's own direction (26% vs 17%).
>
> This run should settle three questions:
> 1. Does the gap survive 5 seeds?
> 2. Does `pen` fix the knapsack worst case?
> 3. Does `tch`, the published default, behave like `ws` or like `bud`?

No numeric prediction was stated.

### `preregistration/design2A.md` (written 2026-12-02; run started 2026-12-03)

"What is new in round 2", items 1 to 3 (lines 64-70):

> 1. **Scoring (all problems, all methods).** Three numbers are added for each budget direction. All round-1 numbers are still reported unchanged.
>    - `*_fail`: the number of exact Pareto breakpoints whose budget gets no feasible answer, summed over instances.
>    - `*_feas_max`: the worst regret over the feasible budgets only (per instance, then averaged).
>    - `*_anc_mean` and `*_anc_max`: "anchored" regret. The front's two lexicographic endpoints (the two single-objective optima) are added to the method's answers before scoring. Every method and the oracle get the same two points.
>    - On the graph and on K_N, anchoring changes almost nothing, because round 1 already charged infeasible budgets the trivial endpoint's value. On knapsack it replaces the 100% charge.
> 2. **Knapsack mode `tchI`.** Tchebycheff with a near-ideal reference point. The objectives are normalised by their own LP bounds U1 and U2, each at least the true single-objective optimum. The reward is −max(c·(1 − z1/U1), (1 − c)·(1 − z2/U2)) + 10⁻³·(z1/U1 + z2/U2). It tests whether tch's knapsack behaviour comes from its far reference point.
> 3. **Knapsack mode `penX`.** Exactly `pen`, except that training conditions are drawn from the arcsine law Beta(1/2, 1/2), as c = sin²(πu/2) with u uniform, instead of U[0, 1]. This puts more training mass near both ends of the budget range. It tests whether training alone can close the endpoint misses.

"What we are checking", questions 1 to 3 and 5 (lines 165-167, 169):

> 1. **Knapsack, re-scored.** Under anchored scoring, do the budget-type modes (bud, pen) keep the lowest worst regret across all 5 seeds?
> 2. **penX.** Does denser training near the budget ends remove the endpoint failures without anchoring? Look at `r1_fail` and `r1_max`.
> 3. **tchI.** With a near-ideal reference point, does tch's per-condition unsupported recall on knapsack move from the ws level (about 12%) to the bud level (about 26%)?
>
> 5. **Long training (step 2).** Does 5× training change any of the above?

No numeric prediction was stated.

### `preregistration/design3A.md` (written 2026-12-05; run started 2026-12-05)

"What is new in round 3", item 5 (lines 63-66):

> 5. **Knapsack: a length curve and an entropy arm** (`kp/kp_learn.py`, new flags `--ent` and `--ckpt_at`).
>    - Modes ws, tchI, bud and pen, plus `budE` and `penE`: bud and pen with an entropy bonus of 0.01 per item, matching the graph trainer. Rounds 1 and 2 used no entropy bonus on knapsack.
>    - Checkpoints at steps 1,500, 3,000 (the old default), 6,000 and 15,000 (the old LONG).
>    - The same `ent` and `distinct` diagnostics. For knapsack, `ent` is the entropy of each item choice divided by log(number of items that fit), averaged over decisions.

"What we are checking", question 4 (line 188):

> 4. **Knapsack entropy.** Do `ent` and `distinct` fall with training, and does the archive's unsupported recall fall with them? Does the entropy bonus (`budE`, `penE`) keep the archive at long training without hurting per-condition quality? Which length is best?

No numeric prediction was stated.

### `preregistration/design4A.md` (written 2026-12-07; run started 2026-12-07)

Section 0, the questions of the batch (row for item 8) (lines 19-20, 27):

> | item | question | runs |
> |---|---|---|
> | 8 | Knapsack entropy retry at 0.1 and 0.3 | 20 short runs (GPU) |

Section 4, "The items, with pre-stated predictions", opening line (line 147):

> Predictions were written before any run. `summarise4.py` prints each one with HELD / NOT HELD.

Section 4, "Item 8: knapsack entropy retry" (lines 251-261):

> **Runs.** `bud` and `pen` with entropy bonus 0.1 and 0.3 (round 3 used 0.01), 15k steps, checkpoints at 1.5k, 3k and
> 6k, 5 seeds. They are scored on the round-3 knapsack test set (n = 25-50, 10 instances per size) next to the re-scored
> round-3 checkpoints (no bonus, and 0.01).
>
> **Prediction 8.** With 0.1 or 0.3, archive unsupported recall at 15k is within 3 points of its value at 1.5k, and
> worst per-condition (sel) regret rises by at most 1 point.
>
> **What the outcomes mean.**
>
> - If it holds, entropy stops the archive thinning, and long training with entropy becomes an option for the paper.
> - If it fails, entropy is dropped for good, and the paper keeps the default length (1.5-3k).

### `preregistration/design5A.md` (written 2026-12-08; run started 2026-12-08)

Section 3, "Definitions": the new condition kinds (lines 95-100):

> - **NEW condition kinds**, for bud and pen only. tchI, tch and ws are unchanged.
>   - `unit` (rounds 1-4): the budget is z2 >= c * U2, and the network receives c.
>   - `front` (trained this way, name suffix `R`, e.g. `budR-sc`, `pm-penR`): the budget is
>     z2 >= lo + c (hi - lo), and the network receives c.
>   - `remap` (a unit-trained model scored with the budgets spread over the range, suffix `+R`, e.g. `bud+R-sc`): same
>     budgets as front, and the network receives the budget fraction it was trained on, (lo + c (hi - lo)) / U2.

Section 4, "Runs": the parts on this instance law (lines 113-114, 118-119, 123):

> - Our model on our own law (round 3): bud and pen at 1.5k and 3k. This shows whether the remap helps or hurts where
>   coverage was already 56%.
>
> | item | model | steps | seeds |
> |---|---|---|---|
> | B4 | our model on our own law, budR and penR | 3k (checkpoint at 1.5k; the default length) | 5 |

Section 5, "Pre-stated predictions": opening line, A1 to A3 (A3 refers back to A1) and B4 (lines 127, 129-133, 139-141):

> `summarise5.py` prints each one with HELD or NOT HELD. "Seeds" means at least 80% of seeds, i.e. 4/5.
>
> - **A1 (PMOCO, remap only).** For every unit-trained bud and pen checkpoint, remapping at test time at least halves
>   the r1 failures and lowers the anchored worst r1 (sel) by at least 2 points.
> - **A2 (our model on PMOCO's law, remap only).** The same as A1.
> - **A3 (our law, indicative).** The same check, reported but not pre-judged. Coverage was already 56% there, so the
>   effect should be small.
>
> - **B4 (no harm on our law).** budR and penR (sel, 3k) still beat the sweep in both directions on 5/5 seeds. Against
>   the unit-trained model at the same step, the worst per-condition regret is at most 1 point higher, and the archive
>   unsupported recall at most 3 points lower.

Section 6, "What the outcomes mean" (row B4) (lines 147-148, 152):

> | outcome | reading |
> |---|---|
> | B4 fails | The new range trades off against what worked on our law. Keep `unit` there, and report the range as law-dependent. |

## Outcome as reported in the paper

The sentences below are quoted from the text of the paper (line breaks removed; the text extraction writes subscripts on the line, so K_N appears as KN and r_st as rst). They are pointers, not a complete account: see the sections and tables named above. Section 7.7 of the paper collects the predictions that failed.

- Section 7.3, "Our model":

  > Per condition, budget-trained policies beat the exact sweep on every seed in both directions, and the weighted-sum policy loses on every seed in both. Every archive beats the sweep. Measuring Tchebycheff from the LP-estimated ideal point, which also changes how the objectives are scaled, triples per-condition unsupported recall.

- Section 7.7:

  > Some failures concern training. Longer training adds unsupported recall on small graph hosts but thins knapsack archives: the share of distinct samples falls from 0.46 to 0.26, and entropy bonuses up to 0.3 do not stop it. A validation score that needs no exact front cannot select checkpoints, since its correlation with the N = 200 regret lies between −0.40 and +0.30.

- Appendix G.2, "Anchoring":

  > Without the endpoints, budget policies on knapsack miss the single largest-z2 endpoint by 0.06–1.3% on about 1.4% of budgets, and each miss is scored as 100% regret. Pushing training mass to the tight end of the budget range only partly reduces these misses; two ordinary knapsack solves remove all of them.

- Appendix G.2, "Training length and archive thinning":

  > Five times longer training adds 5–9 points of unsupported recall on the small graph hosts, but it thins knapsack archives (archive recall 70% → 57%) while per-condition scores stay flat. The fraction of distinct samples falls from 0.46 to 0.26–0.28; entropy bonuses of 0.01, 0.1 and 0.3 do not stop it. We use the default length.

- Appendix G.2, "Budget range on PMOCO":

  > Re-scoring the old checkpoints over the front range, without retraining, lowers the worst r1 regret by 3–5 points but leaves the failures at the top of the range; retraining removes most of them (budgets with no feasible answer fall from 39 to 22 for bud and from 100 to 22 for pen). On the knapsack law of Section 7.3 the new range does no harm.
