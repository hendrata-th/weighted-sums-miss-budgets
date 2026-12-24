# graph_small_hosts: what was stated before each run
**Paper:** Section 7.2 "Small hosts with exact fronts", Table 5; Appendix G.2 "Squared service" and "Training length and archive thinning".

This file collects what the design documents said about this experiment before each batch of runs: the questions, and the predictions with their thresholds. Every block quote is a verbatim extract from the scrubbed documents in [`preregistration/`](../../preregistration/README.md); the line numbers are those of the files there, and `[removed: ...]` marks a redaction. The quotes were not edited after the runs; only this compilation is new. Outcomes are not judged here. The last section points to where the paper reports them.

None of the three design documents states a numeric prediction or a threshold for this experiment. They state questions, which are quoted below.

## Batches that ran this experiment

| Design document | Written | Run started | Run finished | What it ran for this experiment |
|---|---|---|---|---|
| [`design1A.md`](../../preregistration/design1A.md) | 2026-12-01 (file timestamp) | 2026-12-02 | 2026-12-02 | Four training modes, 5 seeds each, on graphs of at most 14 vertices with 16 labels, for the detectors f = k and f = k^2; scored on the 48 test hosts |
| [`design2A.md`](../../preregistration/design2A.md) | 2026-12-02 (file timestamp) | 2026-12-03 | 2026-12-03 | The same checkpoints under the second batch's scoring, the same policies with 256 labels, and every job retrained five times longer |
| [`design3A.md`](../../preregistration/design3A.md) | 2026-12-05 (file timestamp) | 2026-12-05 | 2026-12-05 | The large set-up (256 labels, training hosts up to N = 48, 12,000 steps), scored on the same 48 test hosts |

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

"What we are checking" (the whole section; the second question concerns the knapsack, see `../knapsack_own_model/PREDICTIONS.md`) (lines 88-99):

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

"What is new in round 2", item 4 (line 71):

> 4. **Graph policies with 256 labels** (`--K 256`, f = k only, all 4 modes). These are the same network and the same training hosts with more output labels, so a policy can make up to 256 blocks. That removes the 16-label cap on K_N up to N = 200. They are evaluated on the 48 test hosts (`ev_linK.json`) and on K_N. Their names carry the label count, for example `penK256_s0`.

"What we are checking", questions 4 and 5 (lines 168-169):

> 4. **256 labels on K_N.** Without the 16-label cap, how close do the policies get to the exact front at N = 200? Does pen still beat the λ-sweep on every seed? And do the 256-label policies lose anything on the 48 small test hosts?
> 5. **Long training (step 2).** Does 5× training change any of the above?

No numeric prediction was stated.

### `preregistration/design3A.md` (written 2026-12-05; run started 2026-12-05)

"What is new in round 3", item 1 (lines 50-53):

> 1. **Graph: bigger training hosts** (`graph/train3.py`). All graph policies have 256 labels and use f = k. The training host size N is drawn log-uniformly on 8 to 48 at every step, so each doubling of N gets equal weight (about 31% of steps still have N ≤ 14). Three arms:
>    - `big`: as before otherwise (p uniform on [0.3, 0.85]). Modes ws, tch, bud, pen.
>    - `bigNF`: as `big`, but the size input N/32 is set to 0 (`--nofeatN`). The rest of the network does not see N. Modes bud, pen.
>    - `bigD`: as `big`, but p is uniform on [0.3, 1.0] (`--pmax 1.0`), so near-complete hosts appear in training. Modes bud, pen. For this arm, K_N with N ≤ 48 is close to the training distribution; only N ≥ 80 counts as transfer.

"What we are checking", question 1 (line 185):

> 1. **Bigger hosts and K_N transfer.** Do policies trained on N ≤ 48 beat the exact λ-sweep on K_N in both directions for all 5 seeds up to N = 200? Look at the worst seed, not only the mean. Do they lose anything on the 48 small test hosts?

No numeric prediction was stated.

## Outcome as reported in the paper

The sentences below are quoted from the text of the paper (line breaks removed; the text extraction writes subscripts on the line, so K_N appears as KN and r_st as rst). They are pointers, not a complete account: see the sections and tables named above. Section 7.7 of the paper collects the predictions that failed.

- Section 7.2:

  > The weighted-sum learner is stuck at about 10% unsupported recall per condition, whatever the training length (4k to 20k steps), the number of labels or the training hosts. Its worst damage regret is about twice the exact sweep’s, which is its own ceiling, and its worst stealth regret is slightly above the sweep’s. Budget-type learners reach about half of the unsupported points and cut the exact sweep’s worst regret by 40–50% in damage and by about 60% in stealth.

- Table 5, caption:

  > In every sel column the seed ranges of ws are disjoint from those of the other modes; in archive recall they overlap tch’s. Every seed of tch, bud and pen beats the exact sweep in both directions, in both views, and so does every ws archive.

- Section 7.7:

  > Some failures concern training. Longer training adds unsupported recall on small graph hosts but thins knapsack archives: the share of distinct samples falls from 0.46 to 0.26, and entropy bonuses up to 0.3 do not stop it. A validation score that needs no exact front cannot select checkpoints, since its correlation with the N = 200 regret lies between −0.40 and +0.30.

- Appendix G.2, "Squared service":

  > Unsupported recall in the sel view is 12, 26, 29 and 32% for ws, tch, bud and pen, and 34, 37, 44 and 45% in the archive view. Worst rst/rdm in the sel view is 12.8/13.9, 7.8/5.5, 6.3/5.3 and 5.5/4.6%, against the exact sweep’s 11.7/5.7%. Every seed of bud and pen beats the sweep in both directions, three of five tch seeds do, and no ws seed does. The modes come in the same order as for f(k) = k, with recall lower for the conditioned modes.

- Appendix G.2, "Training length and archive thinning":

  > Five times longer training adds 5–9 points of unsupported recall on the small graph hosts, but it thins knapsack archives (archive recall 70% → 57%) while per-condition scores stay flat. The fraction of distinct samples falls from 0.46 to 0.26–0.28; entropy bonuses of 0.01, 0.1 and 0.3 do not stop it. We use the default length.
