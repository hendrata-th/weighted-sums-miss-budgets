# graph_kn_transfer: what was stated before each run
**Paper:** Section 7.2 "Transfer to K_N up to N = 200", Table 6; Appendix G.2 "Checkpoint selection" and "The two sweeps".

This file collects what the design documents said about this experiment before each batch of runs: the questions, and the predictions with their thresholds. Every block quote is a verbatim extract from the scrubbed documents in [`preregistration/`](../../preregistration/README.md); the line numbers are those of the files there, and `[removed: ...]` marks a redaction. The quotes were not edited after the runs; only this compilation is new. Outcomes are not judged here. The last section points to where the paper reports them.

`design1A.md` to `design3A.md` state questions only. `design4A.md` states two numbered predictions that concern K_N: Prediction 6 (clamping the size input) and Prediction 5 (the two sweeps), which applies to every evaluation of that batch and names K_N explicitly.

## Batches that ran this experiment

| Design document | Written | Run started | Run finished | What it ran for this experiment |
|---|---|---|---|---|
| [`design1A.md`](../../preregistration/design1A.md) | 2026-12-01 (file timestamp) | 2026-12-02 | 2026-12-02 | A first transfer test: the 16-label policies trained on N <= 14, run on K_N for N = 20 to 200 |
| [`design2A.md`](../../preregistration/design2A.md) | 2026-12-02 (file timestamp) | 2026-12-03 | 2026-12-03 | The same test with 256-label policies, at the default length and five times longer |
| [`design3A.md`](../../preregistration/design3A.md) | 2026-12-05 (file timestamp) | 2026-12-05 | 2026-12-05 | Policies trained on hosts up to N = 48 in three arms (with the size input, without it, with denser hosts), four checkpoints each, and a validation score that needs no exact front |
| [`design4A.md`](../../preregistration/design4A.md) | 2026-12-07 (stated in the document) | 2026-12-07 | 2026-12-07 | The third batch's checkpoints with the size input clamped at test time (no retraining); every sweep oracle scored two ways |

"Round" in the quotes means batch. The sources of the dates are explained in [`preregistration/README.md`](../../preregistration/README.md).

## Stated before the runs

### `preregistration/design1A.md` (written 2026-12-01; run started 2026-12-02)

"What it runs", evaluation (line 49):

> - K_N transfer (`KN=1`, the default): every f = k graph policy on the complete host K_N, for N = 20, 40, 80, 120 and 200, against the exact front from the block-size DP. The policies were trained on graphs of 14 vertices or fewer.

The document asks no question about the transfer test and states no prediction for it; its section "What we are checking" concerns the small hosts and the knapsack.

### `preregistration/design2A.md` (written 2026-12-02; run started 2026-12-03)

"Why round 2: what round 1 found", K_N transfer (lines 54-56):

> - **K_N transfer.** pen's archive beats the exact λ-sweep's worst-case regret at every N up to 200, in both directions, for all 5 seeds.
>   - The policies have only 16 block labels. With at most 16 blocks, the best possible worst regret at N = 200 is 5.8% (stealth budget) and 11.3% (damage target). We computed this exactly with a block-count-limited DP.
>   - pen is already close to that floor on the damage side. Removing the cap is the next test.

"What is new in round 2", item 4 (line 71):

> 4. **Graph policies with 256 labels** (`--K 256`, f = k only, all 4 modes). These are the same network and the same training hosts with more output labels, so a policy can make up to 256 blocks. That removes the 16-label cap on K_N up to N = 200. They are evaluated on the 48 test hosts (`ev_linK.json`) and on K_N. Their names carry the label count, for example `penK256_s0`.

"What we are checking", question 4 (line 168):

> 4. **256 labels on K_N.** Without the 16-label cap, how close do the policies get to the exact front at N = 200? Does pen still beat the λ-sweep on every seed? And do the 256-label policies lose anything on the 48 small test hosts?

No numeric prediction was stated.

### `preregistration/design3A.md` (written 2026-12-05; run started 2026-12-05)

"Why round 3: what round 2 found", K_N transfer (lines 42-45):

> - **K_N transfer.**
>   - 256 labels take the policies well below the old 16-label floor up to N = 80.
>   - At N = 120 to 200, transfer is the limit: 25 of 40 budget-type policies beat the exact λ-sweep at N = 200.
>   - 5× longer training made large-N transfer worse. Our reading (a hypothesis) is that the policy specialises to its N ≤ 14 training hosts. Two inputs are also out of range on K_N: the size input N/32 (trained on 0.25 to 0.44, while N = 200 gives 6.25) and the density deg/(N − 1) (trained up to 0.85, K_N has 1).

"What is new in round 3", items 1, 2 and 4 (lines 50-54, 58-62):

> 1. **Graph: bigger training hosts** (`graph/train3.py`). All graph policies have 256 labels and use f = k. The training host size N is drawn log-uniformly on 8 to 48 at every step, so each doubling of N gets equal weight (about 31% of steps still have N ≤ 14). Three arms:
>    - `big`: as before otherwise (p uniform on [0.3, 0.85]). Modes ws, tch, bud, pen.
>    - `bigNF`: as `big`, but the size input N/32 is set to 0 (`--nofeatN`). The rest of the network does not see N. Modes bud, pen.
>    - `bigD`: as `big`, but p is uniform on [0.3, 1.0] (`--pmax 1.0`), so near-complete hosts appear in training. Modes bud, pen. For this arm, K_N with N ≤ 48 is close to the training distribution; only N ≥ 80 counts as transfer.
> 2. **Graph: checkpoints along training.** Each job saves at steps 2,000, 4,000, 8,000 and 12,000. Step 4,000 is the old default length. Every checkpoint is scored, which gives a length curve.
>
> 4. **Graph: a validation score that needs no exact front.** At each checkpoint the policy is sampled on 16 fixed held-out G(N, p) hosts, 8 at N = 48 and 8 at N = 96 (p uniform on [0.3, 0.85], generator seed 777, independent of training), with 21 conditions × 32 samples. On the Pareto envelope of all samples:
>    - `val_dm_N<N>` is the mean, over 41 evenly spaced damage targets φ in [0, 1], of the best Susp/Susp_max with PC/C(N,2) ≤ φ;
>    - `val_st_N<N>` is the same with the roles swapped;
>    - a target nothing meets scores 1. Lower is better.
>    - The question is whether this tracks K_N transfer. If it does, it can pick the training length without any exact front.

"What we are checking", questions 1 to 3 (lines 185-187):

> 1. **Bigger hosts and K_N transfer.** Do policies trained on N ≤ 48 beat the exact λ-sweep on K_N in both directions for all 5 seeds up to N = 200? Look at the worst seed, not only the mean. Do they lose anything on the 48 small test hosts?
> 2. **Size input (`bigNF`) and density (`bigD`).** Does removing the size input, or showing near-complete hosts in training, make large-N transfer more robust than `big`?
> 3. **Length.** Across the checkpoints 2,000 to 12,000, does large-N transfer still get worse with longer training? Does the validation score (no exact fronts) move with it, so that it could choose the checkpoint?

No numeric prediction was stated.

### `preregistration/design4A.md` (written 2026-12-07; run started 2026-12-07)

Section 0, the questions of the batch (rows for items 5 and 6; the other rows belong to other experiments) (lines 19-20, 25-26):

> | item | question | runs |
> |---|---|---|
> | 5 | Every lambda-sweep oracle scored two ways: tie-counting (as before) and one answer per price | part of every evaluation |
> | 6 | Is the size input the cause of the large-N failure? Clamp it at test time on the round-3 `big` checkpoints | evaluation only |

Section 3, "Core definitions": the two sweeps, and what "beat" means (lines 126-134):

> - **The two lambda-sweep oracles (item 5).**
>   - *ws*: the tie-counting sweep. It returns every supported point of the reference front. This is the oracle of
>     rounds 1-3 and the stated definition in the step-3 kit. It is the harder one to beat.
>   - *ext*: one answer per price. It returns only the extreme points, which is what a practical sweep with a
>     deterministic tie-break returns.
>   - On K_N the two differ a lot: in the limit, ws gives 1/6 st and 7/36 dm, while ext gives about 1/2 and 1/4. On
>     random hosts and on the knapsack, exact ties are rare and the two should almost coincide.
> - **Beat.** A seed (or a (seed, checkpoint) pair) whose worst regret is below the oracle's. "Both directions" means st
>   and dm (or r1 and r2) at once.

Section 4, "The items, with pre-stated predictions", opening line (line 147):

> Predictions were written before any run. `summarise4.py` prints each one with HELD / NOT HELD.

Section 4, "Item 5: both sweeps everywhere" (lines 227-231):

> Every evaluation now reports `oracle_ws` and `oracle_ext` side by side.
>
> **Prediction 5.** ws is never easier to beat than ext: its worst regret is at most ext's in every comparison. The ws
> beat counts therefore stay the headline (they are conservative), and ext is a supplementary column. On K_N
> (N = 120, 200) ext should be near 50/25 against ws near 16.7/19.4.

Section 4, "Item 6: clamp the size input" (lines 235-247):

> **Runs.** The round-3 checkpoints that have a size input (`big` with tch, bud and pen; `bigD` with bud and pen; all 4
> steps, 5 seeds) are re-run on K_N at N = 120 and 200 with N/32 clamped at 1.5. That is its largest value in training,
> where N <= 48. Nothing is retrained.
>
> **Prediction 6.** Capped `big-bud` and `big-pen` beat the ws sweep in both directions in at least 18/20
> (seed, checkpoint) pairs at N = 200. Uncapped in round 3, they reached 17/20 and 11/20.
>
> **What the outcomes mean.**
>
> - If it holds, the extrapolation of the size input is the mechanism. The paper can then say why removing the input
>   works, and that clamping it is an alternative.
> - If it fails, the size input is not the whole story. The paper reports that dropping it works, without claiming a
>   mechanism.

## Outcome as reported in the paper

The sentences below are quoted from the text of the paper (line breaks removed; the text extraction writes subscripts on the line, so K_N appears as KN and r_st as rst). They are pointers, not a complete account: see the sections and tables named above. Section 7.7 of the paper collects the predictions that failed.

- Section 7.2:

  > A budget policy that has never seen a host with more than 48 vertices, nor a complete host, beats the exact sweep’s worst case on K200 in both directions in all 20 pairs. It does so by a factor of about five, and it also wins on regret averaged over the Pareto budgets. The failures at large N come from one input. The size feature is at most 1.5 in training and 6.25 at N = 200, and removing it, or clamping it at test time, restores 20 of 20. The weighted-sum policy’s archive collapses from N = 80 on.

- Section 7.7:

  > Some failures concern training. Longer training adds unsupported recall on small graph hosts but thins knapsack archives: the share of distinct samples falls from 0.46 to 0.26, and entropy bonuses up to 0.3 do not stop it. A validation score that needs no exact front cannot select checkpoints, since its correlation with the N = 200 regret lies between −0.40 and +0.30.

- Appendix G.2, "Checkpoint selection":

  > A validation score that needs no exact front (sampled on 16 held-out hosts with N = 48 and 96) cannot pick checkpoints: its correlation with the N = 200 regret on KN is between −0.40 and +0.30. Without the size feature, checkpoint choice hardly matters.

- Appendix G.2, "The two sweeps":

  > The generous and practical sweeps give identical worst regrets on all large random and SBM hosts, on PMOCO’s KP50 benchmark, on the KP100 and KP200 test sets and on TSP13. They differ on KN (16.7% against 50.2% at N = 200, Theorem 16), very slightly on the knapsack law of Section 7.3 (17.4% against 17.8%), and in the damage direction on the power grids with exact fronts (1.0–2.4% against 11.8–18.0%). So every beat count except those on KN is the same under either definition, and on KN we use the harder one.
