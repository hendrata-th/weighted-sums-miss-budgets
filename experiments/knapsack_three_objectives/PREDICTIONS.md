# knapsack_three_objectives: what was stated before each run
**Paper:** Section 7.4 "Three objectives", Table 10; Appendix F.4.

This file collects what the design documents said about this experiment before each batch of runs: the questions, and the predictions with their thresholds. Every block quote is a verbatim extract from the scrubbed documents in [`preregistration/`](../../preregistration/README.md); the line numbers are those of the files there, and `[removed: ...]` marks a redaction. The quotes were not edited after the runs; only this compilation is new. Outcomes are not judged here. The last section points to where the paper reports them.

`design10A.md` states seven items, L0 to L6; it labels L0 "sanity, not a claim". It also defines three exactness checks, F1 to F3, that are printed on every run. The exact part of the experiment was computed before the predictions were written, and the document says so. `design11A.md` reran two of the arms and predicted that they would replicate (T4).

## Batches that ran this experiment

| Design document | Written | Run started | Run finished | What it ran for this experiment |
|---|---|---|---|---|
| [`design10A.md`](../../preregistration/design10A.md) | 2026-12-19 (stated in the document) | 2026-12-19 | 2026-12-19 | Exact Tchebycheff answers from two reference points on 40 three-objective instances (computed before the run); PMOCO's KP50 model widened to three objectives and fine-tuned for 30k steps in three arms, 3 seeds each |
| [`design11A.md`](../../preregistration/design11A.md) | 2026-12-21 (stated in the document) | 2026-12-21 | 2026-12-21 | The arms `tch` and `tchI` rerun beside two matched losses (see `../matched_controls/PREDICTIONS.md`) |

"Round" in the quotes means batch. The sources of the dates are explained in [`preregistration/README.md`](../../preregistration/README.md).

## Stated before the runs

### `preregistration/design10A.md` (written 2026-12-19; run started 2026-12-19)

Section 1, "Why this round" (lines 8-24):

> [removed: internal remark] the preference-coverage result as the most valuable one in Paper A, and specifically its scaling
> with the number of objectives. Today the paper supports that scaling with a proposition (prop:window, checked) and a
> Monte Carlo number at a borrowed geometry: PMOCO's two-objective knapsack box carried over to m objectives, which gives
> 13%, 1.5%, 0.17% and 0.018% for m = 2, 3, 4, 5. Every measurement is at m = 2. An [removed: internal remark] reviewer will ask whether the
> window is real at m = 3, for an exact solver and for a trained network, and whether the ideal-side loss fixes it there.
>
> This round answers that on a three-objective knapsack: PMOCO's KP50 law (50 items, weight and values U[0,1], capacity
> 12.5) with a third value column. It has two parts.
>
> 1. **Exact part (done here, shipped).** On 40 fixed instances, every Tchebycheff problem is solved exactly (MIP) for
>    1,105 preferences (the 105-weight Das-Dennis grid with H = 13, which is PMOCO's three-objective grid size, plus 1,000
>    uniform random weights), from PMOCO's reference (the origin) and from the ideal side (the LP bound). Each answer is
>    classified exactly as on or off the boundary of the front. Section 2 has the numbers.
> 2. **Learned part (your GPUs).** PMOCO publishes no three-objective knapsack model, so its published KP50 model is
>    widened to three objectives and fine-tuned for 30k steps under PMOCO's own loss (two preference samplers) or the
>    ideal-side loss, 3 seeds each. Every checkpoint answers the same 1,105 preferences on the same 40 instances, and
>    `summarise10.py` scores the answers against the exact part.

Section 2, "Facts from the exact part (computed before any learned run; not predictions)": the table (lines 28-41):

> Over the 40 instances (`exact3/kp3_exact.json`; all 88,400 Tchebycheff problems, 40 instances x 1,105 preferences x 2
> references, solved exactly):
>
> | | far reference (PMOCO's, the origin) | ideal side (the LP bound) |
> |---|---|---|
> | window share Pr(W) of the preference simplex | 2.3% | 94.2% |
> | random preferences whose exact answer is off the boundary | 0.32% | 27.1% |
> | 105-weight grid: weights in the window | 2.0 | 66.0 |
> | 105-weight grid: distinct interior points returned, per instance | 0.6 | 22.9 |
> | all 1,105 preferences: distinct interior points, per instance | 3.8 | 144.0 |
> | HV0 of the answers (origin reference), share of the best known | 0.9987 | 0.9999 |
> | HVnad (estimated nadir as reference) | 0.9385 | 0.9996 |
> | exact off-boundary answers outside the window (must be 0) | 0 | 0 |
> | exact answers beaten by any point found (checks the MIPs; must be 0) | 0 | 0 |

Section 3, "Items" (lines 64-86):

> 1. **Training (GPU).** PMOCO's published KP50 checkpoint (`pmoco3/pmoco_kp50_pretrained.pt`, the one rounds 3-9
>    used), widened to three objectives:
>    - encoder input `Linear(3 -> 128)` becomes `Linear(4 -> 128)`; the new column (v3) starts as the mean of the v1 and
>      v2 columns;
>    - hypernetwork input `Linear(2 -> 256)` becomes `Linear(3 -> 256)`; the new column (pref_3) starts as the mean of the
>      two old ones, so the preference (1/3, 1/3, 1/3) starts exactly where (1/2, 1/2) was.
>
>    Then 30k steps of fine-tuning, learning rate 1e-4, 64 instances per step, 50 rollouts per instance, advantage
>    divided by its standard deviation (all as in rounds 3-9), checkpoints at 10k and 20k. Three arms, seeds 0-2 (9 runs):
>    - `tch`: PMOCO's loss unchanged, maximise min_i pref_i z_i (Tchebycheff from the origin), preference uniform on the
>      simplex;
>    - `tchP`: the same loss with PMOCO's own preference sampler (U[0,1]^3 normalised, which is not uniform on the
>      simplex). This is the control closest to PMOCO's published recipe;
>    - `tchI`: the ideal-side loss, maximise -max_i pref_i (1 - z_i/U_i) + 1e-3 sum_i z_i/U_i with U_i the LP bound,
>      preference uniform on the simplex.
>
>    So `tch` and `tchI` differ only in the reference point.
> 2. **Evaluation (GPU, minutes per checkpoint).** All 27 checkpoints (3 arms, 3 seeds, 10k/20k/30k) on the 40 instances
>    and 1,105 preferences of the exact part, in three views: greedy (argmax decoding, PMOCO's protocol), sel (50 sampled
>    rollouts, the best under the model's own loss) and arch (the 3-D Pareto envelope of everything the model produced on
>    the instance). Answers are stored as item sets.
> 3. **Scoring (CPU).** `summarise10.py` decides for every answer whether it is on the boundary (exact test via the three
>    bi-objective fronts) and whether it is Pareto optimal (exact MIP), and computes the metrics of section 5.

Section 5, "How the summary scores": the shares, the hits, and the exactness checks (lines 126-140):

> - **Off-boundary share.** The share of the 1,000 random preferences whose answer is off the boundary. For an exact
>   solver every answer is Pareto optimal. A learned answer can be off the boundary because it is dominated, so for
>   learned models the main number is the next one.
> - **Interior-answer share.** The share of the 1,000 random preferences whose answer is a Pareto-optimal point off the
>   boundary (exact MIP). This is directly comparable with the exact solver's off-boundary share.
> - **Interior hits.** Distinct Pareto-optimal off-boundary points per instance, over all 1,105 preferences.
>   **Interior recall** divides by the union over everything found (exact and learned).
> - **HV ratio.** Hypervolume of the answers over that of the best-known envelope (all exact answers and every learned
>   archive), with the origin as reference (HV0) and with the estimated nadir (HVnad).
> - **Exactness checks (F1-F3, printed on every run).** F1: no exact off-boundary answer lies outside its window (the
>   proposition). F2: the ideal side's exact off-boundary share is at least 10 times the far side's. F3: no point found by
>   anything, exact or learned, has a better Tchebycheff value than an exact answer (to 1e-8 relative). F3 matters
>   because HiGHS stops at an absolute gap of 1e-6, and a Tchebycheff value can be as small as 1e-4 when a preference
>   has a tiny component; a first pass without rescaling had about 50 of 88,400 answers off by that tolerance. The
>   shipped solver rescales (see `tcheb` in `exact3/kp3_exact.py`), and F3 rechecks it against your learned archives.

Section 6, "Predictions (stated before the run; checked by summarise10.py)" (the whole section) (lines 144-164):

> All at 30k steps, mean over the 3 seeds, greedy view (PMOCO's protocol) unless stated. "Controls" are the two
> far-reference arms, `tch` and `tchP`.
>
> - **L0 (sanity, not a claim).** Every arm learns the three-objective problem: greedy HV0 at least 0.97. If this fails
>   for an arm, that arm is undertrained and L1-L6 say little about it.
> - **L1 (the main test).** The ideal side fixes coverage for a trained network too: tchI's interior-answer share is at
>   least 5 times the better control's. (Exact solvers: 86 times.)
> - **L2.** A trained far-reference network does not escape the window: each control's interior-answer share is at most
>   the far window share Pr(W) (2.3% on these instances). The window bounds exact maximisers only, so this is a genuine
>   prediction about the networks, not a consequence of the proposition.
> - **L3.** tchI returns at least 5 times as many distinct interior Pareto points per instance as the better control
>   (exact solvers: 144 against 3.8).
> - **L4.** Hypervolume barely sees it: the greedy HV0 of tchI and of each control differ by at most 0.01, although L1
>   separates them. (Exact solvers: HV0 0.9987 against 0.9999.)
> - **L5.** Generate-then-select at three objectives: each control's archive holds at least 3 times as many interior
>   hits as its greedy answers.
> - **L6.** The preference sampler does not matter: tch and tchP have interior-answer shares within a factor of 2.
>
> Also reported, without a prediction: every number at 10k and 20k steps (does coverage still change late in training?),
> the sel view, and HV with the nadir as reference (HVnad), which is far more sensitive to coverage than HV0
> (exact solvers: 0.9385 against 0.9996).

Section 7, "What the outcomes mean for the paper" (lines 168-182):

> - **L0-L3 held.** The m-scaling claim stops resting on a proposition and a borrowed geometry: at three objectives,
>   on a real three-objective benchmark, PMOCO's reference returns an interior point for at most a few percent of
>   preferences (exact solver: 0.32%), for a trained network as well as for an exact solver, and the ideal-side loss
>   recovers much of what exact solving can reach. This becomes a short table (main text or appendix) and one sentence
>   where the paper states the m-scaling ("measured at m = 3").
> - **L1 held, L2 not held.** The trained far-reference network returns more interior points than its window allows an
>   exact solver, because its answers are approximate. The window then explains exact and near-exact solvers, and the
>   text must say so; the fix (L1) still stands.
> - **L1 not held.** If L0 holds, the ideal-side loss does not transfer to three objectives in 30k steps from a
>   two-objective start, and we report the exact part only (which already shows the window at m = 3). If L0 fails,
>   training is the problem; the next round would train longer or from scratch.
> - **L4 held.** The hypervolume blind spot (result 1) holds at three objectives: two solvers whose interior coverage
>   differs by L1's factor have the same HV0. One sentence in the HV section.
> - **L5 held.** Result 5 (samples better than what the selection rule returns) holds at three objectives.
> - Whatever happens, the exact part changes two sentences of the paper (section 2, last paragraph).

### `preregistration/design11A.md` (written 2026-12-21; run started 2026-12-21)

Section 6, "Predictions (stated before the run; checked by summarise11.py)": T4 (line 142):

> - **T4 (replication).** tch and tchI within 25% (relative) of round 10's shares (3.6% and 27.8%).

## Outcome as reported in the paper

The sentences below are quoted from the text of the paper (line breaks removed; the text extraction writes subscripts on the line, so K_N appears as KN and r_st as rst). They are pointers, not a complete account: see the sections and tables named above. Section 7.7 of the paper collects the predictions that failed.

- Section 7.4:

  > On every seed, tchI answers at least five times as many preferences with an interior point as either control (26–29% against 2–5%). That is about the exact solver’s rate from the same reference point, and tchI reaches it within 10k steps.

- Section 7.4:

  > Two of our predictions failed (Section 7.7). We predicted that a far-reference network would stay inside the window. It does not. The controls answer 3.3–3.6% of preferences with an interior point, ten to eleven times as often as the exact solver from the same reference, and 86–88% of these answers come from preferences outside the estimated window. The true window may be larger, so that share alone does not show that the answers are approximate; the comparison with the exact optima does. The interior answers from outside the estimated window have a median Tchebycheff value 0.9–1.0% below the exact optimum for the same preference, against 0.2–0.3% for the controls’ other answers, and none of them is optimal. The window bounds exact maximisers, not approximate ones. We also predicted that tchI would return at least five times as many distinct interior points as the controls, and it returns 4.1 times as many. It answers about as many preferences with an interior point as the exact solver (303 per instance against 295), but these answers fall on 37 distinct points rather than 144, about eight answers per point. Keeping the archive recovers 109. The controls’ archives likewise hold 50–57 distinct interior points against about 9 in their greedy answers, so keeping the samples pays at three objectives as well.

- Section 7.7:

  > With three objectives (Section 7.4), 5 of the 7 predictions held. The two that failed are discussed there: the far-reference controls returned interior points from outside the estimated window, because their answers are approximate, and tchI returned 4.1 rather than at least 5 times as many distinct interior points as the controls, because it repeats its answers.

- Appendix F.4, "Checks":

  > No exact interior answer comes from a preference outside its estimated window, from either reference point, and the ideal side’s exact interior share is 86 times the far side’s. One check of the exact solver failed.
