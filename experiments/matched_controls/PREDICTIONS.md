# matched_controls: what was stated before each run
**Paper:** Appendix F.5 "Matched controls: the reference point alone" (two and three objectives); the matched rows of Table 10; the matched-control paragraphs of Sections 7.3 and 7.4.

This file collects what the design documents said about this experiment before each batch of runs: the questions, and the predictions with their thresholds. Every block quote is a verbatim extract from the scrubbed documents in [`preregistration/`](../../preregistration/README.md); the line numbers are those of the files there, and `[removed: ...]` marks a redaction. The quotes were not edited after the runs; only this compilation is new. Outcomes are not judged here. The last section points to where the paper reports them.

`design11A.md` states ten items: T0 to T4 with three objectives and M0 to M4 with two. It labels T0 and M0 as sanity checks. The exact-solver part was computed before the predictions were written, and the document says so.

## Batches that ran this experiment

| Design document | Written | Run started | Run finished | What it ran for this experiment |
|---|---|---|---|---|
| [`design11A.md`](../../preregistration/design11A.md) | 2026-12-21 (stated in the document) | 2026-12-21 | 2026-12-21 | PMOCO's published KP50 model fine-tuned for 30k steps with four losses in a 2 x 2 design (reference point x scaling and augmentation): 3 seeds with three objectives, 5 seeds with two |

"Round" in the quotes means batch. The sources of the dates are explained in [`preregistration/README.md`](../../preregistration/README.md).

## Stated before the runs

### `preregistration/design11A.md` (written 2026-12-21; run started 2026-12-21)

Section 1, "Why this round" (lines 8-34):

> Paper A's strongest fix on knapsack is a one-line change to PMOCO's loss: measure the Tchebycheff scalarisation from an
> LP estimate of the ideal point instead of from the origin (`tchI`). The theory behind it (prop:window, lem:idealside)
> is about the reference point alone: from a far reference only a narrow window of preferences can reach the interior of
> the front, and from the ideal side almost all of them can. But `tchI` changes three things at once against PMOCO's loss
> `tch`: the reference point, the scaling (every objective divided by its LP bound U_i) and a 1e-3 augmentation term. At
> two objectives it also draws its training conditions differently (c ~ U[0,1] instead of PMOCO's normalised U[0,1]^2).
> So no experiment so far isolates the reference point, and the paper now says so [removed: internal remark]. design10A.md even
> claimed that tch and tchI "differ only in the reference point"; that was wrong.
>
> This round runs the missing corners of a 2 x 2 design, so that each pair differs in the reference point ONLY:
>
> | | reference 0 (far, PMOCO's) | reference U (ideal side, LP-estimated) |
> |---|---|---|
> | raw values, no augmentation | `tch` = min_i p_i z_i (PMOCO's loss) | **`tchU`** = -max_i p_i (U_i - z_i) |
> | values divided by U, augmentation 1e-3 sum z_i/U_i | **`tchS`** = min_i p_i z_i/U_i + aug | `tchI` = -max_i p_i (1 - z_i/U_i) + aug |
>
> (Bold = new. Since -max_i p_i (r_i - z_i) = min_i p_i (z_i - r_i), each row is one formula with r = 0 or r = U.)
> Pair A (`tch`, `tchU`) is PMOCO's recipe with only the reference moved; pair B (`tchS`, `tchI`) is our recipe with only
> the reference moved. Within a pair the preference sampler is the same too.
>
> The theory makes a prediction that can fail. For an exact solver the reference point sets everything and the scaling
> changes almost nothing (section 2, computed). If training follows the theory, a far reference stays poor whether or not
> it is scaled and augmented, and the ideal side wins in both pairs. If instead `tchS` closes most of the gap, the gain
> comes from the scaling or the augmentation, and the window explains exact solvers only.
>
> It is run twice: at three objectives (round 10's benchmark, where the window is 2.3% against 94%) and at two
> objectives (PMOCO's own KP50 benchmark with 40 exact fronts, where the paper's main fix result lives).

Section 2, "Facts from exact solvers (computed before any learned run; not predictions)": the conclusion (lines 72-78):

> So for exact solvers the reference point is the whole story: rescaling moves the window by at most 0.05 points at three
> objectives and 0.1 points at two, and the exact interior share by at most 0.03 points at three objectives (unsupported
> recall by at most 0.7 points at two).
>
> Learned networks are not exact. In round 10 the far-reference controls returned interior points ten times as often as
> an exact far solver (3.3-3.6% against 0.32%) by approximation, and tchI matched the exact ideal rate (27.8% against
> 27.1%). The open question is what the learned networks do when only the reference point moves.

Section 3, "Items" (lines 82-98):

> 1. **Training (GPU), 32 runs.** All start from PMOCO's published KP50 checkpoint (`pmoco3/pmoco_kp50_pretrained.pt`,
>    as in rounds 3-10) and fine-tune for 30k steps, learning rate 1e-4, 64 instances per step, 50 rollouts per instance,
>    advantage divided by its standard deviation, checkpoints at 10k and 20k (all as in rounds 9-10).
>    - Three objectives: the model widened as in round 10 (`pmoco3/pmoco3.py`), losses `tch tchS tchU tchI`, seeds
>      0-2 (12 runs). Preferences uniform on the simplex for all four (round 10's `tch` and `tchI`, rerun here so that
>      all four arms come from one run; their numbers double as a replication of round 10).
>    - Two objectives: PMOCO's model unchanged (`pmoco2/pmoco_budget.py`), losses `tch tchS tchU tchI`, seeds 0-4
>      (20 runs). `tch` and `tchU` use PMOCO's preference sampler and evaluation preferences (1 - t, t); `tchS` and `tchI`
>      use c ~ U[0,1] and evaluation conditions c = t. So within each pair the sampler is the same; between the pairs it
>      is not (the PMOCO-recipe pair keeps PMOCO's sampler).
> 2. **Evaluation (GPU, minutes per checkpoint).** Three objectives: every checkpoint on round 10's 40 instances and 1,105
>    preferences, greedy / sel / arch (as round 10). Two objectives: every checkpoint of a step in one joint evaluation
>    on PMOCO's 40 exact fronts with PMOCO's 101 conditions, greedy / sel / arch, plus the published model (as rounds 5-9).
> 3. **Scoring (CPU).** `summarise11.py`: at three objectives the round-10 scoring for all four exact scalarisations and
>    every learned checkpoint (exact boundary test, exact Pareto check of every interior answer, window per scalarisation
>    in its own coordinates); at two objectives unsupported recall, HV ratio, anchored worst regrets and wins against the
>    exact sweep, and the exact facts of section 2.

Section 5, "How the summary scores" (lines 126-131):

> Three objectives: exactly as round 10 (design10A.md section 5), for each of the four scalarisations with its own
> effective weights (tch, tchU: w = p; tchS, tchI: w = p / U). The window is the estimated window (the nadir estimate can
> only be too high, so the estimated window lies inside the true one). The main number is the **interior-answer share**:
> the share of the 1,000 random preferences whose greedy answer is a Pareto-optimal point off the boundary of the front
> (exact checks). Two objectives: as rounds 5-9: unsupported recall, HV ratio, anchored worst regrets r1 / r2 against
> the exact front, and **beats** = seeds whose r1 and r2 are both below the exact weighted-sum sweep's.

Section 6, "Predictions (stated before the run; checked by summarise11.py)" (the whole section) (lines 135-154):

> All at 30k steps, greedy view (PMOCO's protocol), mean over seeds.
>
> Three objectives:
> - **T0 (sanity, not a claim).** Every arm's HV0 is at least 0.97. If not, that arm is undertrained.
> - **T1 (main test, pair B).** tchI's interior-answer share is at least 5 times tchS's. (Round 10: tchI 7.7 times tch.)
> - **T2 (pair A).** tchU's interior-answer share is at least 5 times tch's.
> - **T3.** Same reference, other treatment: tchS within a factor 2 of tch, and tchU within a factor 2 of tchI.
> - **T4 (replication).** tch and tchI within 25% (relative) of round 10's shares (3.6% and 27.8%).
>
> Two objectives:
> - **M0 (sanity).** Every arm's HV ratio is at least 0.94 (the published model: 0.949).
> - **M1 (main test, pair B).** tchI's unsupported recall is at least 1.5 times tchS's. (Round 5, from scratch: tchI
>   16.0% against the control's 7.9%.)
> - **M2 (pair A).** tchU's unsupported recall is at least 1.5 times tch's.
> - **M3.** tchS within a factor 1.5 of tch, and tchU within a factor 1.5 of tchI.
> - **M4.** tchI and tchU beat the exact sweep in both directions on at least 4 of 5 seeds; tch and tchS on at most 1.
>
> Also reported, without predictions: the sel and arch views, 10k and 20k steps, HV with the nadir as reference at three
> objectives, and every exact fact of section 2 re-checked (F1 no exact interior answer outside its estimated window,
> F3 no point found by anything beats an exact answer, apart from round 10's two known drifts, F4 the exact interior share is set by the reference point).

Section 7, "What the outcomes mean for the paper" (lines 158-170):

> - **T1, T2, M1, M2 and T3, M3 hold.** The reference point is the active ingredient, for trained networks as for exact
>   solvers. The limitations sentence "no experiment changes the reference point alone" goes, Finding C and Section 7 can
>   say "moving the reference point" again, and the 2 x 2 becomes a small table (appendix, one line in 7.3 and 7.4).
> - **T1/M1 fail with T3/M3 failing because tchS is far above tch.** Scaling and augmentation let a far-reference network
>   reach the interior: the fix works, but not for the reason the window gives. The paper then says the window explains
>   exact solvers and the fix's gain in training comes from scaling and augmentation, and the theory section loses its
>   link to the learned fix.
> - **Pair A holds, pair B fails (or the reverse).** The reference point matters without augmentation but not with it
>   (or the reverse); the paper reports both pairs and names the interaction.
> - **Only one of the two benchmarks agrees.** Reported as is; the three-objective result carries the window's
>   m-scaling, the two-objective one the paper's main fix.
> - **T4 fails.** Round 10 does not replicate within 25%; the round-10 numbers in Section 7.4 are then reported with
>   this round's as a range.

## Outcome as reported in the paper

The sentences below are quoted from the text of the paper (line breaks removed; the text extraction writes subscripts on the line, so K_N appears as KN and r_st as rst). They are pointers, not a complete account: see the sections and tables named above. Section 7.7 of the paper collects the predictions that failed.

- Appendix F.5:

  > At three objectives the control and tchI are reruns of Section 7.4’s runs, and they reproduced those runs bit for bit. We stated ten predictions before the run; nine held (Section 7.7).

- Section 7.7:

  > Of the 10 predictions stated before the matched control (Appendix F.5), 9 held, one of them only at its threshold: with three objectives our loss answered 5.0 times as many preferences with an interior point from the ideal point as from the origin, against the at least 5 we predicted. The one that failed: after 30k fine-tuning steps on PMOCO’s two-objective benchmark, neither ideal-point loss beat the sweep on most seeds in PMOCO’s greedy protocol (1 of 5 each, against at least 4 predicted), although both did on 5 of 5 in the sel view. Our 5 of 5 in the greedy protocol (Table 9) comes from training from scratch for 160k steps.

- Appendix F.5, "Two objectives":

  > In the greedy view moving the reference point roughly doubles unsupported recall for both losses, and every ideal-point seed (11.5–14.1%) scores above every origin seed (6.5–7.8%). Rescaling and augmentation change it by 0.2 and 0.6 points. Hypervolume ratios follow the reference point too: 0.954 and 0.953 from the origin, 0.971 and 0.973 from the ideal point. After 30k steps from the published model, neither ideal-point loss beats the exact sweep on most seeds in the greedy view; tchI trained from scratch for 160k steps does (5 of 5, Table 9). In the sel view both ideal-point losses beat it on 5 of 5 seeds.

- Appendix F.5, "Three objectives":

  > In the greedy view, moving the reference point multiplies the interior-answer share by 8.3 with PMOCO’s loss (3.6% to 30.1%) and by 5.0 with ours (5.5% to 27.8%), and every ideal-point seed (26.0–32.4%) scores above every origin seed (2.4–6.2%).
