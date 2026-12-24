# graph_large_hosts: what was stated before each run
**Paper:** Section 7.2 "Large random and community hosts", Table 7; Appendix G.2 "Large hosts against a stronger reference".

This file collects what the design documents said about this experiment before each batch of runs: the questions, and the predictions with their thresholds. Every block quote is a verbatim extract from the scrubbed documents in [`preregistration/`](../../preregistration/README.md); the line numbers are those of the files there, and `[removed: ...]` marks a redaction. The quotes were not edited after the runs; only this compilation is new. Outcomes are not judged here. The last section points to where the paper reports them.

`design4A.md` states four predictions (3a, 3b, 4a, 4b) and `design7A.md` four more (E1a to E1d). Prediction 5 of `design4A.md` (the two sweeps should almost coincide on random hosts) also touches this experiment; it is quoted in `../graph_kn_transfer/PREDICTIONS.md`.

## Batches that ran this experiment

| Design document | Written | Run started | Run finished | What it ran for this experiment |
|---|---|---|---|---|
| [`design4A.md`](../../preregistration/design4A.md) | 2026-12-07 (stated in the document) | 2026-12-07 | 2026-12-07 | 12 random hosts G(N, p) and 8 two-block SBM hosts, N = 50 to 200; reference fronts from the solver and from every policy of the third batch; the policies are not retrained |
| [`design7A.md`](../../preregistration/design7A.md) | 2026-12-09 (stated in the document) | 2026-12-09 | 2026-12-09 | The same samples re-scored against stronger reference fronts, built with a block search at three effort levels |

"Round" in the quotes means batch. The sources of the dates are explained in [`preregistration/README.md`](../../preregistration/README.md).

## Stated before the runs

### `preregistration/design4A.md` (written 2026-12-07; run started 2026-12-07)

Section 0, the questions of the batch (rows for items 3 and 4) (lines 19-20, 23-24):

> | item | question | runs |
> |---|---|---|
> | 3 | Does the K_N result hold on large dense random hosts G(N, p), as Target 4 predicts? | 12 hosts, solver (CPU) + round-3 policies (GPU) |
> | 4 | Two-block SBM hosts: weak and strong communities | 8 hosts, same pipeline |

Section 3, "Core definitions": the reference front on large hosts (lines 135-143):

> - **Large-host reference front (items 3-4).** These hosts have no exact front. The reference is the Pareto envelope
>   of everything found:
>   - stealthsolve's penalised sweep (20 prices) and constrained solves (41 PC budgets, 4 ILS rounds);
>   - every sample of every round-3 policy;
>   - the two trivial attacks.
>
>   Every regret there is therefore a LOWER bound on the true regret, for every method, the oracles included.
>   `solver_pen` scores what stealthsolve's own penalised sweep returned, which is a real sweep with no oracle
>   knowledge.

Section 4, "The items, with pre-stated predictions", opening line (line 147):

> Predictions were written before any run. `summarise4.py` prints each one with HELD / NOT HELD.

Section 4, "Item 3: large dense random hosts (Target 4)" (lines 194-206):

> **Runs.** G(N, p) with N in {50, 100, 200} and p in {0.5, 0.8}, 2 hosts each, f(k) = k. The reference front comes
> from the solver plus every round-3 policy at 12k steps (all 8 arms x 5 seeds).
>
> **Prediction 3a.** At the largest N, the ws-sweep worst stealth regret is at least 1/6 - 0.03 = 13.7% on every host.
> Target 4 is stated as a lower bound. Random hosts break the exact two-block tie that gives K_N its 1/6, so the value
> may be well above 1/6, toward the one-answer-per-price value of about 1/2. The level is not predicted, only the lower
> bound.
>
> **Prediction 3b.** On each N = 200 ER host, the bigNF-bud archive beats the ws sweep in both directions on at least
> 4/5 seeds.
>
> **What the outcomes mean.** If both hold, the K_N transfer story extends to dense random hosts, which answers the
> "beyond K_N" question with data as well as with the Target 4 sketch.

Section 4, "Item 4: two-block SBM" (lines 210-223):

> **Runs.** N in {100, 200}, two equal communities, 2 hosts per cell:
>
> - weak: p_in / p_out = 0.6 / 0.4;
> - strong: p_in / p_out = 0.8 / 0.2.
>
> Same pipeline as item 3. The limit values, from expected-objective fronts with ties counted [removed: pointer to working notes], are
> about 36% (weak) and about 8% (strong).
>
> **Prediction 4a.** On weak SBM, the ws-sweep worst stealth regret is at least 30% on every host.
>
> **Prediction 4b.** Strong SBM has the lowest ws-sweep worst stealth regret of all the large hosts.
>
> The policies may not beat the sweep on strong SBM. If so, that is the regime where a sweep is adequate, and the
> paper reports it as the boundary.

Section 6, "Caveats to keep in mind when reading the results" (the two that concern the large hosts) (lines 271-274, 278-284):

> - Large-host regrets (items 3-4) are lower bounds. The best known front includes the policies' own samples, so a
>   policy that defines part of the front scores zero regret there. This favours every method equally only where the
>   solver is strong. Check `solver_all` against the oracles: if the solver alone is far from the reference, the
>   policies are shaping it.
>
> - Preview, solver only, no policies (7 Dec, while packaging):
>   - two ER hosts at N = 50, p = 0.5, gave ws-sweep worst stealth regret of 40% and 21%;
>   - one weak-SBM host at N = 100 gave 41%;
>   - on all three, ws and ext coincided, as expected with no exact ties.
>
>   The solver-only fronts have about 42 points, and the policy samples make them much denser. Expect host-to-host
>   spread, and read the per-host lines as well as the cell means.

### `preregistration/design7A.md` (written 2026-12-09; run started 2026-12-09)

Section 0, "Why this round", item 1 (lines 10-12):

> 1. **E4 has no exact front.** On the large hosts (N = 50 to 200, round 4) the reference front is the envelope of
>    everything stealthsolve and the learned attackers found. The lambda-sweep's answers are read off that same
>    envelope. A weak reference can make the sweep look worse than it is, or better.

Section 0, previews (rows for the large hosts) and the paragraph that follows the table (lines 20, 22-27, 32-35):

> Previews computed while packaging (not predictions; they set the predictions below):
>
> | what | value |
> |---|---|
> | ER N = 200, p = 0.5 (host 8), round-4 reference | sweep worst st/dm 25.1/14.0; bigNF-bud archive 5.1/7.6, beats the sweep both ways 5/5 |
> | same host, + block search effort 1 (k = 1..3, 2 CPU-min) | sweep 13.5/14.0; bigNF-bud 5.3/7.8 (5/5); bigNF-pen 4.4/6.9 (5/5); big-bud 7.4/11.3 (4/5) |
> | same host, + effort 2 (k = 1..3, 15 CPU-min) | unchanged: sweep 13.5/14.0, learned within 0.1 points |
> | same host, effort-2 points alone (without effort 1) | sweep stealth 8.9. The sweep's number depends on which hull points the reference holds, so the reference levels below are cumulative |
>
> So the E4 sweep regret (25-36% stealth at N = 200 in round 4) is probably an overestimate, while the learned attackers'
> regrets hardly move: the headline "learned attackers beat the sweep on large hosts" looks robust, but the size of the
> sweep's loss there needs the stronger reference. On real networks the coverage numbers make the round-6 failure on
> the grids unsurprising. Karate and lesmis are already covered, so coverage cannot explain those two.

Section 3, "Item 1: E4 against stronger reference fronts", scoring (lines 113-121):

> **Scoring.** `graph/e4ref.py` re-scores round 4's own samples (shipped in `graph/r4/`: hosts, stealthsolve references,
> the 40 round-3 nets sampled on each host). Nothing is re-sampled. The reference grows in four cumulative levels:
>
> 1. **r4**: round 4's reference.
> 2. **+e1**: r4 plus the effort-1 points.
> 3. **+e2**: plus effort 2.
> 4. **+e3**: plus effort 3.
>
> Every baseline and net is scored at every level (`results/e4ref_scores.json`).

Section 6, "Predictions (stated before the run; summarise7.py prints HELD / NOT HELD)" (rows E1a to E1d) (lines 182-187):

> | id | prediction |
> |---|---|
> | E1a | On the ER N = 200 hosts the generous sweep's worst stealth regret drops by more than 5 points from the round-4 reference to the strongest (+e3), on >= 3 of 4 hosts. |
> | E1b | At the strongest reference the bigNF bud and pen archives each beat the generous sweep both ways on >= 8/10 (host, seed) pairs in each ER N = 200 cell (p = 0.5 and 0.8). Round 4: 10/10. |
> | E1c | The bigNF bud/pen archives' worst regrets (mean over seeds) rise by less than 2 points from r4 to +e3 on every ER N = 200 host, in both directions. |
> | E1d | The reference has settled: from +e2 to +e3 the sweep's worst stealth regret moves by at most 2 points on >= 3 of 4 ER N = 200 hosts. If not, E4 is reported as a range. |

Section 6, "What each outcome means for the paper" (lines 198, 200-202):

> **What each outcome means for the paper.**
>
> - **E1a-E1d held:** E4 is reported at the strongest reference, as "the sweep loses about X%, learned attackers about
>   5%". The round-4 25-36% is retired.
> - **E1d not held:** E4 is reported as a range, with the learned-vs-sweep beat counts as the robust part.

## Outcome as reported in the paper

The sentences below are quoted from the text of the paper (line breaks removed; the text extraction writes subscripts on the line, so K_N appears as KN and r_st as rst). They are pointers, not a complete account: see the sections and tables named above. Section 7.7 of the paper collects the predictions that failed.

- Section 7.2:

  > In the archive view the budget policy beats the sweep in both directions on all 10 (host, seed) pairs in 8 of the 10 cells, and on 8 of 10 at G(200, 0.5). At G(100, 0.5) it wins in stealth (5.2% against 13.1%) but loses in damage (8.8% against 6.4%), so it beats the sweep on no pair there. The pen policy gives the same counts.

- Section 7.2:

  > Adding the block search moved the sweep’s worst rst on the four N = 200 random hosts from 25–36% to 8–17% and raised the learned archives’ regrets by 1.3–2.7 points; its highest effort level moved the sweep by at most one point.

- Section 7.2:

  > The sweep itself loses 11–21% of pairs on G(N, ρ). At N = 200 and ρ = 0.8 it loses 16.4% / 17.3%, close to the K200 values of 16.7% / 19.3%. At ρ = 0.5 it loses less than 1/6, which Theorem 17 allows at this size.

- Section 7.7:

  > Against the stronger large-host reference, the learned archives’ regrets rose by up to 2.7 points, more than the 2 we predicted. On real networks neither the budget range nor per-host fine-tuning made the learned attacker competitive (Section 7.6).

- Appendix G.2, "Large hosts against a stronger reference":

  > Re-scoring the policies of Table 7 against references of increasing strength (first the envelope of stealthsolve and the policies’ samples, then adding each block-search level) lowered the generous sweep’s worst stealth regret on the four N = 200 random hosts from 25.1, 34.9, 26.5 and 36.1% to 7.9, 14.0, 16.7 and 16.0%, and raised the learned archives’ worst regrets by 1.3 to 2.7 points (we had predicted under 2). On G(50, 0.5) the sweep’s number rose instead (16.0 → 21.3%), because the new points there were unsupported. The beat counts fell where the sweep’s damage regret fell most. On G(100, 0.5) it fell from 18.3 to 6.4%, and the archives of the bud and pen policies without the size input now lose in damage on every pair; in the sel view the counts fell on the ρ = 0.5 hosts and on G(50, 0.8).
