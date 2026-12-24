# graph_real_networks: what was stated before each run
**Paper:** Section 7.6 "Real networks", Table 12; Appendix G.2 "Real networks: what we tried" and "Real networks".

This file collects what the design documents said about this experiment before each batch of runs: the questions, and the predictions with their thresholds. Every block quote is a verbatim extract from the scrubbed documents in [`preregistration/`](../../preregistration/README.md); the line numbers are those of the files there, and `[removed: ...]` marks a redaction. The quotes were not edited after the runs; only this compilation is new. Outcomes are not judged here. The last section points to where the paper reports them.

`design6A.md` states three predictions (G1 to G3) and `design7A.md` six more (E2a to E2f). Both documents list previews that were computed before the predictions were written; they are quoted with them.

## Batches that ran this experiment

| Design document | Written | Run started | Run finished | What it ran for this experiment |
|---|---|---|---|---|
| [`design6A.md`](../../preregistration/design6A.md) | 2026-12-08 (stated in the document) | 2026-12-08 | 2026-12-08 | Five power grids and two social networks: exact fronts by MIP where they finish, the solver elsewhere; the dense-trained policies of the third batch and a new sparse-trained arm |
| [`design7A.md`](../../preregistration/design7A.md) | 2026-12-09 (stated in the document) | 2026-12-09 | 2026-12-09 | The same hosts and ten sparse random look-alikes, with budgets on the front's range, per-host fine-tuning from three starting points, and a control without the range fix |

"Round" in the quotes means batch. The sources of the dates are explained in [`preregistration/README.md`](../../preregistration/README.md).

## Stated before the runs

### `preregistration/design6A.md` (written 2026-12-08; run started 2026-12-08)

Section 0, "Why this round", item 3 (line 15):

> 3. **Real networks.** Every graph host so far is random or complete.

Section 0, previews (rows for the real networks) and the paragraph that follows the table (lines 17, 19-20, 24-31, 33-37):

> Previews computed while packaging (not predictions; they set the predictions below):
>
> | what | value |
> |---|---|
> | 30-bus grid, exact front (MIP, 13 min on a busy CPU) | 46 Pareto points, 5 unsupported (11%) |
> | 30-bus grid, generous sweep worst regret | stealth 1.4% of pairs (6.1% of the front's PC range); damage 1.0% |
> | 30-bus grid, cheapest stealthy attack | zero suspicion already cuts connected pairs from 435 to 98 |
> | 39-bus grid, exact front (MIP, 7 min) | 42 Pareto points, 3 unsupported (7%); sweep worst regret stealth 0.3% of pairs (2.7% of range), damage 2.4% |
> | stealthsolve against the exact fronts | finds 45 of 46 exact points (30-bus) and 38 of 42 (39-bus) |
> | grids, practical sweep (one extreme answer per price) | damage regret 18% (30-bus) and 17% (39-bus); stealth 2.3% and 1.1% |
> | karate club, solver envelope (MIP runs in the round) | 53 points, 42% unsupported; sweep worst regret stealth 23.0% of pairs (24.4% of range), damage 13.4% |
> | Les Miserables, solver envelope | 75 points, 52% unsupported; sweep worst regret stealth 5.7% of pairs (7.1% of range), damage 5.2% |
>
> So the power grids look like a scope result for the generous sweep: on sparse grids the front is nearly convex and it
> loses little. A practical sweep still loses 17-18% in damage there, because the grid fronts have long straight edges
> whose inner points are supported but not extreme (the K_N two-block tie again). The two social graphs are denser and
> are the contrast. The karate club shows a large gap; Les Miserables has many unsupported points but shallow scallops.
> Envelope regrets are lower bounds.

Section 3, "Definitions": real hosts and the sparse arm (lines 116-125):

> - **NEW, real hosts.** Graph objectives as before, f(k) = k: PC = connected pairs, Susp = red 2-paths. The reference
>   front is exact where a MIP proved it (`exact`); otherwise it is the envelope of everything found (`envelope`), and
>   then every regret is a lower bound. Graph regrets are reported in two units:
>   - paper units: PC / C(N,2) and Susp / Smax;
>   - range units (`_rng`): PC divided by the front's PC range. On a sparse grid a zero-suspicion attack already
>     disconnects most pairs, so the front spans only a small part of C(N,2), and paper units make every regret look
>     small.
> - **NEW, sparse arm.** The round-3 recipe (bigNF: no size input, K = 256, N log-uniform on [8, 48], 12k steps). The
>   only change is the training host law: G(N, d/(N-1)) with mean degree d ~ U[2, 5], against round 3's density
>   p ~ U[0.3, 0.85].

Section 4, "Runs and pre-stated predictions", opening line (line 129):

> `summarise6.py` prints each prediction with HELD or NOT HELD. "Seeds" means at least 4/5.

Section 4, "Item 3: real networks (CPU and GPU)" (lines 167-186):

> **Hosts.**
> - Five IEEE power-grid test cases from MATPOWER: 30, 39, 57, 118 and 300 buses, average degree 2.4-3.0.
> - Two classic social networks, denser: Zachary's karate club (N = 34, average degree 4.6) and Les Miserables
>   co-appearances (N = 77, average degree 6.6).
>
> **References.**
> - Exact fronts by MIP: the 30- and 39-bus grids are shipped; the 57-bus grid and the karate club are computed in the
>   run, each capped at 6 h. A front that does not finish joins the envelope.
> - stealthsolve on every host. Its PC budgets now span the front's PC range, not all of C(N,2).
>
> **Policies.**
> - Every round-3 policy at 12k steps (all arms, from R3), as in round 4.
> - The new sparse arm: ws, tch, bud and pen, 5 seeds each.
>
> - **G1.** On every power grid, the generous sweep's worst stealth regret is at most 5% of pairs (paper units) and at
>   most 30% of Pareto points are unsupported. This is the scope statement: the gap is small on sparse grids.
> - **G2.** On at least one social graph, the sweep's worst stealth regret is at least 10% of pairs.
> - **G3.** On every host, the sparse-trained `bud` attacker (arch) comes within 1 point of the sweep or better, in both
>   directions (range units), on at least 4/5 seeds. The table also lists the dense-trained `bigNF` attackers for
>   comparison; no prediction is made for them.

Section 5, "What the outcomes mean" (rows G1 to G3) (lines 190-191, 195-198):

> | outcome | reading |
> |---|---|
> | G1 holds | Unsupported points barely matter on sparse power grids. The paper should say so; the gap is a property of dense or community-structured hosts, consistent with the theory (dense quasirandom hosts) and the SBM results. |
> | G1 fails | Real grids have scallops too: a stronger external-validity result than expected. |
> | G2 holds | Real, denser networks show the gap; that is the real-network example for the paper. |
> | G3 fails while bigNF does no better | The learned attacker does not transfer to sparse real hosts at this training budget; report the sweep result alone for item 3. |

Section 6, "Caveats" (the two that concern the real networks) (lines 205-209):

> - A MIP front is exact only if every solve was proved optimal; the JSON says `"exact": true` only then. On the karate
>   club (and, less likely, the 57-bus grid) the MIP may stop at its 6-hour cap. Its points still join the envelope,
>   and the host is then scored against the envelope.
> - Envelope regrets (118- and 300-bus grids, Les Miserables, possibly karate) are lower bounds for every method,
>   including the sweep.

### `preregistration/design7A.md` (written 2026-12-09; run started 2026-12-09)

Section 0, "Why this round", item 2 (lines 13-16):

> 2. **Learned attackers did not transfer to real networks** (G3 failed). No arm beat the sweep both ways on any host.
>    Packaging this round turned up a concrete suspect: **budget coverage**, the knapsack lesson of rounds 4 and 5. The
>    attacker is asked for budgets PC <= c * C(N,2) with c on [0, 1]. On a sparse grid a zero-suspicion attack already
>    cuts most pairs, so the front ends at a small PC and most budgets ask for nothing.

Section 0, previews (rows for the real networks) and the paragraph that follows the table (lines 20, 22-23, 28-29, 32-35):

> Previews computed while packaging (not predictions; they set the predictions below):
>
> | what | value |
> |---|---|
> | budgets that land on the front in round 6 (41 budgets on [0, 1]) | case30 10, case39 5, case57 6, case118 8, case300 18, karate 38, lesmis 33 |
> | round-6 learned archives on the grids, worst stealth regret in range units | 69% to 342% (they never find the cheap zero-suspicion cut; karate and lesmis are fine on this count) |
>
> So the E4 sweep regret (25-36% stealth at N = 200 in round 4) is probably an overestimate, while the learned attackers'
> regrets hardly move: the headline "learned attackers beat the sweep on large hosts" looks robust, but the size of the
> sweep's loss there needs the stronger reference. On real networks the coverage numbers make the round-6 failure on
> the grids unsurprising. Karate and lesmis are already covered, so coverage cannot explain those two.

Section 4, "Item 2: real networks": hosts, the budget-range fix and the arms (lines 125-130, 132-141, 143-152):

> **Hosts.** The 7 real hosts of round 6, and 10 new **sparse random look-alikes**.
>
> - The look-alikes are `er_<grid>_<r>`: G(N, M) with exactly the grid's N and number of edges, two per grid, seeded and
>   stored in `graph/hosts7.json` (`graph/make_hosts7.py`).
> - They are in the same law as round 6's sparse training hosts (mean degree 2-5). So they tell sparsity apart from
>   grid topology. Like sparse G(N, p), they have a few isolated vertices.
>
> **The budget-range fix** (`grid_hosts.chi`).
>
> - The budget is put on [0, chi(host)] instead of [0, 1], with chi = min(1, 1.6 * pc_top / C(N,2)).
> - pc_top is the PC of the least suspicious answer of stealthsolve's penalised sweep. It is shipped in
>   `graph/anchors7.json` and recomputed by `grid_hosts.py anchor` if missing.
> - The network still sees the budget itself, so old checkpoints need no change.
> - The 60% margin covers case300, the one host where the solver's least suspicious answer is not at zero suspicion
>   (PC 12,423 at Susp 8, while a zero-suspicion attack at PC 19,459 exists).
> - chi: case30 0.36, case39 0.16, case57 0.21, case118 0.45, case300 0.44, karate and lesmis 1 (already covered),
>   look-alikes 0.24-0.86.
>
> **Arms.**
>
> | arm | what | evaluation tag |
> |---|---|---|
> | range fix, no retraining | every round-3 `g3_*_t12000` and round-6 `g6_sparse_*_t12000` net (60) sampled with budgets on [0, chi], on all 17 hosts | `r7m` |
> | round-6 protocol on the look-alikes | the same 60 nets, budgets on [0, 1], on the 10 look-alikes (the real hosts' round-6 samples are shipped in `graph/r6/`) | `r6` |
> | `ftR3` | per-host training from round-3 `g3_bigNF_bud_s<seed>_t12000`, budgets on [0, chi], seeds 0-4 | `ft` (and `ftu`) |
> | `ftR6` | the same from round-6 `g6_sparse_bud_s<seed>_t12000` | `ft` (and `ftu`) |
> | `scr` | the same from scratch | `ft` (and `ftu`) |
> | `ftR3nm` | control: from round 3 with budgets on [0, 1] (grids only; karate and lesmis have chi = 1) | `ftu` (and `ft`) |

Section 6, "Predictions (stated before the run; summarise7.py prints HELD / NOT HELD)" (rows E2a to E2f) (lines 182-183, 188-193):

> | id | prediction |
> |---|---|
> | E2a | Budgets on the front's range alone (no retraining) cut the worst stealth regret (range units, archive) of bigNF-bud and sparse-bud by at least a third, on >= 3 of the 4 grids case30/39/57/118. |
> | E2b | Per-host training with the range fix (ftR3 and ftR6, last checkpoint, archive) brings the worst stealth regret below 10% of the front's PC range on >= 4/5 seeds on case30, case39 and case57 (round 6: 69-342%). |
> | E2c | The range fix matters: ftR3 has a lower worst stealth regret than ftR3nm (each evaluated on its own training range) on >= 4/5 seeds on each of case30, case39, case57. |
> | E2d | On karate (sweep 23.0% stealth, certified) ftR3 or ftR6 beats the generous sweep both ways (paper units) on >= 3/5 seeds. Round 6: wins stealth (15 vs 23), loses damage (17 vs 4). |
> | E2e | Per-host training beats the practical sweep (one answer per price) both ways (range units) on >= 4/5 seeds, for ftR3 or ftR6, on each of case30, case39, case57, case118. |
> | E2f | Sparsity, not grid topology: the round-6 sparse-bud archive's worst stealth regret (range units, budgets on [0, 1]) on the look-alikes is at least half of that on the matching grid, for >= 4 of 5 grid sizes. |

Section 6, "What each outcome means for the paper" (lines 198, 203-207):

> **What each outcome means for the paper.**
>
> - **E2a or E2b held:** the real-network failure becomes a coverage result. It connects to the coverage lemma (Target 5)
>   and to the PMOCO budget-range fix of round 5, the same mechanism in a second domain.
> - **E2a-E2c not held:** the claims stay scoped to random hosts, knapsack and TSP, and real networks remain a
>   measurement of the gap. E2f then says whether to blame sparsity or grid structure.
> - **E2d held:** karate is the one real host where a learned attacker beats the sweep both ways.

## Outcome as reported in the paper

The sentences below are quoted from the text of the paper (line breaks removed; the text extraction writes subscripts on the line, so K_N appears as KN and r_st as rst). They are pointers, not a complete account: see the sections and tables named above. Section 7.7 of the paper collects the predictions that failed.

- Section 7.6:

  > On power grids with exact fronts the generous sweep is nearly complete. It loses at most 1.4% of pairs and 2.4% of suspicion, and only 7–21% of the front is unsupported. The loss there is in the practical sweep. Many front points lie on long straight hull edges, and one answer per price loses 12–18% of the maximum suspicion

- Section 7.6:

  > There the generous sweep loses at least 23.0% of all pairs (129 of 561) at the budget Susp ≤ 10, and this is certified (Proposition 24).

- Section 7.6:

  > The learned attackers fail on sparse hosts. No learned attacker beats the generous sweep in both directions on any real network, on any seed, in any variant we tried, and none beats even the practical sweep on a grid. On the grids and Les Misérables they lose in both directions. On the karate club they win in stealth (14–15% against 23%) but lose in damage (14–18% against 4%).

- Section 7.7:

  > Against the stronger large-host reference, the learned archives’ regrets rose by up to 2.7 points, more than the 2 we predicted. On real networks neither the budget range nor per-host fine-tuning made the learned attacker competitive (Section 7.6).

- Appendix G.2, "Real networks: what we tried":

  > Three pre-stated predictions about the budget range failed. Moving the budgets onto the front’s range, without retraining, does not cut the learned archives’ stealth regret by a third on the grids (anchored, the change is between −11% and +10%); policies conditioned only on budgets in [0, χ] never return a zero-suspicion attack, so unanchored they lose most of the pairs at the smallest stealth budgets. Fine-tuning with the range is not better in stealth than fine-tuning without it (1 to 3 of 5 seeds per grid), only in damage (5 of 5). And fine-tuning brings the stealth regret nowhere near 10% of the front’s range. On the random controls the sparse-trained model’s stealth regret, in units of the front’s range, is a fifth to a half of that on the matching grids; anchored, it is within a factor of two at four of five sizes. The grids are harder mainly at the zero-suspicion end, where the best attack is a matching cut.
