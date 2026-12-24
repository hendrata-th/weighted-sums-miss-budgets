# graph_kn_transfer

The learned graph attackers on the complete host K_N, N = 20, 40, 80, 120, 200, against the exact front. The
policies were trained on small random hosts and never on a complete host. For f(k) = k the exact front of K_N
comes from a dynamic program over block sizes (`exact/kn_dp.py`; every job computes it), so regrets are exact,
and Theorems 9 and 16 give the sweep's own loss. The question: does a policy trained on N ≤ 48 still beat the
exact sweep at N = 200? It does when it is not told the host's size; the size input N/32 is the one that fails,
and clamping it at test time repairs it.

Paper: Table 6 and Section 7.2, "Transfer to K_N up to N = 200" (parts `r3` and `r4`); Appendix G.2, "Checkpoint
selection" (`r3` with `diag3.json`). Parts `r1`, `r2` and `r2long` are the same test on the small set-up of
rounds 1-2.

Nothing is trained here. The checkpoints are those of [graph_small_hosts](../graph_small_hosts/README.md).

## Parts

| Part | Round | Checkpoints scored | Result files |
|---|---|---|---|
| `r1` | 1 | `round01/g_<mode>_lin_s<seed>.pt`: 16 labels, 4 modes × seeds 0-4 = 20 | `round01/kn_transfer_N<N>.json` |
| `r2` | 2 | the same 20 and `round02/g_<mode>_lin_K256_s<seed>.pt` (256 labels, 20), in one job | `round02/kn_transfer_N<N>.json` |
| `r2long` | 2, long | `round02_long/g_<mode>_lin_s<seed>.pt` and `g_<mode>_lin_K256_s<seed>.pt` (20000 steps), 40 | `round02_long/kn_transfer_N<N>.json` |
| `r3` | 3 | `round03/g3_<arm>_<mode>_s<seed>_t<step>.pt`, all 40 of a step, steps 2000, 4000, 8000, 12000 | `round03/kn3_N<N>_t<step>.json` |
| `r4` | 4, item 6 | the round-3 checkpoints with a size input and not `ws` (arm `big`: `tch bud pen`; arm `bigD`: `bud pen`; 25 per step), size input clamped at 1.5 (`--size_cap 1.5`), N = 120 and 200 | `round04/kn4cap_N<N>_t<step>.json` |

One job per N (and step). Per policy: 41 conditions × 64 samples, 32 samples for N > 100 (fixed in
`src/graph/kn_transfer.py`). A result file is a list with one row for its N: per policy the views `sel` and
`arch`, the row `oracle_ws` (the generous sweep: every supported point) and the row `oracle_ext` (the practical
sweep: extreme points only). `oracle_ext` was added in round 4; the stored files of rounds 1-3 do not have it, a
rerun of any part does. In the `r4` files the policy names carry `-cap` (for example `big-bud-t12000-cap_s0`).

`round03/diag3.json` (training diagnostics of every round-3 checkpoint: entropy, distinct samples, validation
scores) is not written by this script. The round-3 summary writes it from the checkpoints, the knapsack and
PMOCO ones of that round included, one entry per checkpoint file (so the entries of the earlier steps need the
earlier-step checkpoints, see below):

    python tables/summarise/summarise03.py --ckpt runs/ckpt/round03 --out <folder> > <folder>/summary3.txt

## Who reads the result files

| File | Read by |
|---|---|
| `round01/kn_transfer_N<N>.json` | `tables/summarise/summarise01.py` |
| `round02/`, `round02_long/kn_transfer_N<N>.json` | `tables/summarise/summarise02.py` |
| `round03/kn3_N<N>_t<step>.json` | `tables/table06_kn_transfer.py` (Table 6: all four steps), `table01_graph_rows.py` and `text_appG2_graph.py` (N = 200), `summarise/summarise03.py`, `summarise/summarise04.py` |
| `round04/kn4cap_N<N>_t<step>.json` | `tables/table06_kn_transfer.py` (the clamped rows, the practical sweep), `table01_graph_rows.py` (N = 200), `summarise/summarise04.py` |
| `round03/diag3.json` | `tables/text_appG2_graph.py` (checkpoint selection), `summarise/summarise03.py` |

## Run

    experiments/graph_small_hosts/run.sh             # first: trains the policies (or unpack the release checkpoints)
    DEVICES="cuda:0 cuda:1" P=8 experiments/graph_kn_transfer/run.sh
    SMOKE=1 experiments/graph_kn_transfer/run.sh     # CPU, under a minute; after SMOKE=1 graph_small_hosts/run.sh
    PARTS="r3 r4" DEVICES=auto experiments/graph_kn_transfer/run.sh

From the release checkpoints: unpack them and point `CKPT` at the folder that holds `round01/`, `round02/`,
`round02_long/` and `round03/`.

    CKPT=/path/to/checkpoints DEVICES=cuda:0 experiments/graph_kn_transfer/run.sh

The release archives `ckpt_roundNN.tar` hold only the final step of every training run. From them alone `r1`, `r2` and `r2long` write
all their files, and `r3` and `r4` write the step-12000 files (`kn3_N<N>_t12000.json`, `kn4cap_N<N>_t12000.json`);
the jobs of steps 2000, 4000 and 8000 are skipped with a notice. Table 6 counts 20 pairs per arm, 5 seeds × 4
checkpoint steps, so three quarters of its pairs, and the checkpoint-selection result of Appendix G.2, need the
earlier-step checkpoints `g3_<arm>_<mode>_s<seed>_t2000.pt`, `_t4000.pt` and `_t8000.pt`. Those are in the separate
archive `ckpt_round03_steps.tar`. To train them here instead: `PARTS=r3 experiments/graph_small_hosts/run.sh` with a
`CKPT` folder that does not hold the round-3 release checkpoints, then this script with the same `CKPT`.

Rounds 1 and 2 ran this test on the CPU with one thread, so parts `r1`, `r2` and `r2long` do the same whatever
`DEVICES` says. Run on the original checkpoints, they reproduced every number of the 15 stored files exactly
(the rerun files also hold `oracle_ext`, and those of `r1` the metrics added in round 2). Rounds 3 and 4 ran on
GPUs; a rerun of `r3` and `r4` draws other samples and differs from the stored files by sampling noise. Scoring
the original step-12000 checkpoints again on a CPU gave the same count of seeds beating the sweep for every arm
and N, with and without the clamp, and seed-mean worst regrets within 1.6 points. The oracle rows are exact
everywhere.

## Original runs

| Round | Jobs | One job | Where |
|---|---|---|---|
| 1 | 5 | 0.3-2.2 minutes (N = 200 the longest), 5 CPU-minutes in all | CPU, one thread per job |
| 2 | 5 | 0.5-5.2 minutes, 11 CPU-minutes in all | CPU, one thread per job |
| 2, long | 5 | 0.5-4.5 minutes, 10 CPU-minutes in all | CPU, one thread per job |
| 3 | 20 | 0.1-0.6 minute | GPU (5 in use) |
| 4 | 8 | 0.2-0.3 minute | GPU (3 in use) |

## See also

[PREDICTIONS.md](PREDICTIONS.md); the designs written before each round:
[design1A.md](../../preregistration/design1A.md), [design2A.md](../../preregistration/design2A.md),
[design3A.md](../../preregistration/design3A.md), [design4A.md](../../preregistration/design4A.md) (item 6).
