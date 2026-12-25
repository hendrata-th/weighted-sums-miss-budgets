#!/usr/bin/env bash
# graph_large_hosts: the learned graph attackers on twenty large hosts, against the best known front.
#
# Hosts with 50 to 200 vertices (twelve G(N, rho), eight two-community SBM; fixed by seed, rebuilt on demand) are
# too large for an exact front. The reference front of a host is the Pareto envelope of everything found on it:
#   - stealthsolve (the framework's solver; ext/stealthsolve, fetched by src/fetch_third_party.sh): a penalised
#     sweep over 20 prices and 41 budget-constrained solves                                      (round 4)
#   - every sample of every policy of the large set-up (40 policies at 12000 steps)              (round 4)
#   - a block search over block-size vectors (exact/blocksearch.py), k = 1..12 big blocks, at three effort
#     levels e1, e2, e3                                                                          (round 7)
# No reference front here is exact and none comes from the mixed-integer program. Every regret is a lower bound
# on the true regret; the sweep's rows are read off the reference itself (see the README).
# Paper: Table 7 and Section 7.2, "Large random and community hosts"; Appendix G.2, "Large hosts against a
# stronger reference"; Appendix F.6 (the block search).
#
# Nothing is trained here. The policies are the round-3 checkpoints g3_*_t12000.pt of
# experiments/graph_small_hosts: run it first into the same OUT, or unpack the release checkpoints into $CKPT.
#
# Parts, in round order (PARTS="r4" runs only that one):
#   r4   round 4, items 3-4: the hosts, one stealthsolve front per host (CPU), the 40 policies sampled on every
#        host (41 budgets x 64 samples, 32 samples for N > 100), and the scores against the envelope of both.
#          -> round04/big_hosts.json, big_ref_<id>.json, big_pol_t12000_<id>.json, big_scores.json
#   r7   round 7, item 1: the block search (20 hosts x 12 values of k x 3 efforts = 720 CPU jobs) and the scores
#        at four cumulative reference levels: r4, +e1, +e2, +e3. Starts from the r4 files, copied into round07/.
#          -> round07/big_block_<effort>_k<k>_<id>.json, e4ref_scores.json (and the copies of the r4 files)
# stealthsolve and the block search are seeded: a rerun reproduces big_ref_* and big_block_* exactly. The policy
# samples depend on the device and on the order of the checkpoints, so big_pol_* (and with it the reference
# envelope) differs from the stored files by sampling noise. To score against the paper's own samples, copy
# results/graph_large_hosts/round04/big_{hosts,ref_*,pol_*}.json into $OUT/graph_large_hosts/round04/ and run
# PARTS=r7. Solver outputs that already exist are kept, as in the original scripts.
#
# Usage (first: src/fetch_third_party.sh stealthsolve; the python needs numba):
#   DEVICES="cuda:0 cuda:1" P=8 PCPU=8 experiments/graph_large_hosts/run.sh
#   SMOKE=1 experiments/graph_large_hosts/run.sh                     # CPU, about a minute; the numbers mean nothing
#   PARTS="r7" PCPU=16 experiments/graph_large_hosts/run.sh          # CPU only
#   CKPT=/path/to/checkpoints DEVICES=cuda:0 experiments/graph_large_hosts/run.sh   # from the release checkpoints
#
# Seeds: policies of seeds 0-4; host seeds 1000 + id; solver and block-search seeds derived from the host seed.
# Original runs:
#   round 4  stealthsolve: 20 jobs, 8 at a time, 17 CPU-hours in all (0.9-1.0 minute at N = 50, 6-10 minutes at
#            N = 100, 78-159 minutes at N = 200), finished 2.7 hours after the start; policy sampling: 20 jobs of
#            0.1-0.3 minute on 3 GPUs; scoring 12 seconds
#   round 7  block search: 720 jobs, 16 at a time, 23 CPU-hours in all (e1 1.3, e2 5.3, e3 16.8 CPU-hours; one
#            job at most 1.4, 7.1 and 22 minutes; the N = 200 hosts take 92% of it); scoring 1 minute
source "$(dirname "$0")/../_lib.sh"
export LC_ALL=C     # checkpoint lists in plain byte order, as in the original runs (the order fixes the sampling stream)

SEEDS="0 1 2 3 4"
G3="big_ws big_tch big_bud big_pen bigNF_bud bigNF_pen bigD_bud bigD_pen"   # round 3: arm_mode
T3=12000                                                  # the round-3 policies' final step
IDS="8 9 10 11 16 17 18 19 4 5 6 7 12 13 14 15 0 1 2 3"   # the 20 hosts, largest first (N = 200, 100, 50)
HOSTFLAG=""
SVG=41; SVL=20; SVI=4                                     # stealthsolve: PC budgets, prices, ILS rounds
BG=41; BS=64                                              # policy sampling: budgets x samples
KS="1 2 3 4 5 6 7 8 9 10 11 12"                           # block search: numbers of big blocks
EFFORTS="e1|1|2 e2|3|8 e3|6|20"                           # block search: tag|restarts|ILS rounds
if [ "$SMOKE" = 1 ]; then         # the shrink values of the rounds' own smoke runs (policies as in graph_small_hosts)
  SEEDS=0; G3="big_ws big_pen bigNF_pen bigD_pen"; T3=6; IDS="0 1"; HOSTFLAG="--smoke"     # two hosts of 30 vertices
  SVG=5; SVL=3; SVI=1; BG=5; BS=8; KS="1 2"; EFFORTS="e1|1|1 e2|1|1 e3|1|1"
fi
C3=$CKPT/round03
need "run src/fetch_third_party.sh stealthsolve" "$PAPER_EXT/stealthsolve/stealthsolve.py"

# solver OUTPUT LOG CMD...   a CPU-only solver job (stealthsolve, block search), skipped when OUTPUT exists
solver() { train "$@"; }
# The solver jobs run in their own queue of PCPU jobs beside the sampling jobs: a block "( P=$PCPU; ...; wait ) &".

# ---- round 4, items 3-4: hosts, stealthsolve fronts, policy samples, scores against their envelope ----
if part r4; then
  for a in $G3; do for s in $SEEDS; do
    need "run experiments/graph_small_hosts/run.sh first, or unpack the release checkpoints into \$CKPT" "$C3/g3_${a}_s${s}_t$T3.pt"
  done; done
  O=$(rdir round04)
  "$PY" "$SRC/graph/big_hosts.py" hosts --res "$O" $HOSTFLAG > "$LOGS/r4_big_hosts.log" 2>&1
  ( P=$PCPU
    for i in $IDS; do
      solver "$O/big_ref_$i.json" "r4_big_solve_$i" "$PY" "$SRC/graph/big_hosts.py" solve --res "$O" --ids "$i" --G "$SVG" --L "$SVL" \
        --ils "$SVI"
    done; wait ) &
  c=$(ckpts "$C3/g3_*_t$T3.pt")
  for i in $IDS; do
    have "big_pol_t${T3}_$i" $c && job "r4_big_policy_$i" "$PY" "$SRC/graph/big_hosts.py" policy --res "$O" --ckpts $c --ids "$i" \
      --tag "t$T3" --G "$BG" --S "$BS" --device DEV
  done
  wait
  job r4_big_score "$PY" "$SRC/graph/big_hosts.py" score --res "$O"
  wait
fi

# ---- round 7, item 1: block search, and the scores at the four reference levels (Table 7 uses the last) ----
if part r7; then
  O4=$RES/round04; O=$(rdir round07)
  need "run PARTS=r4 of this script first, or copy big_hosts.json, big_ref_*.json and big_pol_*.json of results/$EXP/round04 there" \
    "$O4/big_hosts.json"
  cp "$O4"/big_hosts.json "$O4"/big_ref_*.json "$O4"/big_pol_*.json "$O/"       # reference level "r4"
  ( P=$PCPU; export NUMBA_NUM_THREADS=1
    for spec in $EFFORTS; do IFS='|' read -r e restarts ils <<< "$spec"
      for i in $IDS; do for k in $KS; do
        solver "$O/big_block_${e}_k${k}_$i.json" "r7_block_${e}_k${k}_$i" "$PY" "$EXACT/blocksearch.py" --res "$O" --ids "$i" --ks "$k" \
          --R "$restarts" --ils "$ils" --tag "$e"
      done; done
    done; wait ) &
  wait
  job r7_e4ref "$PY" "$SRC/graph/e4ref.py" --res "$O"
  wait
fi

finish
