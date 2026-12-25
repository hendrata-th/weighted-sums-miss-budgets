#!/usr/bin/env bash
# graph_kn_transfer: the learned graph attackers on the complete host K_N, N = 20..200, against the exact front.
#
# Policies trained on small random hosts, never on a complete host, are scored on K_N. For f(k) = k the exact
# front of K_N comes from a dynamic program over block sizes (exact/kn_dp.py; every job computes it, in under a
# second at N = 200), so the regrets are exact and the sweep's own loss is known (Theorems 9 and 16).
# Paper: Table 6 and Section 7.2, "Transfer to K_N up to N = 200" (parts r3 and r4; the practical-sweep row is
# "oracle_ext" of the r4 files); Appendix G.2, "Checkpoint selection" (r3 with diag3.json, see the README).
# Parts r1, r2 and r2long are the same test on the small set-up of rounds 1-2 (round summaries).
#
# Nothing is trained here. The policies are those of experiments/graph_small_hosts: run it first into the same
# OUT, or unpack the release checkpoints into $CKPT.
#
# Parts, in round order (PARTS="r3 r4" runs only those):
#   r1      round 1: the 20 16-label f = k policies (modes ws bud pen tch x seeds 0-4, 4000 steps).
#                                                                        -> round01/kn_transfer_N<N>.json
#   r2      round 2: the same 20 policies and the 20 256-label ones, 40 in one job.
#                                                                        -> round02/kn_transfer_N<N>.json
#   r2long  round 2, long: the 40 f = k policies trained for 20000 steps. -> round02_long/kn_transfer_N<N>.json
#   r3      round 3: the large set-up at steps 2000, 4000, 8000 and 12000; per step 40 checkpoints (arms big:
#           ws tch bud pen, bigNF: bud pen, bigD: bud pen, x seeds 0-4). -> round03/kn3_N<N>_t<step>.json
#   r4      round 4, item 6: the round-3 checkpoints that have a size input, without the ws ones (big: tch bud pen,
#           bigD: bud pen; 25 per step), with the input N/32 clamped at its training maximum 1.5, on N = 120 and
#           200.                                                         -> round04/kn4cap_N<N>_t<step>.json
# One job per N (and step), N = 20, 40, 80, 120, 200. Per policy 41 conditions x 64 samples, 32 samples for
# N > 100 (fixed in src/graph/kn_transfer.py). A job with no checkpoint in $CKPT is skipped with a notice: the
# release archives ckpt_roundNN.tar hold only the final step of every run, so from them alone r3 and r4 write the
# step-12000 files only; steps 2000, 4000 and 8000 (three of the four checkpoints per seed in Table 6) need
# ckpt_round03_steps.tar as well, or the round-3 training of graph_small_hosts to be run here.
#
# Usage:
#   DEVICES="cuda:0 cuda:1" P=8 experiments/graph_kn_transfer/run.sh
#   SMOKE=1 experiments/graph_kn_transfer/run.sh                     # CPU, under a minute; the numbers mean nothing
#   PARTS="r3 r4" DEVICES=auto experiments/graph_kn_transfer/run.sh
#   CKPT=/path/to/checkpoints experiments/graph_kn_transfer/run.sh   # from the release checkpoints
#
# Original runs (one job per file): rounds 1 and 2 ran these jobs on the CPU, one thread each, 0.3-5.2 minutes
# per job (N = 200 the longest), 5-11 CPU-minutes per round; rounds 3 and 4 ran them on GPUs, 0.1-0.6 minute per
# job (20 jobs in round 3, 8 in round 4). Parts r1, r2 and r2long therefore stay on the CPU whatever DEVICES is,
# and reproduce the stored numbers exactly; r3 and r4 draw other samples than the stored GPU runs.
source "$(dirname "$0")/../_lib.sh"
export LC_ALL=C     # checkpoint lists in plain byte order, as in the original runs (the order fixes the sampling stream)

SEEDS="0 1 2 3 4"
MODES="ws bud pen tch"            # rounds 1-2, 16 labels
MODES_K="ws bud pen tch"          # round 2, 256 labels
G3="big_ws big_tch big_bud big_pen bigNF_bud bigNF_pen bigD_bud bigD_pen"   # round 3: arm_mode
T3="2000 4000 8000 12000"; T3FINAL=12000    # round-3 checkpoint steps
KNS="20 40 80 120 200"
CAP=1.5; CAPNS="120 200"          # round 4: clamp value, sizes
if [ "$SMOKE" = 1 ]; then         # the shrink values of the rounds' own smoke runs (as in graph_small_hosts)
  SEEDS=0; MODES="ws pen"; MODES_K="pen"; G3="big_ws big_pen bigNF_pen bigD_pen"; T3="3 6"; T3FINAL=6
  KNS="20"; CAP=0.5; CAPNS="20"
fi
C1=$CKPT/round01; C2=$CKPT/round02; CL=$CKPT/round02_long; C3=$CKPT/round03
KN="$SRC/graph/kn_transfer.py"
HINT="run experiments/graph_small_hosts/run.sh first, or unpack the release checkpoints into \$CKPT"

# by_name FILE...   the files in the order of their file names, whatever their folders (round 2 kept the round-1
#                   and the 256-label checkpoints in one folder and passed them in that order)
by_name() { local f; for f in "$@"; do echo "${f##*/} $f"; done | sort | cut -d' ' -f2- | tr '\n' ' '; }
# need_small FOLDER K...   the f = k checkpoints of the small set-up with these label counts must be in FOLDER
need_small() {
  local c=$1 k m s; shift
  for k in "$@"; do for s in $SEEDS; do
    if [ "$k" = 16 ]; then for m in $MODES; do need "$HINT" "$c/g_${m}_lin_s$s.pt"; done
    else for m in $MODES_K; do need "$HINT" "$c/g_${m}_lin_K${k}_s$s.pt"; done; fi
  done; done
}
# need_large   the final-step checkpoints of the large set-up must be there (earlier steps are scored when present)
need_large() { local a s; for a in $G3; do for s in $SEEDS; do need "$HINT" "$C3/g3_${a}_s${s}_t$T3FINAL.pt"; done; done; }

# ---- round 1: small set-up, 16 labels (on the CPU, as in the round) ----
if part r1; then
  need_small "$C1" 16; O=$(rdir round01)
  c=$(ckpts "$C1/g_*_lin_s*.pt")
  for N in $KNS; do
    have "kn_transfer_N$N" $c && job "r1_kn_transfer_N$N" "$PY" "$KN" --Ns "$N" --ckpts $c --threads 1 --out "$O/kn_transfer_N$N.json"
  done
  wait
fi

# ---- round 2: the round-1 policies and the 256-label policies together (on the CPU, as in the round) ----
if part r2; then
  need_small "$C1" 16; need_small "$C2" 256; O=$(rdir round02)
  c=$(by_name $(ckpts "$C1/g_*_lin_s*.pt" "$C2/g_*_lin_K*_s*.pt"))
  for N in $KNS; do
    have "kn_transfer_N$N" $c && job "r2_kn_transfer_N$N" "$PY" "$KN" --Ns "$N" --ckpts $c --threads 1 --out "$O/kn_transfer_N$N.json"
  done
  wait
fi

# ---- round 2, long: the policies trained for 20000 steps (on the CPU, as in the round) ----
if part r2long; then
  need_small "$CL" 16 256; O=$(rdir round02_long)
  c=$(ckpts "$CL/g_*_lin_*.pt")
  for N in $KNS; do
    have "kn_transfer_N$N" $c && job "r2long_kn_transfer_N$N" "$PY" "$KN" --Ns "$N" --ckpts $c --threads 1 --out "$O/kn_transfer_N$N.json"
  done
  wait
fi

# ---- round 3: large set-up, every checkpoint step (Table 6, the six arms) ----
if part r3; then
  need_large; O=$(rdir round03)
  for N in $KNS; do for t in $T3; do
    c=$(ckpts "$C3/g3_*_t$t.pt")
    have "kn3_N${N}_t$t" $c && job "r3_kn3_N${N}_t$t" "$PY" "$KN" --Ns "$N" --ckpts $c --device DEV --threads 1 --out "$O/kn3_N${N}_t$t.json"
  done; done
  wait
fi

# ---- round 4, item 6: size input clamped at test time (Table 6, the "clamped" rows and the practical sweep) ----
if part r4; then
  need_large; O=$(rdir round04)
  for N in $CAPNS; do for t in $T3; do
    c=""; for f in $(ckpts "$C3/g3_big_*_t$t.pt" "$C3/g3_bigD_*_t$t.pt"); do case "$f" in *_ws_*) ;; *) c="$c $f" ;; esac; done
    have "kn4cap_N${N}_t$t" $c && job "r4_kn4cap_N${N}_t$t" "$PY" "$KN" --Ns "$N" --size_cap "$CAP" --ckpts $c --device DEV --threads 1 --out "$O/kn4cap_N${N}_t$t.json"
  done; done
  wait
fi

finish
