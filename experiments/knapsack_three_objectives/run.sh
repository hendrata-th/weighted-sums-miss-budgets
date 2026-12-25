#!/usr/bin/env bash
# Three-objective knapsack: the coverage window at three objectives (Section 7.4, Table 10; Appendix F.4).
# PMOCO's KP50 instance law with a third value column: 40 instances, 1,105 preferences (the 105 lattice weights of
# spacing 1/13, then 1,000 uniform random weights). The exact Tchebycheff answers from PMOCO's reference point (the
# origin) and from the LP-estimated ideal point are shipped in data/kp3/kp3_exact.json. This script fine-tunes PMOCO's
# published KP50 model, widened to three objectives, under three losses and stores what every checkpoint answers to the
# 1,105 preferences:
#   tch   PMOCO's loss, preferences uniform on the simplex               (Table 10, "PMOCO's loss, origin")
#   tchP  PMOCO's loss with PMOCO's own preference sampler               (Table 10, "PMOCO's loss, its sampler")
#   tchI  the ideal-point loss, preferences uniform on the simplex       (Table 10, "Our loss (tchI), LP ideal")
# The other two learned rows of Table 10 (tchU, tchS) are trained by experiments/matched_controls/run.sh.
# Merges: round 10 (part r10).
#
#   DEVICES="cuda:0 cuda:1" P=8 experiments/knapsack_three_objectives/run.sh
#   SMOKE=1 experiments/knapsack_three_objectives/run.sh        # CPU, under a minute; the numbers mean nothing
#   PARTS=exact experiments/knapsack_three_objectives/run.sh    # recompute the exact answers (CPU, about an hour on 4 cores)
#   CKPT=/path/to/checkpoints experiments/knapsack_three_objectives/run.sh    # evaluation only, from the release checkpoints
#     (ckpt_roundNN.tar holds the final step of every run; without ckpt_roundNN_steps.tar the evaluations of steps
#     10,000 and 20,000 are skipped with a notice)
# Parts: r10 (default); exact (only when PARTS names it).
# Seeds: 0 1 2 for each loss. 30,000 steps, checkpoints kept at 10,000 and 20,000 steps.
# Original run: 52 minutes on 3 GPUs with 9 jobs at once (33 to 40 minutes per fine-tune, 1 to 5 minutes per evaluated
# checkpoint, and 2.4 minutes of scoring on 8 CPU processes, which tables/ now does).
source "$(dirname "$0")/../_lib.sh"
KP50=$PAPER_EXT/PMOCO/MOKP/POMO/result/saved_kp50_model/checkpoint_mokp-200.pt    # PMOCO's published KP50 checkpoint
named() { case " ${PARTS:-} " in *" $1 "*) return 0 ;; esac; return 1; }   # a part that runs only when PARTS names it

SEEDS="0 1 2"; MODES="tch tchP tchI"
STEPS=30000; CKS="10000 20000"; B=64; PTRAIN=50      # training: steps, earlier checkpoints, instances per step, rollouts per instance
INST=40; PS=50; MAXPREF=0                            # evaluation: instances, sampled rollouts per preference, preferences (0 = all 1,105)
EXACT_SIZE="--inst 40"                               # exact part: 40 instances, lattice H = 13, 1,000 random weights
if [ "$SMOKE" = 1 ]; then                            # round 10's own smoke settings
  SEEDS="0"; STEPS=6; CKS="3"; B=2; PTRAIN=8; INST=2; PS=8; MAXPREF=155; EXACT_SIZE="--inst 2 --grid 3 --rand 10"
fi

# ---------------- exact: the exact part of round 10 (shipped as data/kp3/kp3_exact.json) ----------------
# The 40 instances (numpy seed 4310), the 1,105 preferences (random ones: seed 4311), and for every instance the LP
# bounds, the single-objective optima, the three exact pair fronts, the exact Tchebycheff answer to every preference
# from both reference points with its boundary flag, and the estimated nadir. Written to $OUT, never into data/.
if named exact; then
  job exact10 "$PY" -I "$EXACT/kp3_exact.py" $EXACT_SIZE --workers "$PCPU" --out "$(rdir exact)/kp3_exact.json"
  wait
fi

# ---------------- r10: round 10, the learned rows of Table 10 and Appendix F.4 ----------------
if part r10; then
  C=$(cdir round10); O=$(rdir round10)
  # training: the widened published KP50 model, 3 losses x 3 seeds (checkpoints p10_<loss>_s<seed>_t<step>.pt).
  # A fine-tune starts from PMOCO's published checkpoint; the evaluation below does not need it.
  for s in $SEEDS; do for m in $MODES; do
    [ -f "$C/p10_${m}_s${s}_t$STEPS.pt" ] || need "run src/fetch_third_party.sh PMOCO" "$KP50"
    train "$C/p10_${m}_s${s}_t$STEPS.pt" "train_p10_${m}_s$s" "$PY" "$SRC/pmoco/pmoco3.py" train --mode "$m" --seed "$s" \
      --steps "$STEPS" --ckpt_at "${CKS// /,}" --B "$B" --P "$PTRAIN" --lr 1e-4 --device DEV --threads 1 --out "$C/p10_${m}_s$s.pt"
  done; done
  wait
  # evaluation: every checkpoint on the 40 instances and all preferences; one file per checkpoint, holding the greedy
  # answer and the selected sample per preference and the archive per instance, as item sets. A checkpoint that is not
  # there is skipped with a notice (the release archives ckpt_roundNN.tar hold the final step only).
  for t in $CKS $STEPS; do for s in $SEEDS; do for m in $MODES; do
    c=$(ckpts "$C/p10_${m}_s${s}_t$t.pt")
    have "ev10_p10_${m}_s${s}_t$t" $c && job "ev10_p10_${m}_s${s}_t$t" "$PY" "$SRC/pmoco/pmoco3.py" eval --ckpts $c \
      --exact "$DATA/kp3/kp3_exact.json" --inst "$INST" --S "$PS" --maxpref "$MAXPREF" --device DEV --threads 2 \
      --out "$O/ev10_p10_${m}_s${s}_t$t.json"
  done; done; done
fi
finish
