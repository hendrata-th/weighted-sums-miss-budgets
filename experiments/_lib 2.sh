# Shared by experiments/<name>/run.sh (sourced, not run). It sets:
#   ROOT   the repository            EXP    the experiment's name (its folder)
#   PY     python with torch (PY=/path/to/venv/bin/python; default python3)
#   OUT    where a run writes (default runs/; with SMOKE=1, runs_smoke/). Same layout as results/, so that
#          tables/check_all.py --results runs  scores a rerun:
#            $OUT/<experiment>/roundNN/<file>   result files, named as in results/<experiment>/roundNN/
#            $OUT/<experiment>/logs/            one log per job
#            $OUT/ckpt/roundNN/<name>.pt        checkpoints, named as in the release archives (README, "Checkpoints")
#   CKPT   the checkpoint folder (default $OUT/ckpt). A checkpoint that is already there is not trained again, so
#          unpacking the release archives into it turns every run.sh into evaluation only.
#   DEVICES="cuda:0 cuda:1" (jobs go round-robin), DEVICE=cuda, or DEVICES=auto (every visible GPU); default cpu
#   P      jobs run at once (default 4)       PCPU   CPU-only solver jobs at once (default 4)
#   SMOKE=1  tiny sizes, CPU, a few minutes; the numbers mean nothing
# A run.sh must not assign the names this file uses for itself: DEVS, ND, FAILED, RES, LOGS and anything starting with _.
set -euo pipefail
EXP_DIR=$(cd "$(dirname "${BASH_SOURCE[1]}")" && pwd); EXP=$(basename "$EXP_DIR"); ROOT=$(cd "$EXP_DIR/../.." && pwd)
SRC=$ROOT/src; EXACT=$ROOT/exact; DATA=$ROOT/data
PY=${PY:-python3}; SMOKE=${SMOKE:-0}; P=${P:-4}; PCPU=${PCPU:-4}
if [ "$SMOKE" = 1 ]; then OUT=${OUT:-$ROOT/runs_smoke}; else OUT=${OUT:-$ROOT/runs}; fi
case "$OUT" in /*) ;; *) OUT=$PWD/$OUT ;; esac
CKPT=${CKPT:-$OUT/ckpt}; case "$CKPT" in /*) ;; *) CKPT=$PWD/$CKPT ;; esac
RES=$OUT/$EXP; LOGS=$RES/logs; mkdir -p "$LOGS" "$CKPT"
export PAPER_EXT=${PAPER_EXT:-$ROOT/ext} OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
"$PY" -c "import torch, numpy" 2> /dev/null || { echo "ERROR: $PY cannot import torch and numpy; set PY=/path/to/venv/bin/python"; exit 1; }
DEVICES=${DEVICES:-${DEVICE:-cpu}}
if [ "$DEVICES" = auto ]; then DEVICES=$("$PY" -c "import torch; print(' '.join(f'cuda:{i}' for i in range(torch.cuda.device_count())) or 'cpu')"); fi
"$PY" -c "import sys, torch; [torch.zeros(1, device=d) for d in sys.argv[1:]]" $DEVICES 2> /dev/null || { echo "ERROR: cannot use DEVICES=\"$DEVICES\""; exit 1; }
read -r -a DEVS <<< "$DEVICES"; ND=${#DEVS[@]}; _job=0; FAILED=$LOGS/FAILED; rm -f "$FAILED"

rdir() { mkdir -p "$RES/$1"; echo "$RES/$1"; }                 # rdir round03   -> results folder of that round
cdir() { mkdir -p "$CKPT/$1"; echo "$CKPT/$1"; }               # cdir round03   -> checkpoint folder of that round
# job LOG CMD...      run CMD in the background, at most P at once, on the next device: a literal DEV in CMD is replaced by
#                     the device. Output goes to logs/LOG.log; a failure is recorded and reported by finish.
job() {
  local log=$1 dev=${DEVS[$(( _job % ND ))]}; shift; _job=$((_job + 1))
  while [ "$(jobs -rp | wc -l)" -ge "$P" ]; do sleep 1; done
  local cmd=(); for x in "$@"; do if [ "$x" = DEV ]; then cmd+=("$dev"); else cmd+=("$x"); fi; done
  ( "${cmd[@]}" > "$LOGS/$log.log" 2>&1 || echo "$log" >> "$FAILED" ) &
}
# train FINAL LOG CMD...   as job, skipped when the checkpoint FINAL exists (finished runs are never trained again)
train() { local fin=$1; shift; if [ -f "$fin" ]; then return 0; fi; job "$@"; }
# need HINT FILE...   stop unless every FILE (checkpoints of another experiment, fetched code) exists
need() { local hint=$1 f; shift; for f in "$@"; do [ -e "$f" ] || { echo "ERROR: missing $f"; echo "       $hint"; exit 1; }; done; }
# ckpts PATTERN...    the existing files matching the patterns, on one line (nothing if none)
ckpts() { local p f; for p in "$@"; do for f in $p; do if [ -e "$f" ]; then printf '%s ' "$f"; fi; done; done; }
# have WHAT FILE...   false, with a one-line notice, when no FILE is given: `c=$(ckpts ...); have ev_x $c && job ...`
#                     skips an evaluation whose checkpoints are absent (the release archives ckpt_roundNN.tar hold only
#                     the final step of every run; evaluations of earlier steps need ckpt_roundNN_steps.tar as well,
#                     or the training to be run here)
have() { local what=$1; shift; if [ $# -eq 0 ]; then echo "skipped $what: no checkpoint for it in $CKPT"; return 1; fi; }
part() { case " ${PARTS:-all} " in *" all "*|*" $1 "*) return 0 ;; esac; return 1; }   # PARTS="r3 r4" restricts a script to parts
finish() {
  wait
  if [ -s "$FAILED" ]; then echo "FAILED jobs (logs in $LOGS): $(tr '\n' ' ' < "$FAILED")"; exit 1; fi
  echo "done $(date '+%F %T'): $RES"
}
