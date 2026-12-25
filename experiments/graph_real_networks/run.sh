#!/usr/bin/env bash
# graph_real_networks: the weighted-sum gap and the learned attackers on real networks.
#
# Hosts (edge lists in data/graph/hosts7.json): five power grids (MATPOWER cases 30, 39, 57, 118, 300), Zachary's
# karate club, the Les Miserables co-appearance graph, and ten sparse random hosts G(N, M), two per grid with the
# grid's numbers of vertices and edges (the diagnostic "look-alikes" er_<grid>_<r>).
# Reference fronts:
#   - exact, by mixed-integer programming (exact/grid_exact.py, every solve proved optimal): case30, case39,
#     case57, and the look-alikes with N = 30 and 39;
#   - best known (the Pareto envelope of everything found) on all other hosts: stealthsolve (ext/stealthsolve,
#     fetched by src/fetch_third_party.sh; a penalised sweep over 20 prices and up to 101 budget-constrained
#     solves), every sample of every learned policy, and the points of a mixed-integer walk that hit its time
#     limit (karate, the look-alikes with N = 57). On the karate club the proved Pareto values with Susp <= 11
#     are added (exact/karate/karate_low.json).
# Paper: Table 12 and Section 7.6; Appendix G.2 (the paragraphs on real networks).
#
# This script trains the sparse-host policies g6_* and the per-host policies h7_*. It also samples the round-3
# policies g3_*_t12000.pt of experiments/graph_small_hosts: run that first into the same OUT, or unpack the
# release checkpoints into $CKPT.
#
# Parts, in round order (PARTS="r6" runs only that one):
#   r6     round 6, item 3. Trains the sparse arm: hosts G(N, d/(N-1)), d ~ U[2, 5], N = 8..48, 12000 steps,
#          checkpoints at 4000 and 8000; modes ws tch bud pen x seeds 0-4 = 20 runs. Per real host: stealthsolve
#          front; exact front of case57 and karate (case30 and case39 were handed to the round, see "exact"); the
#          40 round-3 policies and the 20 sparse ones at 12000 steps, 41 budgets on [0, 1] x 64 samples (32 for
#          N > 100); scores.
#            -> round06/grid_ref_<host>.json, grid_exact_<host>.json, grid_pol_r6_<host>.json, grid_scores.json
#   r7     round 7, item 2. Starts from the r6 files of the real hosts, copied into round07/. Per look-alike:
#          stealthsolve front, exact front for N <= 57. Per-host training, 3000 steps of mode bud on one host,
#          checkpoints at 500, 1000, 2000: from scratch (scr), from the round-3 policy without size input
#          (ftR3; ftR3nm = the same with budgets on [0, 1], grids only), from the sparse policy (ftR6); x 7 real
#          hosts x seeds 0-4 = 130 runs. Budgets on the front's range [0, chi(host)] except in ftR3nm.
#          Sampling: the 60 older policies on all 17 hosts with budgets on [0, chi] (tag r7m) and on the
#          look-alikes on [0, 1] (tag r6); every per-host checkpoint on its host on [0, chi] (ft) and [0, 1] (ftu).
#            -> round07/grid_ref_er_*.json, grid_exact_er_*.json, grid_pol_<tag>_<host>.json, grid_scores.json
#   exact  only when PARTS names it: what the rounds were handed ready-made, computed again and compared: the
#          exact fronts of case30 and case39 (13 and 7 minutes), the karate values with Susp <= 11 (26 minutes),
#          hosts7.json, and the budget-range anchors of all 17 hosts (data/graph/anchors7.json).
#            -> exact/grid_exact_case30.json, grid_exact_case39.json, karate_low.json, hosts7.json,
#               grid_anchor_<host>.json, check.txt
# stealthsolve and the mixed-integer program are deterministic: a rerun reproduces grid_ref_* exactly, and
# grid_exact_* exactly where the walk finishes (a walk stopped by its time limit ends where the machine got to).
# Policy samples depend on the device and on the order of the checkpoints. Solver outputs that already exist
# are kept, as in the original scripts.
#
# Usage (first: src/fetch_third_party.sh stealthsolve; the python needs numba and scipy 1.9 or later):
#   DEVICES="cuda:0 cuda:1" P=8 PCPU=8 experiments/graph_real_networks/run.sh
#   SMOKE=1 experiments/graph_real_networks/run.sh                   # CPU, about 4 minutes; the numbers mean nothing
#   PARTS="exact" PCPU=8 experiments/graph_real_networks/run.sh
#   CKPT=/path/to/checkpoints DEVICES=cuda:0 experiments/graph_real_networks/run.sh   # from the release checkpoints
#
# Seeds: training seeds 0-4; look-alike hosts 7000 + 10 x (grid index) + r; stealthsolve 1000 + the host's index.
# Original runs (3 GPUs; 8 CPU jobs at a time in round 6, 16 in round 7):
#   round 6  sparse arm: ws, tch, bud 3.2-4.9 minutes a run, pen 22-26 minutes (3 GPU-hours in all);
#            stealthsolve 1.1-8.1 minutes a host, case300 64 minutes; exact front of case57 115 minutes; the
#            karate walk stopped at its 6-hour limit, which set the round's wall-clock (6.1 hours); sampling 7
#            jobs of 0.5-0.8 minute
#   round 7  per-host training 1.4-4.2 minutes a run (5.7 GPU-hours in all); stealthsolve on the look-alikes 1.6-3.2
#            minutes (N <= 57), 18-19 (N = 118), 70-71 (N = 300); exact fronts 26-44 minutes (N = 30, 39), the
#            two walks at N = 57 stopped at their 4-hour limit, which set the wall-clock (4.3 hours); sampling 41
#            jobs of 0.2-0.7 minute
source "$(dirname "$0")/../_lib.sh"
export LC_ALL=C     # checkpoint lists in plain byte order, as in the original runs (the order fixes the sampling stream)

SEEDS="0 1 2 3 4"
G3="big_ws big_tch big_bud big_pen bigNF_bud bigNF_pen bigD_bud bigD_pen"   # round 3: arm_mode
T3=12000; INIT3=bigNF_bud                 # round 3: final step; the policy that ftR3 and ftR3nm start from
GMODES="ws tch bud pen"; STEPS6=12000; CK6="4000,8000"; DEG="2,5"; NMAX=48; VALS="48,96"; VALP=8   # round 6: sparse arm
REAL="case30 case39 case57 case118 case300 karate lesmis"
BY_SIZE="case300 case118 lesmis case57 case39 karate case30"                # the same, largest first (solver order)
LOOK="er_case30_0 er_case30_1 er_case39_0 er_case39_1 er_case57_0 er_case57_1 er_case118_0 er_case118_1 er_case300_0 er_case300_1"
HANDED="case30 case39"                    # exact fronts handed to round 6 (kept in results/, recomputed by "exact")
MIP6="case57 karate"                      # exact fronts computed in round 6
MIP7="er_case30_0 er_case30_1 er_case39_0 er_case39_1 er_case57_0 er_case57_1"   # ... in round 7
MIPT=1800; MIPH6=6; MIPH7=4               # mixed-integer program: seconds per solve; hours per host, rounds 6 and 7
SVG=101; SVL=20; SVI=4                    # stealthsolve: PC budgets, prices, ILS rounds
BG=41; BS=64                              # policy sampling: budgets x samples
STEPS7=3000; CK7="500,1000,2000"; HH=32; HS=32; HBIG=4   # round 7: per-host training; HBIG conditions a step for N > 100
LOWFLAG="--full"                          # exact: the whole karate walk from Susp <= 11
if [ "$SMOKE" = 1 ]; then         # the shrink values of the rounds' own smoke runs (round-3 policies as in graph_small_hosts)
  SEEDS=0; G3="big_ws big_pen bigNF_pen bigD_pen"; T3=6; INIT3=bigNF_pen
  GMODES="bud"; STEPS6=4; CK6="2"; NMAX=20; VALS="20"; VALP=2
  REAL="case30 karate"; BY_SIZE="karate case30"; LOOK="er_case30_0"; HANDED="case30"; MIP6="karate"; MIP7="er_case30_0"
  MIPT=60; MIPH6=0.02; MIPH7=0.02; SVG=5; SVL=3; SVI=1; BG=3; BS=8; STEPS7=4; CK7="2"; HH=4; HS=8; HBIG=2; LOWFLAG=""
fi
C3=$CKPT/round03; C6=$CKPT/round06
STORED=$ROOT/results/graph_real_networks/round06       # where the handed fronts are kept
need "run src/fetch_third_party.sh stealthsolve" "$PAPER_EXT/stealthsolve/stealthsolve.py"

# solver OUTPUT LOG CMD...   a CPU-only solver job (stealthsolve, mixed-integer program), skipped when OUTPUT exists
solver() { train "$@"; }
# The solver jobs run in their own queue of PCPU jobs beside the GPU jobs: a block "( P=$PCPU; ...; wait ) &".
need_round3() {
  local a s; for a in $G3; do for s in $SEEDS; do
    need "run experiments/graph_small_hosts/run.sh first, or unpack the release checkpoints into \$CKPT" "$C3/g3_${a}_s${s}_t$T3.pt"
  done; done
}
# sample PART TAG CHI HOST CKPT...   every checkpoint sampled on one host -> grid_pol_<tag>_<host>.json
sample() {
  local log=$1_grid_policy_$2_$4 tag=$2 chi=$3 nm=$4; shift 4
  have "grid_pol_${tag}_$nm" "$@" || return 0
  job "$log" "$PY" "$SRC/graph/grid_hosts.py" policy --ckpts "$@" --names "$nm" --G "$BG" --S "$BS" --device DEV \
    --tag "$tag" --chi "$chi" --res "$O"
}
# host_train ARM HOST SEED CHI [--init CKPT]   round 7: budget training on one host -> h7_<arm>_<host>_s<seed>_t<step>.pt
#                                              (ftR3nm = ftR3 without the budget range fix: CHI 1 instead of auto)
host_train() {
  local arm=$1 nm=$2 s=$3 chi=$4 h=$HH; shift 4
  case $nm in case118|case300) h=$HBIG ;; esac
  train "$C/h7_${arm}_${nm}_s${s}_t$STEPS7.pt" "r7_train_h7_${arm}_${nm}_s$s" "$PY" "$SRC/graph/train3.py" --arm "$arm" --nofeatN \
    --K 256 --mode bud --host "$nm" --chi "$chi" "$@" --seed "$s" --steps "$STEPS7" --ckpt_at "$CK7" --H "$h" --S "$HS" \
    --device DEV --threads 1 --out "$C/h7_${arm}_${nm}_s$s.pt"
}
# karate_pieces WALK LOW OUT   round 7's karate file: the round-6 walk from the high-suspicion end plus the proved
#                              Pareto values with Susp <= 11 (LOW); the round was handed this file ready-made
karate_pieces() {
  "$PY" - "$@" << 'EOF'
import json, sys
walk = json.load(open(sys.argv[1])); low = json.load(open(sys.argv[2]))
walk["front"] += [dict(pc=p["pc"], susp=p["susp"], proved=p["proved"]) for p in low]
walk["note"] = "the round-6 walk plus the proved Pareto values with Susp <= 11 (exact/karate/karate_low.json)"
walk["low_budget_proved"] = [dict(pc=p["pc"], susp=p["susp"]) for p in low]
json.dump(walk, open(sys.argv[3], "w"))
EOF
}

# ---- round 6, item 3: the sparse arm, references of the seven real hosts, policies with budgets on [0, 1] ----
if part r6; then
  need_round3; C=$(cdir round06); O=$(rdir round06)
  for nm in $HANDED; do cp "$STORED/grid_exact_$nm.json" "$O/"; done
  ( P=$PCPU
    for nm in $MIP6; do
      solver "$O/grid_exact_$nm.json" "r6_grid_exact_$nm" "$PY" "$EXACT/grid_exact.py" --hosts hosts6.json --name "$nm" \
        --time_limit "$MIPT" --max_hours "$MIPH6" --out "$O/grid_exact_$nm.json"
    done
    for nm in $BY_SIZE; do
      solver "$O/grid_ref_$nm.json" "r6_grid_solve_$nm" "$PY" "$SRC/graph/grid_hosts.py" solve --names "$nm" --G "$SVG" --L "$SVL" \
        --ils "$SVI" --res "$O"
    done; wait ) &
  for s in $SEEDS; do for m in $GMODES; do
    train "$C/g6_sparse_${m}_s${s}_t$STEPS6.pt" "r6_train_g6_sparse_${m}_s$s" "$PY" "$SRC/graph/train3.py" --arm sparse --nofeatN \
      --deg "$DEG" --mode "$m" --seed "$s" --K 256 --Nmax "$NMAX" --Ndist loguniform --steps "$STEPS6" --ckpt_at "$CK6" \
      --val_sizes "$VALS" --val_per "$VALP" --device DEV --threads 1 --out "$C/g6_sparse_${m}_s$s.pt"
  done; done
  wait
  for nm in $BY_SIZE; do sample r6 r6 1 "$nm" $(ckpts "$C3/g3_*_t$T3.pt" "$C/g6_sparse_*_t$STEPS6.pt"); done
  wait
  job r6_grid_score "$PY" "$SRC/graph/grid_hosts.py" score --res "$O"
  wait
fi

# ---- round 7, item 2: budgets on the front's range, per-host training, the sparse random look-alikes (Table 12) ----
if part r7; then
  need_round3; O6=$RES/round06; C=$(cdir round07); O=$(rdir round07)
  for s in $SEEDS; do
    need "run PARTS=r6 of this script first, or unpack the release checkpoints into \$CKPT" "$C6/g6_sparse_bud_s${s}_t$STEPS6.pt"
  done
  for nm in $REAL; do need "run PARTS=r6 of this script first" "$O6/grid_ref_$nm.json" "$O6/grid_pol_r6_$nm.json"; done
  cp "$O6"/grid_ref_*.json "$O6"/grid_exact_*.json "$O6"/grid_pol_r6_*.json "$O/"      # round 6's references and samples
  if [ -f "$O6/grid_exact_karate.json" ]; then
    karate_pieces "$O6/grid_exact_karate.json" "$EXACT/karate/karate_low.json" "$O/grid_exact_karate.json"
  fi
  ( P=$PCPU
    for nm in $MIP7; do
      solver "$O/grid_exact_$nm.json" "r7_grid_exact_$nm" "$PY" "$EXACT/grid_exact.py" --name "$nm" --time_limit "$MIPT" \
        --max_hours "$MIPH7" --out "$O/grid_exact_$nm.json"
    done
    export NUMBA_NUM_THREADS=1
    for nm in $LOOK; do
      solver "$O/grid_ref_$nm.json" "r7_grid_solve_$nm" "$PY" "$SRC/graph/grid_hosts.py" solve --names "$nm" --G "$SVG" --L "$SVL" \
        --ils "$SVI" --res "$O"
    done; wait ) &
  for s in $SEEDS; do for nm in $REAL; do
    i3=$C3/g3_${INIT3}_s${s}_t$T3.pt; i6=$C6/g6_sparse_bud_s${s}_t$STEPS6.pt
    host_train scr "$nm" "$s" auto
    host_train ftR3 "$nm" "$s" auto --init "$i3"
    case $nm in karate|lesmis) ;; *) host_train ftR3nm "$nm" "$s" 1 --init "$i3" ;; esac   # the control (karate, lesmis: chi = 1 already)
    host_train ftR6 "$nm" "$s" auto --init "$i6"
  done; done
  wait
  older=$(ckpts "$C3/g3_*_t$T3.pt" "$C6/g6_sparse_*_t$STEPS6.pt")
  for nm in $REAL $LOOK; do sample r7 r7m auto "$nm" $older; done
  for nm in $LOOK; do sample r7 r6 1 "$nm" $older; done
  for nm in $REAL; do
    own=$(ckpts "$C/h7_*_${nm}_s*_t*.pt")
    sample r7 ft auto "$nm" $own
    sample r7 ftu 1 "$nm" $own
  done
  wait
  job r7_grid_score "$PY" "$SRC/graph/grid_hosts.py" score --res "$O"
  wait
fi

# ---- exact (not part of the default run): what the rounds were handed ready-made, computed again and compared ----
case " ${PARTS:-} " in *" exact "*)
  X=$(rdir exact)
  "$PY" "$SRC/graph/make_hosts7.py" "$X/hosts7.json" > "$LOGS/exact_make_hosts7.log" 2>&1
  ( P=$PCPU
    for nm in $HANDED; do
      job "exact_grid_exact_$nm" "$PY" "$EXACT/grid_exact.py" --hosts hosts6.json --name "$nm" --time_limit "$MIPT" \
        --max_hours "$MIPH6" --out "$X/grid_exact_$nm.json"
    done
    job exact_karate_low "$PY" "$EXACT/karate/karate_low.py" $LOWFLAG --out "$X/karate_low.json"
    for nm in $REAL $LOOK; do
      job "exact_anchor_$nm" "$PY" "$SRC/graph/grid_hosts.py" anchor --names "$nm" --L "$SVL" --ils "$SVI" --res "$X"
    done; wait ) &
  wait
  "$PY" - "$X" "$DATA/graph" "$STORED" "$EXACT/karate/karate_low.json" $HANDED << 'EOF' | tee "$X/check.txt"
import json, os, sys
x, data, stored, low, handed = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
values = lambda front: [(p["pc"], p["susp"]) for p in front]
print("hosts7.json: identical to data/graph/hosts7.json:", open(f"{x}/hosts7.json").read() == open(f"{data}/hosts7.json").read())
for nm in handed:      # a walk that was cut short holds the high-suspicion end of the front
    new, old = json.load(open(f"{x}/grid_exact_{nm}.json")), json.load(open(f"{stored}/grid_exact_{nm}.json"))
    print(f"grid_exact_{nm}.json: {len(new['front'])} Pareto values, all solves proved: {new['exact']}; stored: {len(old['front'])};",
          "agrees with the stored front:", values(new["front"]) == values(old["front"])[-len(new["front"]):])
new, old = json.load(open(f"{x}/karate_low.json")), json.load(open(low))
print(f"karate_low.json: {len(new)} Pareto values; stored: {len(old)}; agrees with the stored values:", values(new) == values(old)[-len(new):])
for nm, a in json.load(open(f"{data}/anchors7.json")).items():
    if os.path.exists(f"{x}/grid_anchor_{nm}.json"):
        new = json.load(open(f"{x}/grid_anchor_{nm}.json"))
        print(f"grid_anchor_{nm}.json: pc_top {new['pc_top']} at Susp {new['susp_top']:g}; anchors7.json: {a['pc_top']} at {a['susp_top']:g};",
              "same:", (new["pc_top"], new["susp_top"]) == (a["pc_top"], a["susp_top"]))
EOF
  if [ "$SMOKE" = 1 ]; then echo "(SMOKE=1: the walks are cut short and the solver runs at a weaker setting, so the anchors need not agree)" | tee -a "$X/check.txt"; fi
  ;;
esac

finish
