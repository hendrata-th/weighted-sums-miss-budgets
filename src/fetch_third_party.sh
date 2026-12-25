#!/usr/bin/env bash
# Fetch the third-party code this repository uses, at fixed commits, into ext/ (not redistributed here).
#   src/fetch_third_party.sh                 # everything
#   src/fetch_third_party.sh stealthsolve    # only the named ones: stealthsolve PMOCO EMNH NHDE
# stealthsolve  the framework's solver (reference fronts on large hosts and real networks)   MIT
# PMOCO         Lin et al. (2022): its code and published checkpoints (KP50/100/200, TSP20)  MIT (src/pmoco/PMOCO_LICENSE)
# EMNH          Chen et al. (2023a): evaluated through src/baselines/pub_eval.py             no licence file upstream
# NHDE          Chen et al. (2023b): NHDE-P, same wrapper; its KP100/KP200 test instances    MIT (data/kp/NHDE_LICENSE)
# Set PAPER_EXT=/some/folder to keep the clones elsewhere (src/repo_paths.py reads the same variable).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); EXT=${PAPER_EXT:-$ROOT/ext}; mkdir -p "$EXT"
fetch() {   # fetch NAME URL COMMIT
  local d=$EXT/$1
  if [ ! -d "$d/.git" ]; then git clone -q "$2" "$d"; fi
  git -C "$d" checkout -q "$3"
  [ "$(git -C "$d" rev-parse HEAD)" = "$3" ] || { echo "ERROR: $1 is not at $3"; exit 1; }
  echo "$1 at $3 in $d"
}
WANT=${*:-"stealthsolve PMOCO EMNH NHDE"}
for w in $WANT; do case $w in
  stealthsolve) fetch stealthsolve https://github.com/hendrata-th/stealthsolve 25eb73e7a7918c1f57f8d3c4bc5fa7f494fc2ce5 ;;
  PMOCO)        fetch PMOCO        https://github.com/Xi-L/PMOCO               8e734c819b0adaa2851c51ac800df5c5c7d5bbb6 ;;
  EMNH)         fetch EMNH         https://github.com/bill-cjb/EMNH            f5740a86a1747706efd9a85ac879e6481c30cc8b ;;
  NHDE)         fetch NHDE         https://github.com/bill-cjb/NHDE            f9bca1b7a2879d441c612e38355a38597171ee0c ;;
  *) echo "unknown: $w (stealthsolve PMOCO EMNH NHDE)"; exit 2 ;;
esac; done
