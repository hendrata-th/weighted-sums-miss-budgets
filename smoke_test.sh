#!/usr/bin/env bash
# Smoke test: CPU only, a few minutes (under ten on a laptop).
#   bash smoke_test.sh                      theory checks, exact fronts, one table
#   bash smoke_test.sh --train              the same, then a tiny training-and-scoring run (needs torch and ext/stealthsolve)
#   PY=/path/to/venv/bin/python bash smoke_test.sh
# Every step prints PASS or FAIL; the script ends with exit status 0 only if all passed.
set -uo pipefail
cd "$(dirname "$0")"
PY=${PY:-python3}
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
export NUMBA_CACHE_DIR=${NUMBA_CACHE_DIR:-$TMP/numba}
export PYTHONDONTWRITEBYTECODE=1
FAILED=0
step() {   # step "title" command...   PASS if the command succeeds
  local title=$1 t0=$SECONDS; shift
  if "$@" > "$TMP/out.txt" 2> "$TMP/err.txt"; then echo "PASS  $title  ($((SECONDS - t0)) s)"
  else echo "FAIL  $title"; tail -n 5 "$TMP/out.txt" "$TMP/err.txt"; FAILED=$((FAILED + 1)); fi
}
same() {   # same EXPECTED command...   the command's output equals the stored expected output
  local expected=$1; shift
  "$@" > "$TMP/got.txt" && diff -q "$TMP/got.txt" "$expected" > /dev/null
}
says() {   # says "text" command...     the command's output contains the text
  local text=$1; shift
  "$@" > "$TMP/got.txt" && grep -qF -- "$text" "$TMP/got.txt"
}

echo "1. Theory checks"
step "Theorem 8: number of supported points on K_N, N = 5..200" \
  same theory_checks/complete_graph/expected_output/thm8_supported_count.txt "$PY" theory_checks/complete_graph/thm8_supported_count.py
step "Section 6: geometry of the Tchebycheff window on KP50 (13% of the weights, 23% and 81%)" \
  same theory_checks/coverage/expected_output/kp50_geometry.txt "$PY" theory_checks/coverage/kp50_geometry.py

echo "2. Exact fronts"
step "K_N: block-size dynamic program against partition enumeration" \
  says "fronts identical: True, supported flags identical: True" "$PY" exact/partitions/check_dp_vs_enumeration.py
step "karate club: mixed-integer walk of the Pareto values with Susp <= 2 (HiGHS, about 90 s)" \
  says "agrees with karate_low.json: True" "$PY" exact/karate/karate_low.py

echo "3. One table from results/"
step "Table 5 and Section 7.2 recomputed from results/graph_small_hosts" "$PY" tables/table05_small_hosts.py
grep -F "values," "$TMP/out.txt" || true

if [ "${1:-}" = "--train" ]; then
  echo "4. Tiny training run (the numbers mean nothing; it shows that training and scoring run end to end)"
  step "experiments/graph_small_hosts/run.sh with SMOKE=1" env SMOKE=1 PY="$PY" OUT="$TMP/runs_smoke" bash experiments/graph_small_hosts/run.sh
fi

if [ "$FAILED" -eq 0 ]; then echo "smoke test passed"; else echo "smoke test: $FAILED step(s) failed"; exit 1; fi
