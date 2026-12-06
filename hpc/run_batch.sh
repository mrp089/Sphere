#!/bin/bash
# Run the 3D cases whose names match a pattern, one after the other.
#
#   bash hpc/run_batch.sh <name regex> <ranks per case> <svmultiphysics> [out]
#
# Expects the environment of hpc/README.md (svMultiPhysics, gmsh and the
# vendored Python packages on PYTHONPATH). Writes <out>/<case>/ for every
# case and <out>/summary.txt with one line per case. SOLVE_TIMEOUT (seconds,
# optional) stops a case's solver and keeps the steps it finished;
# PATIENT_DATA is the folder of the prepared patient meshes (tier 3).
set -uo pipefail
PATTERN=$1
NP=$2
SVMP=$3
OUT=${4:-runs}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT/specs"
python "$HERE/make_specs.py" "$OUT/specs" > /dev/null
for spec in $(ls "$OUT"/specs/*.json | sort); do
  name=$(basename "$spec" .json)
  [[ $name =~ $PATTERN ]] || continue
  t0=$(date +%s)
  if python "$HERE/run_case.py" "$spec" --svmp "$SVMP" --np "$NP" --out "$OUT" \
      ${SOLVE_TIMEOUT:+--solve-timeout "$SOLVE_TIMEOUT"} ${PATIENT_DATA:+--data "$PATIENT_DATA"} \
      > "$OUT/$name.out" 2>&1; then
    status=ok
  else
    status=FAILED
  fi
  echo "$name $status $(( $(date +%s) - t0 ))s $(tail -1 "$OUT/$name.out")" | tee -a "$OUT/summary.txt"
done
