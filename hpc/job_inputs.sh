# Sourced by the job scripts.
#
# input NAME: the path of an input file, bound to the job ($CS_INPUTS) or else in
# one of the folders of INPUT_DIRS (colon-separated; folders attached read-only,
# which a job reads where they lie, so they are not copied into the job).
#
# free_inputs: the claude-science plugin stages a copy of every input a job binds
# in the job's own folder in the home directory (~/claude-science-jobs/<run>/inputs),
# which fills the home quota over many jobs; free_inputs deletes those copies once
# the job has unpacked what it needs onto node-local disk. It deletes only inside a
# folder named .../claude-science-jobs/<run>/inputs and does nothing with KEEP_INPUTS=1.
input() {
  local d IFS=:
  for d in ${CS_INPUTS:-} ${INPUT_DIRS:-}; do
    [ -n "$d" ] && [ -e "$d/$1" ] && { echo "$d/$1"; return 0; }
  done
  echo "${CS_INPUTS:-.}/$1"
}
free_inputs() {
  if [ "${KEEP_INPUTS:-0}" = 1 ]; then echo "staged inputs kept (KEEP_INPUTS=1)"; return 0; fi
  local d before
  d=$(readlink -f "${CS_INPUTS:-/nonexistent}" 2>/dev/null) || { echo "staged inputs: no CS_INPUTS"; return 0; }
  case "$d" in
    */claude-science-jobs/*/inputs)
      before=$(du -sm "$d" 2>/dev/null | cut -f1)
      find "$d" -mindepth 1 -maxdepth 1 -exec rm -rf {} + 2>/dev/null
      echo "staged inputs: ${before} MB before, $(du -sm "$d" 2>/dev/null | cut -f1) MB after deleting the copies" ;;
    *) echo "staged inputs kept: $d is not a job's own inputs folder" ;;
  esac
}
