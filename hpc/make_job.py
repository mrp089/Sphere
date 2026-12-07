"""Write the bash script of one 3D campaign job on the cluster: the runs listed
under TAG in hpc/campaign.json, P at a time on NP ranks each, with the PETSc
build of svMultiPhysics and a report of the CPU time used.

    python hpc/make_job.py TAG - NP P [overlay.b64] [timeout_s]

The job reads the code (code.tar.gz, this repository), the vendored Python
packages, the svMultiPhysics binary and PETSc libraries, and the meshes of the
imaged hearts and the phantom archive where its runs need them, from its
inputs; it writes results_TAG.tar.gz (curves, reports and logs) and
pvmeta_TAG.tar.xz (curves and reports only).

An overlay (base64 of an xz tar of repository files) is unpacked over the code
archive, so that a fix need not wait for a new archive. Every 10 minutes the
job prints the last Newton line of each running case and its count of PETSc
solves that did not converge."""
import json
import sys

TEMPLATE = r'''set -uo pipefail
NCPU=${SLURM_CPUS_PER_TASK:-1}
T0=$(date +%s)
cpu_report() {
  local tck st cpu wall
  tck=$(getconf CLK_TCK)
  read -r -a st < /proc/$$/stat
  cpu=$(( (st[13] + st[14] + st[15] + st[16]) / tck ))
  wall=$(( $(date +%s) - T0 ))
  echo "CPU efficiency: ${cpu} s of CPU in ${wall} s on ${NCPU} cores = $(( 100 * cpu / (wall * NCPU + 1) ))%"
}
TAG=__TAG__
OUT=$PWD
cd $TMPDIR
mkdir -p c pyv bin && tar xzf $CS_INPUTS/code.tar.gz -C c && tar xzf $CS_INPUTS/pyvendor.tar.gz -C pyv
CASES=$(python -c "import json, sys; print(' '.join(json.load(open(sys.argv[1]))[sys.argv[2]]))" $TMPDIR/c/hpc/campaign.json $TAG)
echo "host $(hostname) cpus $NCPU; $TAG: $(echo $CASES | wc -w) runs, __P__ at a time on __NP__ ranks"
__OVERLAY__
tar xzf $CS_INPUTS/bin_petsc.tar.gz -C bin && tar xzf $CS_INPUTS/petsc_dist.tar.gz -C $TMPDIR
[ -f $CS_INPUTS/t3meshes.tar.gz ] && tar xzf $CS_INPUTS/t3meshes.tar.gz -C $TMPDIR
PREFIX=$(python -c "import sys; print(sys.prefix)")
export LD_LIBRARY_PATH="$PREFIX/lib:$TMPDIR/petsc/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH=$TMPDIR/pyv/vendor PATIENT_DATA=$TMPDIR/t3meshes PHANTOM_DATA=${CS_INPUTS}/kolawole23.zip
export OMP_NUM_THREADS=1 OMPI_MCA_hwloc_base_binding_policy=none UCX_LOG_LEVEL=fatal
export OUT TMPDIR TAG
mkdir -p $OUT/runs_$TAG
grep -h -- "-ksp_rtol" $TMPDIR/c/hpc/make_specs.py | head -1 || echo "WARNING: no -ksp_rtol in make_specs.py"
run_one() {
  SOLVE_TIMEOUT=__TIMEOUT__ bash $TMPDIR/c/hpc/run_batch.sh "^$1\$" __NP__ $TMPDIR/bin/svmultiphysics $OUT/runs_$TAG/$1 > $OUT/runs_$TAG/$1.log 2>&1
  python -c "
import json, sys
m = json.load(open(sys.argv[1])); n = m.get('newton', {})
print(sys.argv[2], sys.argv[3], 'converged', m.get('converged'), 'steps', n.get('steps'), 'unconv', n.get('unconverged'),
      'newton_max', n.get('max_iterations'), 'newton_sum', n.get('newton_iterations'), 'ls_mean', n.get('linear_its_mean'),
      'ls_max', n.get('linear_its_max'), 'ksp', n.get('ksp_reasons'), 'growth', n.get('residual_growth'),
      'pv_finite', m.get('pv_finite'), 't_solve %.0f' % m['t_solve'], flush=True)" \
    $OUT/runs_$TAG/$1/$1/meta.json "$(date +%H:%M)" "$1" 2>/dev/null || echo "$(date +%H:%M) $1 no meta.json"
}
export -f run_one
monitor() {
  while sleep 600; do
    for f in $OUT/runs_$TAG/*/*/run.log; do
      [ -f "$f" ] || continue
      [ -f "$(dirname $f)/meta.json" ] && continue
      echo "$(date +%H:%M) $(basename $(dirname $f)): $(grep -E '^ *ST ' $f | tail -1 | cut -c1-110) | not converged $(grep -c 'did not converge' $f)"
    done
  done
}
monitor &
MON=$!
echo $CASES | tr ' ' '\n' | xargs -P __P__ -I{} bash -c 'run_one {}'
kill $MON 2>/dev/null
cd $OUT
tar czf results_$TAG.tar.gz $(ls -d runs_$TAG/*/*/pv.csv runs_$TAG/*/*/meta.json runs_$TAG/*/*/run.log runs_$TAG/*/*/.petscrc runs_$TAG/*.log 2>/dev/null)
tar cJf pvmeta_$TAG.tar.xz $(ls -d runs_$TAG/*/*/pv.csv runs_$TAG/*/*/meta.json 2>/dev/null)
ls -la results_$TAG.tar.gz pvmeta_$TAG.tar.xz
echo "converged: $(grep -l '"converged": true' runs_$TAG/*/*/meta.json | wc -l) of $(echo $CASES | wc -w)"
rm -rf runs_$TAG/*/*/results runs_$TAG/*/*/mesh runs_$TAG/*/specs
cpu_report
'''

OVERLAY = r'''base64 -d > $TMPDIR/overlay.tar.xz <<'B64'
__B64__
B64
echo "overlay sha256 $(sha256sum $TMPDIR/overlay.tar.xz | cut -c1-16)" && tar xJf $TMPDIR/overlay.tar.xz -C c'''


def script(tag, cases, np_, p, overlay=None, timeout=20000):
    ov = OVERLAY.replace("__B64__", open(overlay).read().strip()) if overlay else ""
    return (TEMPLATE.replace("__TAG__", tag).replace("__NP__", str(np_))
            .replace("__P__", str(p)).replace("__TIMEOUT__", str(timeout)).replace("__OVERLAY__", ov))


if __name__ == "__main__":
    tag, cases_json, np_, p = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    overlay = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] != "-" else None
    timeout = int(sys.argv[6]) if len(sys.argv) > 6 else 20000
    print(script(tag, json.loads(cases_json), np_, p, overlay, timeout))
