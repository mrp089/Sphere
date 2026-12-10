#!/bin/bash
# Runs of the cohort (or any runs of make_specs) on one node, as a job of the
# claude-science plugin at a Slurm site: inputs in $CS_INPUTS, outputs in the
# job's folder ($PWD at the start), scratch on node-local $TMPDIR. The staged
# copies of the inputs in the home directory are deleted once everything is
# unpacked (hpc/job_inputs.sh); raw solver output stays on node-local disk.
# Inputs other than the code may lie in folders attached read-only (INPUT_DIRS)
# instead of being bound, so they are not copied into the job at all.
#
#   code: code_c3.tar.gz (this repository), pyvendor.tar.gz (Python packages)
#   svMultiPhysics: bin_petsc_c3.tar.gz if given, else built from bundle_src.tar.gz
#     (SimVascular/svMultiPhysics main 7c8561a) with the code's hpc/svmp/0001 (upstream
#     #831) and 0002 (energy-consistent base, Robin fixes), VTK from vtk_src.tar.gz and
#     PETSc from petsc_dist.tar.gz; a build is saved as bin_petsc_c3.tar.gz
#   meshes: the hearts of the selected runs from cohort3meshes.tar.gz
#     (hpc/prepare_cohort.py: cohort3/<heart>.npz and .json), and the whole
#     four-chamber hearts from whole_meshes.tar.gz (hpc/mesh_whole.py)
#
# Environment: COHORT_TAG names the outputs; COHORT_SELECT, a Python expression
# in a spec s (make_specs as M), picks the runs, and COHORT_EXTRA adds runs by
# name; COHORT_NPAR runs at a time on COHORT_NRANK ranks each; SOLVE_TIMEOUT
# stops a run's solver after that many seconds and keeps its finished steps.
# Outputs: runs_<tag>/<run>/<run>/ (pv.csv, meta.json, run.log, solver.xml,
# surf.npz), results_<tag>.tar.gz of them and pvmeta_<tag>.tar.xz of pv and meta.
set -uo pipefail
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
OUT=$PWD
TAG=${COHORT_TAG:?}
NPAR=${COHORT_NPAR:-8}
NRANK=${COHORT_NRANK:-8}
echo "host $(hostname) cpus $NCPU; runs $TAG, $NPAR at a time on $NRANK ranks"
cd $TMPDIR
mkdir -p logs bin c pyv
fail() { echo "FAILED: $1"; grep -n -i "error" "$2" | head -30; tail -25 "$2"; mkdir -p $OUT/logs_$TAG; cp -r logs/* $OUT/logs_$TAG/ 2>/dev/null; cpu_report; exit 1; }
tar -xzf $CS_INPUTS/code_c3.tar.gz -C c || { echo "FAILED: code_c3.tar.gz"; exit 1; }
source $TMPDIR/c/hpc/job_inputs.sh    # input NAME: bound, or in INPUT_DIRS (attached read-only)
tar -xzf "$(input pyvendor.tar.gz)" -C pyv && tar -xzf "$(input petsc_dist.tar.gz)" || { echo "FAILED: pyvendor/petsc_dist"; exit 1; }
PREFIX=$(python -c "import sys; print(sys.prefix)")
export LD_LIBRARY_PATH="$PREFIX/lib:$TMPDIR/petsc/lib:${LD_LIBRARY_PATH:-}"
if [ -f "$(input bin_petsc_c3.tar.gz)" ]; then
  tar -xzf "$(input bin_petsc_c3.tar.gz)" -C bin && echo "svMultiPhysics from $(input bin_petsc_c3.tar.gz)"
else
  tar -xzf "$(input bundle_src.tar.gz)" && tar -xzf "$(input vtk_src.tar.gz)"
  (cd src/svMultiPhysics && patch -p1 --forward < $TMPDIR/c/hpc/svmp/0001-upstream-taylor-hood-831.patch \
     && patch -p1 --forward < $TMPDIR/c/hpc/svmp/0002-energy-consistent-base.patch) > logs/patch.txt 2>&1 \
    || { echo "FAILED: patch"; cat logs/patch.txt; exit 1; }
  echo "patched: $(grep -c pressure_node_weights src/svMultiPhysics/Code/Source/solver/physics/solid/src/ustruct.cpp) lines of #831 in ustruct.cpp," \
       "$(grep -c Energy_consistent_base src/svMultiPhysics/Code/Source/solver/Parameters.cpp) of the energy-consistent base in Parameters.cpp"
  export CC=$(command -v gcc) CXX=$(command -v g++)
  G=DONT_WANT
  cmake -S vtk -B build-vtk -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    -DVTK_BUILD_TESTING=OFF -DVTK_BUILD_EXAMPLES=OFF -DVTK_BUILD_DOCUMENTATION=OFF -DVTK_ENABLE_WRAPPING=OFF \
    -DVTK_WRAP_PYTHON=OFF -DVTK_USE_MPI=OFF -DVTK_SMP_IMPLEMENTATION_TYPE=Sequential -DVTK_ENABLE_REMOTE_MODULES=OFF \
    -DVTK_GROUP_ENABLE_Imaging=$G -DVTK_GROUP_ENABLE_MPI=$G -DVTK_GROUP_ENABLE_Qt=$G -DVTK_GROUP_ENABLE_Rendering=$G \
    -DVTK_GROUP_ENABLE_StandAlone=$G -DVTK_GROUP_ENABLE_Views=$G -DVTK_GROUP_ENABLE_Web=$G \
    -DVTK_MODULE_ENABLE_VTK_CommonCore=YES -DVTK_MODULE_ENABLE_VTK_CommonDataModel=YES -DVTK_MODULE_ENABLE_VTK_CommonMisc=YES \
    -DVTK_MODULE_ENABLE_VTK_FiltersGeometry=YES -DVTK_MODULE_ENABLE_VTK_IOXML=YES \
    -DCMAKE_INSTALL_PREFIX="$TMPDIR/vtk-install" -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" \
    > logs/vtk_config.log 2>&1 || fail "VTK configure" logs/vtk_config.log
  cmake --build build-vtk -j "$NCPU" > logs/vtk_build.log 2>&1 || fail "VTK build" logs/vtk_build.log
  cmake --install build-vtk > logs/vtk_install.log 2>&1 || fail "VTK install" logs/vtk_install.log
  VTKCFG=$(dirname "$(find "$TMPDIR/vtk-install" -name vtk-config.cmake | head -1)")
  cmake -S src/svMultiPhysics -B build-svmp -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PREFIX" \
    -DSV_LOCAL_VTK_PATH="$VTKCFG" -DSV_PETSC_DIR="$TMPDIR/petsc" -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" \
    > logs/svmp_config.log 2>&1 || fail "svMP configure" logs/svmp_config.log
  cmake --build build-svmp -j "$NCPU" > logs/svmp_build.log 2>&1 || fail "svMP build" logs/svmp_build.log
  cp build-svmp/svMultiPhysics-build/bin/svmultiphysics bin/
  echo "$(date +%H:%M) svMultiPhysics built; libraries:"
  ldd bin/svmultiphysics | grep -E "not found|petsc|HYPRE|libmpi" | sed 's/(0x.*//'
  tar -czf $OUT/bin_petsc_c3.tar.gz -C bin svmultiphysics && ls -la $OUT/bin_petsc_c3.tar.gz
  rm -rf build-vtk build-svmp vtk src
fi
python_paths $TMPDIR/pyv/vendor
export PATIENT_DATA=$TMPDIR/cohort3 OMP_NUM_THREADS=1 \
  OMPI_MCA_hwloc_base_binding_policy=none UCX_LOG_LEVEL=fatal PYTHONUNBUFFERED=1
read -r CASES < <(cd c && python - "$COHORT_SELECT" "${COHORT_EXTRA:-}" <<'EOF'
import sys
sys.path.insert(0, "hpc")
import make_specs as M
pick = eval("lambda s: " + sys.argv[1])
print(" ".join([s["name"] for s in M.specs() if pick(s)] + sys.argv[2].split()))
EOF
)
HEARTS=$(cd c && python - $CASES <<'EOF'
import sys
sys.path.insert(0, "hpc")
import make_specs as M
want = set(sys.argv[1:])
print(" ".join(sorted({s["heart"] for s in M.specs() if s["name"] in want and s.get("tier") == "c3"})))
EOF
)
if [ -n "$HEARTS" ]; then
  tar -xzf "$(input cohort3meshes.tar.gz)" $(for h in $HEARTS; do echo cohort3/$h.npz cohort3/$h.json; done) \
    || { echo "FAILED: meshes of $HEARTS"; exit 1; }
fi
# whole four-chamber hearts (kind whole_heart): their remeshed meshes from
# whole_meshes.tar.gz (hpc/mesh_whole.py's mesh_whole.tar.gz: mesh_whole/<heart>_whole_<h>mm.npz)
WHOLE=$(cd c && python - $CASES <<'EOF'
import sys
sys.path.insert(0, "hpc")
import make_specs as M
want = set(sys.argv[1:])
print(" ".join(sorted({s["mesh"] for s in M.specs() if s["name"] in want and s.get("kind") == "whole_heart"})))
EOF
)
if [ -n "$WHOLE" ]; then
  mkdir -p cohort3 && tar -xzf "$(input whole_meshes.tar.gz)" -C cohort3 --strip-components=1 \
    $(for m in $WHOLE; do echo mesh_whole/$m; done) || { echo "FAILED: whole meshes $WHOLE"; exit 1; }
fi
echo "$(echo $CASES | wc -w) runs; hearts: ${HEARTS:-none}; whole meshes: ${WHOLE:-none}"
# everything the runs read is on node-local disk now (the phantoms' archive too):
# delete the staged copies of the inputs in the home directory
if [ -n "${PHANTOM_DATA:-}" ] && [ -f "$PHANTOM_DATA" ]; then
  cp "$PHANTOM_DATA" $TMPDIR/ && export PHANTOM_DATA=$TMPDIR/$(basename "$PHANTOM_DATA")
fi
free_inputs
RUNS=$TMPDIR/runs_$TAG
export OUT TMPDIR TAG RUNS NRANK
mkdir -p $OUT/runs_$TAG $RUNS
save_small() {
  for m in $RUNS/*/*/meta.json; do
    [ -f "$m" ] || continue
    d=$(dirname $m); c=$(basename $d); dst=$OUT/runs_$TAG/$c/$c
    [ -f "$dst/meta.json" ] && continue
    mkdir -p $dst && cp $d/pv.csv $d/run.log $d/solver.xml $d/.petscrc $d/surf.npz $dst/ 2>/dev/null; cp $m $dst/
    cp $RUNS/$c.log $OUT/runs_$TAG/ 2>/dev/null
  done
}
run_one() {
  SOLVE_TIMEOUT=${SOLVE_TIMEOUT:-14400} bash $TMPDIR/c/hpc/run_batch.sh "^$1\$" $NRANK $TMPDIR/bin/svmultiphysics $RUNS/$1 > $RUNS/$1.log 2>&1
  python -c "
import json, sys
m = json.load(open(sys.argv[1])); n = m.get('newton', {}); b = m.get('base_motion', {})
print(sys.argv[2], sys.argv[3], 'converged', m.get('converged'), 'steps', n.get('steps'), 'last_good', n.get('last_good'),
      'newton_max', n.get('max_iterations'), 'ls_mean', n.get('linear_its_mean'), 'L_ratio', b.get('L_ratio'),
      'axis_tilt', b.get('axis_tilt_deg'), 't_solve %.0f' % m['t_solve'], flush=True)" \
    $RUNS/$1/$1/meta.json "$(date +%H:%M)" "$1" 2>/dev/null || echo "$(date +%H:%M) $1 no meta.json"
}
export -f run_one save_small
monitor() { while sleep 600; do save_small; done; }
monitor &
MON=$!
echo $CASES | tr ' ' '\n' | xargs -P $NPAR -I{} bash -c 'run_one {}'
kill $MON 2>/dev/null
save_small
for f in $RUNS/*.log; do cp $f $OUT/runs_$TAG/ 2>/dev/null; done
cd $OUT
tar czf results_$TAG.tar.gz $(ls -d runs_$TAG/*/*/pv.csv runs_$TAG/*/*/meta.json runs_$TAG/*/*/run.log \
  runs_$TAG/*/*/solver.xml runs_$TAG/*/*/surf.npz runs_$TAG/*.log 2>/dev/null)
tar cJf pvmeta_$TAG.tar.xz $(ls -d runs_$TAG/*/*/pv.csv runs_$TAG/*/*/meta.json 2>/dev/null)
ls -la results_$TAG.tar.gz pvmeta_$TAG.tar.xz
echo "converged: $(grep -l '"converged": true' runs_$TAG/*/*/meta.json | wc -l) of $(echo $CASES | wc -w)"
echo "node disk at the end: $(du -sh $RUNS | cut -f1)"
rm -rf runs_$TAG
cpu_report
