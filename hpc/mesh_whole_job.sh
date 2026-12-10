#!/bin/bash
# The whole-heart meshing test (hpc/mesh_whole.py) as a job of the claude-science
# plugin at a Slurm site: inputs bound ($CS_INPUTS) or in INPUT_DIRS (attached
# read-only): code_mw.tar.gz (this repository, bound), pyvendor.tar.gz (Python
# packages; MW_VENDOR names one more such archive), eva.vtu if given; the cohort's raw archives
# read where they lie (COHORT_RAW, attached read-only), all work on node-local
# $TMPDIR. Outputs in the job's folder: mesh_whole.tar.gz (one JSON and log per
# heart, summary.json, the example hearts' meshes and sections).
#
# Environment: COHORT_RAW (required), MW_JOBS hearts at a time (default 12),
# MW_H sizes [m] (default "3e-3 2e-3"), MW_CUT_H (default 3e-3; 0: no cut-out
# comparison), MW_ONLY globs on the hearts' names, MW_EXAMPLES, MW_OPTIM (none, optim or
# nosurf, the default), MW_OLD_CLEAN=1 for the old cleaning (which can open cavities).
set -uo pipefail
OUT=$PWD
RAW=${COHORT_RAW:?}
cd $TMPDIR
mkdir -p c pyv
tar -xzf $CS_INPUTS/code_mw.tar.gz -C c || { echo "FAILED: code_mw.tar.gz"; exit 1; }
source c/hpc/job_inputs.sh    # input NAME: bound, or in INPUT_DIRS (attached read-only)
tar -xzf "$(input pyvendor.tar.gz)" -C pyv || { echo "FAILED: pyvendor.tar.gz"; exit 1; }
EVA=
if [ -f "$(input eva.vtu)" ]; then cp "$(input eva.vtu)" $TMPDIR/eva.vtu && EVA="--eva $TMPDIR/eva.vtu"; fi
[ -n "${MW_VENDOR:-}" ] && tar -xzf "$(input $MW_VENDOR)" -C pyv
free_inputs
python_paths $TMPDIR/pyv/vendor
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
python -c "import mmgpy, vtkmodules, scipy; print('mmgpy', mmgpy.__version__)" || { echo "FAILED: imports"; exit 1; }
echo "host $(hostname), $(nproc) cpus, raw $RAW"
read -ra ONLY <<< "${MW_ONLY:-*}"      # split on blanks, no glob expansion
OLD=; [ "${MW_OLD_CLEAN:-0}" = 1 ] && OLD=--old-clean
python c/hpc/mesh_whole.py "$RAW" $OUT/mesh_whole --jobs ${MW_JOBS:-12} --h ${MW_H:-3e-3 2e-3} \
  --cut-h ${MW_CUT_H:-3e-3} --only "${ONLY[@]}" $EVA --tmp $TMPDIR --optim ${MW_OPTIM:-nosurf} $OLD \
  --examples ${MW_EXAMPLES:-eva strocchi_10 strocchi_07 rodero_12 rodero_ssm_average ukb_male_age_60_bmi_26}
cd $OUT && tar czf mesh_whole.tar.gz mesh_whole && rm -rf mesh_whole && ls -la mesh_whole.tar.gz
