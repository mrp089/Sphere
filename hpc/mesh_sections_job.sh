#!/bin/bash
# Sections of the meshing report's example hearts (hpc/mesh_sections.py) as a
# job of the claude-science plugin at a Slurm site: code_ms.tar.gz (this
# repository, bound), eva.vtu (bound or in INPUT_DIRS), the cohort's raw
# archives read where they lie (COHORT_RAW), the remeshed example meshes in
# MS_WHOLE if set. Output in the job's folder: mesh_sections/<name>_sections.npz.
set -uo pipefail
OUT=$PWD/mesh_sections
RAW=${COHORT_RAW:?}
cd $TMPDIR
mkdir -p c
tar -xzf $CS_INPUTS/code_ms.tar.gz -C c || { echo "FAILED: code_ms.tar.gz"; exit 1; }
source c/hpc/job_inputs.sh
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
python -c "import vtkmodules, numpy; print('vtk and numpy import')" || { echo "FAILED: imports"; exit 1; }
WHOLE=
if [ -n "${MS_WHOLE:-}" ] && ls "$MS_WHOLE"/*_whole_*mm.npz >/dev/null 2>&1; then WHOLE="--whole $MS_WHOLE"; else echo "no remeshed meshes seen in '${MS_WHOLE:-}'"; fi
echo "host $(hostname), raw $RAW, eva $(input eva.vtu)"
python c/hpc/mesh_sections.py "$RAW" $OUT --eva "$(input eva.vtu)" $WHOLE --tmp $TMPDIR \
  --names ${MS_NAMES:-strocchi_10 rodero_12 rodero_ssm_average ukb_male_age_60_bmi_26 eva}
ls -la $OUT
