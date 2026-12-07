# Runs on Bouchet

The 3D simulations and the inverse problems run on the Bouchet cluster of the
Yale Center for Research Computing, as batch jobs of the Claude Science plugin
(sandboxed, conda environment with svMultiPhysics built from source). The job
scripts and the exact software versions are recorded here as the runs are set
up.

## Using the allocated cores

- 3D runs: `bash hpc/run_batch.sh <regex> <ranks> svmultiphysics <out>` runs
  the matching cases one after another, each with `mpirun -np <ranks>`. A job
  runs several such streams at once (`xargs -P`), so that streams times ranks
  is about the number of cores. Inside the sandbox mpirun leaves the ranks
  unbound (hwloc finds no topology), which concurrent streams need.
- Independent tasks (the calibrations, `analysis/inference_tier2.py --task i`)
  are farmed out with `xargs -P $SLURM_CPUS_PER_TASK`. Never `$(nproc)`: GNU
  nproc returns `OMP_NUM_THREADS` when it is set, and the jobs set it to 1, so
  the tasks would run one at a time on a node of idle cores.
- Serial steps (mesh preparation with gmsh) ask for one core and the memory
  they need.
- Every job ends by printing its CPU efficiency, the CPU time of the shell and
  its waited-for descendants (`/proc/$$/stat`) over wall time times cores.
