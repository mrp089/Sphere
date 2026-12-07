# Raw simulation data

One folder per tier (`tier1/` ... `tier4/`). Each holds the compact raw data
every figure is made from (pressure-volume curves, strains, posterior samples,
as CSV/NPZ/JSON with a README of the columns). The full 3D result fields (VTU)
stay on Bouchet and go to Zenodo with the paper.

`tier3/meshes.csv`: preparation of the patient meshes (hpc/prepare_patient.py,
final run that packed the meshes for the 3D runs): tetrahedra read
(`n_tets_in`), elements dropped at non-manifold edges and nodes of the
cut-out boundary (`n_dropped`), boundary triangles of voids inside the wall
that the remeshing fills (`n_void`), and tetrahedra of the remeshed
ventricles (`n_cells`), read from the per-heart logs and JSON files of that
run.

`cost/rom_9655.csv`, `cost/rom_9575f.csv`: single-core timings of the
reduced models (analysis/cost_rom.py) on AMD EPYC 9655 and 9575F nodes.
