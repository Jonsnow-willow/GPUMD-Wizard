# Tungsten interstitial-cluster formation energy

`calc_int_clusters.py` inserts self-interstitials near the center of a 30 × 30 × 30 BCC tungsten supercell. It stages a GPUMD minimization with the bundled `../potentials/nep.txt`, then evaluates the final frame's energy relative to a per-atom reference.

Use these commands from the `Molecular_Dynamics` scratch copy with a compatible GPUMD executable on `PATH`.

```sh
cd calc_formation_e_int_clusters
python calc_int_clusters.py
```

Check minimization convergence and inspect the resulting `sia_cluster/dump.xyz` before interpreting the energy. The script computes `formation_energy` in eV in memory. To recover it from the output, subtract `coh_e * len(atoms)` from the final frame's total energy. Validate the hard-coded reference `coh_e` against a pristine tungsten calculation with the same potential and reference state before using this result quantitatively. The initial cell has 54,000 atoms and the minimizer allows up to 1,000 iterations. [Shared requirements and setup](../README.md)
