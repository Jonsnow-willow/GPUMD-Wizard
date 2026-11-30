# Overlapping displacement cascades in tungsten

`run_radiation_overlap.py` relaxes a 20 × 20 × 20 BCC tungsten supercell and launches sequential cascades with randomized locations and directions. Each primary knock-on atom starts with a target energy of 500 eV. Every stage uses the bundled `../potentials/nep.txt`.

Use these commands from the `Molecular_Dynamics` scratch copy with a compatible GPUMD executable on `PATH`.

```sh
cd run_radiation_overlap
python run_radiation_overlap.py
```

Cascade `0/` reads `relax/restart.xyz`. Each later numbered directory reads the previous cascade's `restart.xyz` and writes its own trajectory, thermodynamic data, and restart. Check that these restart files exist and contain velocities throughout the sequence. The script runs 1,000 cascades of 30,000 steps each on a 16,000-atom cell after the initial relaxation. Budget GPU time and disk space for the full series. Retain the stage inputs to record the randomized sequence. [Shared requirements and setup](../README.md)
