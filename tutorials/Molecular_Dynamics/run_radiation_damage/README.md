# Single displacement cascade in tungsten

`run_primary_radiaion.py` prepares and relaxes a 20 × 20 × 20 BCC tungsten supercell. It then gives the primary knock-on atom an initial target energy of 500 eV along the [1, 3, 5] direction to start a single displacement cascade. It uses the bundled `../potentials/nep.txt` for both stages.

Use these commands from the `Molecular_Dynamics` scratch copy with a compatible GPUMD executable on `PATH`.

```sh
cd run_radiation_damage
python run_primary_radiaion.py
```

The cascade reads the final `relax/restart.xyz` and writes its prepared inputs to `radiation/cascade/`. Confirm that the relaxation restart exists and contains velocities, then inspect the cascade trajectory `dump.xyz` and the final `restart.xyz`. The cascade includes 70,000 steps after a one-step initial snapshot. Interpret the resulting structure with a separate defect analysis. [Shared requirements and setup](../README.md)
