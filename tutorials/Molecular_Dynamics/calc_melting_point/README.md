# Tungsten melting-point workflow

`calc_melting_point.py` divides a 10 × 10 × 20 BCC tungsten supercell into two groups along z. It equilibrates the cell, applies distinct thermostat targets to the two groups, and uses the resulting configuration to start runs at 3400, 3500, 3600, and 3700 K. The script uses the bundled `../potentials/nep.txt`.

Use these commands from the `Molecular_Dynamics` scratch copy with a compatible GPUMD executable on `PATH`.

```sh
cd calc_melting_point
python calc_melting_point.py
```

The preparation stage writes `dump.xyz`, `thermo.out`, and `restart.xyz` in `melting_point/relax/`. Each temperature run reads that common restart and writes a trajectory and thermodynamic data under `melting_point/<temperature>/`. Use those results to examine phase evolution across the temperature range. The script leaves melting-point estimation to the reader. Preparation includes a one-million-step stage, followed by 30,000 steps per candidate temperature. [Shared requirements and setup](../README.md)
