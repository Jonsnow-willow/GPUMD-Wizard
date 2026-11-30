# Crystallization protocol

`run_crystallization.py` prepares a temperature protocol for five BCC elemental metals and VNbMoTaW. Each initial supercell follows an NPT hold, a heating ramp, a high-temperature hold, and a cooling ramp. The script uses the bundled `../potentials/nep.txt`.

Use these commands from the `Molecular_Dynamics` scratch copy with a compatible GPUMD executable on `PATH`.

```sh
cd run_crystallization
python run_crystallization.py
```

Results are written below `<formula>/<lattice-constant tuple>/crystallization/`. For example, the V run uses `V/(2.997,)/crystallization/`. GPUMD-Wizard stages the model, commands, and potential. GPUMD writes `thermo.out`, `dump.xyz`, and `restart.xyz`. Inspect the temperature trace and atomic structure over the protocol to assess crystallization. Each composition uses 20.2 million integration steps, so this is a long external-solver job. [Shared requirements and setup](../README.md)
