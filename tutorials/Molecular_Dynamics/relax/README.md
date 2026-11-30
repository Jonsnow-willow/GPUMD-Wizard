# Relaxation across temperatures

`run_gpumd.py` prepares and runs NPT relaxation for five BCC elemental metals and the VNbMoTaW alloy at nine temperatures. It builds 3 × 3 × 3 supercells and uses the bundled `../potentials/nep.txt`.

Use these commands from the `Molecular_Dynamics` scratch copy with a compatible GPUMD executable on `PATH`.

```sh
cd relax
python run_gpumd.py
```

Each `<formula>/bcc/<temperature>K/relax/` directory receives `model.xyz`, `run.in`, and the copied potential. Successful solver runs write `thermo.out`, `dump.xyz`, and `restart.xyz`. Check the thermodynamic trace and the final restart for each condition. The full sweep launches 54 runs of 30,000 steps. The alloy site assignment is random, so retain its generated `model.xyz` when comparing runs. [Shared requirements and setup](../README.md)
