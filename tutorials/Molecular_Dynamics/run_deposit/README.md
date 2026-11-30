# Carbon deposition on Cu(111)

`run_deposit.py` builds and relaxes a Cu(111) slab, then adds 20 carbon atoms at random lateral positions in each of 20 deposition cycles. It loads the bundled `../potentials/nep89_20250409.txt` with Calorine during setup and uses the same file for GPUMD.

Use these commands from the `Molecular_Dynamics` scratch copy with a compatible GPUMD executable on `PATH`.

```sh
cd run_deposit
python run_deposit.py
```

The first cycle reads `relax/restart.xyz`. Later cycles read the preceding `deposit/<cycle>/restart.xyz`, with cycles numbered from zero. Inspect each prepared `model.xyz` to check the slab, added atoms, and atoms selected for the fixed group. The script assigns that group using a Cartesian z threshold of 5 Å. Completed deposition stages produce `dump.xyz`, `thermo.out`, and `restart.xyz`. Each cycle runs 60,000 steps following the initial 30,000-step relaxation. [Shared requirements and setup](../README.md)
