# Monovacancy formation energies

Calculate one vacancy formation energy per element using `3 × 4 × 5` supercells.
The script relaxes each reference cell, removes atom 0 and relaxes the vacancy
structure. The CPU calculator is calorine's `CPUNEP` with the bundled potential
at `../potentials/4-4-80/nep.txt`.

Install GPUMD-Wizard and run from this directory in a scratch copy of `UNEP_v1`.

```bash
python calc_mono_vacancy.py
```

The script appends formation energies in eV to `MaterialProperties.out` and
defect structures to `MaterialProperties.xyz`. It also writes `mono_vacancy.png`
with the newly calculated NEP values and the DFT values embedded in the script.
