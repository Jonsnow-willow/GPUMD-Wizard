# Elastic constants

Relax a reference cell for each of the 16 elements and calculate selected
elastic stiffness components with the bundled `../potentials/4-4-80/nep.txt`
potential and calorine's `CPUNEP`.

Install GPUMD-Wizard and run from this directory in a scratch copy of `UNEP_v1`.

```bash
python calc_elastice_constants.py
```

The fresh stiffness values are appended to `MaterialProperties.out` in GPa.
The relaxed reference cells are appended to `MaterialProperties.xyz`.
`elastic_constants.png` uses the historical NEP, DFT and EAM tables embedded in
the script. Zero bars can represent components missing from those tables.
