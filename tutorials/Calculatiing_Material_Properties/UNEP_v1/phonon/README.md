# Phonon dispersion

Generate a phonon dispersion figure for each of the 16 metals. The script builds
and relaxes `3 × 3 × 3` supercells, evaluates forces on the CPU using calorine's
`CPUNEP` and the bundled `../potentials/4-4-80/nep.txt`, and calculates the
dispersion with Phonopy.

Install GPUMD-Wizard and run from this directory in a scratch copy of `UNEP_v1`.

```bash
python calc_phonon.py
```

The figures are written under `phonon/` as `{info}_phono.png`. The output label
`{info}` comes from the supercell formula and configuration tag.
