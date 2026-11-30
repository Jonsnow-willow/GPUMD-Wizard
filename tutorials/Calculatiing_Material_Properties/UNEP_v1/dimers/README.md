# W–W dimer energy

Evaluate the potential energy of a W–W pair at 20 separations from 1.5 to 3.4 Å.
The script builds the pair in a large periodic ASE cell and evaluates it on the
CPU with calorine's `CPUNEP`. It reads the bundled potential from
`../potentials/4-4-80/nep.txt`.

Run from this directory in a scratch copy of `UNEP_v1` with ASE, calorine and
Matplotlib installed.

```bash
python calc_dimer.py
```

The script writes `dimer.png`, with energy in eV/atom and separation in Å.
