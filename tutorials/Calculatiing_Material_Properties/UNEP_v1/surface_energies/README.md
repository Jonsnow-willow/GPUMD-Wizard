# Surface-energy plot

Plot the NEP and DFT surface energies stored in `data.json`. Each record
provides an element, a surface orientation, and the two energies in J/m².
The script groups the cubic metals by structure and plots Mg, Ti and Zr in the
HCP panel.

Run from this directory in a scratch copy of `UNEP_v1` with ASE and Matplotlib
installed. Install the extra plotting dependency `pandas` in the same environment.

```bash
python -m pip install pandas
python plot_surface_energies.py
```

The script writes `surface_energies.png` from the supplied data.
