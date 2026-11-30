# Equation-of-state plot

Plot the NEP and DFT formation energies already stored in `data.json` against
volume. ASE's reference structures determine the FCC, BCC and HCP panels.

Run from this directory in a scratch copy of `UNEP_v1` with ASE and Matplotlib
installed.

```bash
python plot_eos_curve.py
```

The script writes `eos_curve.png`, using Å³/atom for volume and eV/atom for
energy. The numbers come from the supplied JSON.
