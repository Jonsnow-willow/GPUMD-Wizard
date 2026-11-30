# Generate and relax bulk alloy cells

Generate elemental Nb and Nb binaries with Mo, Ta, W, or V. The binary
ratios are 1:3, 1:1, and 3:1. Each composition uses FCC, BCC, and HCP
prototypes with `3 × 3 × 3` repeats. The script relaxes the resulting
cells and atomic positions with calorine's CPU calculator and the bundled
`../potentials/nep89_20250409.txt`.

Use the [scratch workflow](../README.md#prepare-a-scratch-copy) and run from
its `create_init_alloys` directory.

```bash
python create_init_alloys.py
```

The output `train.xyz` is the shared input for the other four examples. A
fresh run writes 39 periodic frames, 13 with 108 atoms (FCC) and 26 with 54
atoms (BCC or HCP). The file records cell vectors and positions in Å.
