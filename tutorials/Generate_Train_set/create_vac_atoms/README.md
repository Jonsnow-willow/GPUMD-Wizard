# Generate vacancy configurations

Create copies with 1, 3, or 6 vacancies for every frame in
`../create_init_alloys/train.xyz`. Sites are chosen randomly without
replacement. The script opens the bundled `../potentials/nep89_20250409.txt`
with calorine's CPU calculator and writes the vacancy structures before
defect relaxation.

Generate the [shared bulk input in a scratch copy](../README.md#prepare-a-scratch-copy),
then run from its `create_vac_atoms` directory.

```bash
python create_vac_atoms.py
```

`train.xyz` contains three frames per input frame, or 117 for the supplied
bulk set. The atom counts for a host of size `N` are `N - 1`, `N - 3`,
and `N - 6`. Cell vectors and positions are in Å.
