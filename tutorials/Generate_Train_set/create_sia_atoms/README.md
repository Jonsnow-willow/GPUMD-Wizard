# Generate and relax self-interstitial configurations

For each frame in `../create_init_alloys/train.xyz`, independently select a
random host atom for each displacement vector. The script uses Cartesian
vectors `(1, 1, 1)`, `(1, 0, 0)`, and `(1, 1, 0)` in Å, with the two atoms
displaced to opposite sides of the chosen site. It relaxes the structures
with calorine's CPU calculator, `../potentials/nep89_20250409.txt`, and
a force threshold of 0.05 eV/Å.

Generate the [shared bulk input in a scratch copy](../README.md#prepare-a-scratch-copy),
then run from its `create_sia_atoms` directory.

```bash
python create_sia_atoms.py
```

`train.xyz` contains three frames per input frame, or 117 for the supplied
bulk set. Every output frame contains one more atom than its host frame.
Cell vectors and positions are in Å.
