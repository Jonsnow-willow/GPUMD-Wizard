# Generate and relax Frenkel-pair configurations

For each host in `../create_init_alloys/train.xyz`, remove ten randomly
chosen atoms and reinsert them near distinct remaining sites. The initial
displacement from each chosen site is 1.2 Å in a random direction. The script
relaxes each configuration with calorine's CPU calculator and the bundled
`../potentials/nep89_20250409.txt`, using a force threshold of 0.05 eV/Å.

Generate the [shared bulk input in a scratch copy](../README.md#prepare-a-scratch-copy),
then run from its `create_fks_atoms` directory.

```bash
python create_fks_atoms.py
```

`train.xyz` contains one frame per input frame, or 39 for the supplied bulk
set. Reinsertion preserves the host atom count and elemental composition.
Cell vectors and positions are in Å.
