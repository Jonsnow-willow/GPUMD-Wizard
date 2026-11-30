# Generate strained and displaced configurations

For each frame in `../create_init_alloys/train.xyz`, scale the cell and its
positions by 0.95, 1.00, and 1.05. Each scaled copy then gets a random cell
deformation with dimensionless perturbations of up to 0.04 per matrix
component and random positional displacements of up to 0.4 Å per Cartesian
component. NumPy and GPUMD-Wizard generate the perturbed geometries directly.

Generate the [shared bulk input in a scratch copy](../README.md#prepare-a-scratch-copy),
then run from its `create_rattled_atoms` directory.

```bash
python create_rattled_atoms.py
```

`rattled_train.xyz` contains three frames per input frame, or 117 for the
supplied bulk set. Each output has the host's atom count and composition.
Cell vectors and positions are in Å.
