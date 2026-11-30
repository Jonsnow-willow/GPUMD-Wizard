# EAM_Zhou material properties

[calc_properties.py](calc_properties.py) evaluates 16 elemental metals using
the bundled Zhou `potentials/<element>.eam.alloy` files. It uses a conventional
cell for bulk properties and surfaces, a 3×3×3 supercell for phonons, and a
3×4×5 supercell for point defects. The elastic calculation uses a dimensionless
strain of `0.01` and the defect optimization uses `fmax=0.02`.

## Requirements and run command

Install [GPUMD-Wizard](../../../README.md#installation) and a LAMMPS Python
module with a loadable shared library and the `eam/alloy` pair style. Activate
that Python environment and run the following from the repository root. The
working directory supplies the relative `potentials/` paths and receives the
outputs. Starting with an empty directory keeps successive reports separate.

```bash
tutorial="$PWD/tutorials/Calculatiing_Material_Properties/EAM_Zhou"
workdir=$(mktemp -d)
cp "$tutorial/calc_properties.py" "$workdir/"
cp -R "$tutorial/potentials" "$workdir/"
cd "$workdir"
python calc_properties.py
```

## Outputs and checks

- `MaterialProperties.out` groups lattice geometry and bulk energies, elastic
  constants (GPa), 64 surface energies (J/m²), and 64 point-defect formation
  energies (eV). `MaterialProperties.xyz` stores the corresponding structures,
  including the matched periodic reference and slab for each surface.
- `eos_curve_out/` and `eos_curve_png/` contain volume–energy tables and plots.
  `phonon/` contains dispersion plots. `log.<element>` records the LAMMPS run.
- The [reference report](MaterialProperties.out) gives 1.5011 J/m² for Cu(111)
  and 3.8186 eV for the Pd self-interstitial initialized with `(1, 1, 1)`.
  The complete run was verified with Python 3.13.2, ASE 3.26.0,
  phonopy 2.43.6, and LAMMPS 29 Aug 2024 Update 1. The checked-in plots and
  EOS tables retain their original filenames. Fresh runs derive names from
  the structure labels.
