# Core API reference

GPUMD-Wizard uses ASE `Atoms` for structures and ASE-compatible calculators for
energy, force, and stress evaluation. See the [installation instructions and Cu
quick example](../README.md#installation) for setup. Run examples that write
files in a separate working directory.

## Structures and datasets

| Entry point | Inputs, result, and side effects |
| --- | --- |
| `wizard.structure.atoms.AlloyInfo.create_bulk_atoms(supercell)` | Builds a new `Atoms` object. Pass lattice `a` in Å for `bcc` or `fcc`, then both `a` and `c` in Å for `hcp`. `supercell` gives the repeat counts along the three cell vectors. |
| `AlloyInfo.get_interstitial_sites(supercell, interstitial_type)` | Returns an array of fractional coordinates in the specified supercell. `create_interstitial_atoms()` selects sites from that array and returns a new structure. |
| `wizard.structure.atoms.Morph(atoms)` | The structure operations act in place. For example, `create_vacancy(index)` removes one atom using its zero-based index and returns `None`. Pass `atoms.copy()` to keep a pristine reference. |
| `wizard.structure.generator.Generator.get_bulk_structures(calc, supercell)` | Returns a list of new structures for the generated composition and lattice combinations. A supplied calculator is attached to each structure and used to relax it. `supercell` maps each lattice name to its repeat counts. |
| `wizard.utils.frames.MultiMol(frames)` | `deform()`, `random_strain()`, `random_displacement()`, `get_vacancies()`, and `get_sias()` return lists of modified copies. Cell scale factors and strain amplitudes are dimensionless. Cartesian displacements are in Å. `dump(filename)` appends the frames and returns `None`. |

For multicomponent structures, `AlloyInfo` sets `atoms.info['nominal_formula']`
and samples site occupations. The finite-cell composition and site order can
vary between draws. Use the actual `Atoms` symbols to identify the composition
and save the exact structure as XYZ when comparing results for the same alloy
configuration. See the [structure], [generator], and [dataset] docstrings for
the site conventions and random operations.

## Material properties

[`MaterialCalculator`][properties] copies the input structure and stores its
reference energy per atom in `atom_energy` (eV/atom). `clamped=True` skips the
initial relaxation. Individual property methods can relax their own structures.
The calculator must provide potential energies. Relaxation and phonons use
forces, and variable-cell relaxation also uses stress.

[`relax(atoms, ...)`][relax] changes the supplied structure in place and returns
`None`. `constant_cell=True` limits optimization to the atomic positions.
`scalar_pressure` is in GPa. `fmax` and `steps` set the optimizer's convergence
threshold and step budget. `require_convergence=True` raises `RuntimeError` if
the optimizer reports failure to converge. Property methods that manage their
own cell constraints describe those stages in their docstrings.

| Method | Python return | Files and units |
| --- | --- | --- |
| `lattice_constant()` | `list[str]` with the property lines | `MaterialProperties.out` gives lengths in Å, angles in degrees, volume in Å³ and Å³/atom, and energy in eV/atom. The reference structure is appended to `MaterialProperties.xyz`. |
| `elastic_constant(epsilon=1e-3)` | `dict` with the full 6×6 `Cij` array in GPa and the `output` list of text lines | `epsilon` is dimensionless strain. The report shows selected components in GPa. The reference structure is appended to XYZ. |
| `isolate_atom_energy()` | `list[str]` with one energy per species in eV | Appends an energy block and the isolated-atom structures. |
| `eos_curve()` | `str` path to the EOS plot | `eos_curve_out/` records volume in Å³/atom and energy in eV/atom from a uniform cell-scale scan. The scaled structures are appended to XYZ. |
| `dimer_curve(distances=...)` | `list[str]` of plot paths | Distances are in Å. The values under `Energy(eV)` in `dimer_curve_out/` are per atom. Sample structures are appended to XYZ. |
| `phonon_dispersion()` | `str` path to the phonon plot | Writes a PNG under `phonon/`. Custom special points use fractional reciprocal coordinates. |
| `formation_energy_surface(hkl, layers, shuffle_symbols)` | `float` in **meV/Å²** | The report gives **J/m²**. The matched periodic bulk reference and relaxed slab are appended to XYZ. |
| `formation_energy_vacancy()`, `formation_energy_divacancies()`, `formation_energy_sia()` | `float` in eV for the constructed defect | Appends the defect energy to the report and the relaxed configuration to XYZ. An SIA displacement is applied in opposite Cartesian directions, in Å, to the two atoms at the chosen site. |
| `migration_energy_vacancy(index0, index1)` | NumPy array of NEB image energies in eV, shifted so the lowest image is zero | The report gives the barrier (highest minus lowest image energy) separately. The image structures and path plot are also written. |

Surface energy uses the energy difference between a slab and its periodic bulk
reference divided by twice the slab's in-plane area. Multiply the Python
return value by approximately 0.01602 to convert meV/Å² to J/m².

The default vacancy and self-interstitial methods subtract the number of atoms
in the defective cell times the reference energy per atom. This uses the host's
average reference energy for a multicomponent structure.
`AlloyCalculator.formation_energy_interstitial()` supports a species-specific
`chemical_potential` in eV/atom and returns the total formation energy for the
requested insertions in eV.

For example, the following returns a surface energy in meV/Å² and appends the
two structures and the corresponding report value in J/m².

```python
from ase.calculators.emt import EMT
from wizard.calc.calculator import MaterialCalculator
from wizard.structure.atoms import AlloyInfo

atoms = AlloyInfo("Cu", "fcc", 3.61).create_bulk_atoms((1, 1, 1))
properties = MaterialCalculator(atoms, EMT(), clamped=True)
gamma = properties.formation_energy_surface((1, 1, 1), layers=6)
print(f"Cu(111) surface energy: {gamma:.2f} meV/Å²")
```

The EMT example gives about 64.23 meV/Å², displayed as 1.0291 J/m² in the report.

The [validation guide](../tutorials/TESTING.md) gives an independent CPU NEP
example and points to the larger LAMMPS and NEP tutorials.

## Extended XYZ exchange

[`read_xyz(filename)` and `dump_xyz(filename, atoms)`][xyz] are in
`wizard.utils.io`. The reader returns `list[Atoms]` in file order and expects
`Lattice` and `Properties` in each frame. The writer appends one frame and
returns `None`. Cell lengths and positions are in Å, masses are in atomic mass
units, and velocities are copied directly from `atoms.get_velocities()`. The
writer reads optional frame metadata from `atoms.info`.

| Metadata | Expected value |
| --- | --- |
| `energy` | Total frame energy in eV |
| `forces` | One Cartesian vector per atom in eV/Å |
| `stress` | A 3×3 tensor or six ASE Voigt components in eV/Å³. The writer also derives the virial in eV as `-volume × stress`. |
| `group` | One integer array of length `len(atoms)` per group column |
| `mag` | One scalar or three components per atom |
| `config_type`, `weight` | Configuration label and scalar frame weight |

## Simulation inputs and drivers

[`Morph.gpumd(dirname=..., run_in=..., nep_path=..., run=False)`][gpumd] prepares
a new run directory with `model.xyz`, `run.in`, the potential file, and an
optional electron-stopping file. Resolve input paths from the calling
directory and use the copied potential's basename in the `potential` command.
The method returns `None`. Set `run=True` to invoke the configured external
GPUMD executable in that directory.

[`MolecularDynamics.run()` and `MCMD.run()`][md] are Python drivers. Pass `calc`
to the constructor along with an `Atoms` object that has velocities, or pass
`temperature_K` to initialize them. These drivers update the supplied `Atoms`
in place and return `None`. Time steps are in fs, temperatures in K, and
external pressure in GPa. Thermodynamic reports go to standard output, and the
optional dump interval appends frames to `dump.xyz`. MCMD also appends MC
statistics to `mcmd.out`. The NPT ensemble requires calculator stress.

[structure]: ../wizard/structure/atoms.py
[generator]: ../wizard/structure/generator.py
[dataset]: ../wizard/utils/frames.py
[properties]: ../wizard/calc/calculator.py
[relax]: ../wizard/core/minimize.py
[xyz]: ../wizard/utils/io.py
[gpumd]: ../wizard/structure/atoms.py
[md]: ../wizard/core/run.py
