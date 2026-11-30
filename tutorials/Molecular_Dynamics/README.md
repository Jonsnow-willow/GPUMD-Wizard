# GPUMD workflows

These scripts build initial structures with ASE, write GPUMD inputs, and run the external solver. Some workflows use a restart from one stage to build the next. The two NEP files under `potentials/` are included with the tutorials.

## Requirements

Install GPUMD-Wizard using the [repository instructions](../../README.md#installation). Full simulations require a separately installed GPU-capable GPUMD build with `gpumd` on `PATH`. These scripts use the legacy `dump_exyz` command, which GPUMD 5.7 removed. Run the scripts as written with a build that accepts their legacy input syntax. For newer builds, check the generated `run.in` against the documentation and migrate the output commands before running. [GPUMD 5.7 release notes](https://github.com/brucefan1983/GPUMD/releases/tag/v5.7) · [Input migration details](https://github.com/brucefan1983/GPUMD/pull/1646)

## Prepare inputs on a CPU

Run this from the repository root in the installed Python environment. It
stages a 16-atom V model and the bundled potential in a new directory.

```python
from pathlib import Path
from tempfile import mkdtemp

from wizard.structure.atoms import AlloyInfo, Morph

potential = Path.cwd() / "tutorials/Molecular_Dynamics/potentials/nep.txt"
run_dir = Path(mkdtemp(prefix="wizard-gpumd-")) / "run"
atoms = AlloyInfo("V", "bcc", 2.997).create_bulk_atoms((2, 2, 2))
Morph(atoms).gpumd(
    dirname=str(run_dir),
    run_in=["potential nep.txt", "velocity 300", "time_step 1", "ensemble nve", "run 10"],
    nep_path=str(potential),
    run=False,
)
print(run_dir)
```

Check that `model.xyz` contains 16 V atoms and that the potential name in
`run.in` matches the copied `nep.txt`. [GPUMD preparation API](../../docs/api.md#simulation-inputs-and-drivers)

## Running in a scratch directory

Several scripts expect `../potentials/` relative to the working directory. Use the following POSIX shell commands from the repository root to copy the whole tutorial directory.

```sh
md_workdir=$(mktemp -d)
cp -R tutorials/Molecular_Dynamics/. "$md_workdir/"
cd "$md_workdir"
```

Follow the command on the selected tutorial page. GPUMD-Wizard requires each output directory to be new. After a solver failure, inspect the solver messages and start the example in a fresh copy. For staged jobs, check that each expected `restart.xyz` exists before using it to continue a calculation. A generated `run.in` confirms input preparation. A solver run also needs the expected trajectory, thermodynamic output, or restart for its final stage. [GPUMD output files](https://gpumd.org/gpumd/output_files/)

| Tutorial | Workflow |
| --- | --- |
| [Relaxation](relax/README.md) | Temperature sweep for BCC metals and VNbMoTaW |
| [Deformation](run_deform/README.md) | Uniaxial tensile runs along the cell z direction |
| [Crystallization](run_crystallization/README.md) | Heating, holding, and cooling protocols |
| [Deposition](run_deposit/README.md) | Successive carbon deposition cycles on a Cu slab |
| [Melting-point workflow](calc_melting_point/README.md) | Tungsten temperature sweep from a common restart |
| [Interstitial-cluster energy](calc_formation_e_int_clusters/README.md) | Relaxation and formation-energy calculation for a tungsten defect cluster |
| [Radiation damage](run_radiation_damage/README.md) | A single tungsten displacement cascade |
| [Overlapping cascades](run_radiation_overlap/README.md) | Successive tungsten cascades linked by restart files |
