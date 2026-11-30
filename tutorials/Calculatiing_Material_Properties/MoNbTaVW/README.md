# MoNbTaVW material properties

[calc_properties.py](calc_properties.py) evaluates bcc V, Nb, Mo, Ta, and W,
then samples a 54-atom VNbMoTaW alloy. The elemental part calculates lattice,
elastic, EOS, phonon, vacancy, and vacancy-migration properties. The alloy part
also calculates isolated-atom references and dimer curves.

## Requirements and run command

Use the [GPUMD-Wizard Python environment](../../../README.md#installation) with
Calorine `CPUNEP` and the bundled [`potentials/nep.txt`](potentials/nep.txt).
The full workflow runs through the Python CPU calculator. The
[two-atom V example](../../TESTING.md#manual-cpu-example-vanadium-with-the-bundled-nep-potential)
is a smaller check of the same potential. For the full calculation, activate
the environment and run the following from the repository root.

```bash
tutorial="$PWD/tutorials/Calculatiing_Material_Properties/MoNbTaVW"
workdir=$(mktemp -d)
cp "$tutorial/calc_properties.py" "$workdir/"
cp -R "$tutorial/potentials" "$workdir/"
cd "$workdir"
python calc_properties.py
```

## Outputs and checks

- `MaterialProperties.out` records the scalar results. `MaterialProperties.xyz`
  contains the relaxed cells, sampled configurations, and NEB images.
- Curve tables and figures are written under `eos_curve_out/`,
  `eos_curve_png/`, `dimer_curve_out/`, and `dimer_curve_png/`. Phonon and
  vacancy-migration plots are written under `phonon/` and
  `migration_energy_vacancy/`. Fresh filenames use the structure labels.
- The [reference report](MaterialProperties.out) lists a V lattice constant
  of 2.9967 Å and `C11 = 284.54 GPa`. The archived alloy uses the saved site
  occupations from [MaterialProperties.xyz](MaterialProperties.xyz), with
  actual composition `Mo11Nb11Ta11V11W10` and a V vacancy at site 0 giving
  1.3299 eV. The script samples new occupations on each run. Compare alloy
  values using the same actual composition and site occupations.
