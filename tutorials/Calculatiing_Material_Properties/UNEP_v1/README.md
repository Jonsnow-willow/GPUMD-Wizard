# UNEP-v1 property examples

These examples cover UNEP-v1 property calculations and plots from stored
benchmarks for elemental metals.

| Example | Data used in the figure |
| --- | --- |
| [Dimer energy](dimers/README.md) | W–W energies evaluated on the CPU |
| [Elastic constants](elastic_constants/README.md) | Embedded benchmark tables |
| [Equation of state](eos_curve/README.md) | Bundled NEP and DFT data |
| [Monovacancy energies](mono_vacancy/README.md) | CPU NEP calculations and an embedded DFT table |
| [Phonon dispersion](phonon/README.md) | CPU NEP forces and Phonopy |
| [Surface energies](surface_energies/README.md) | Bundled NEP and DFT data |

[Install GPUMD-Wizard](../../../README.md#installation) for the calculation
examples. They use calorine's `CPUNEP` with the [bundled 4-4-80 potential](potentials/4-4-80/nep.txt)
and run on the CPU. The surface plot also requires `pandas`.

Copy the `UNEP_v1` directory to a scratch location before running an example.
Run the command from its subdirectory in that copy so it can find its inputs
and generate local outputs without overwriting the checked-in figures.
