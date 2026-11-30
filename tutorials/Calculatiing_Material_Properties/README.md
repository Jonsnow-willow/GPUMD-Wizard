# Material-property tutorials

Start with the [two-atom vanadium example](../TESTING.md#manual-cpu-example-vanadium-with-the-bundled-nep-potential) for a short CPU calculation. The [core API guide](../../docs/api.md#material-properties) describes the units and return values shared by these tutorials.

| Tutorial | Workflow | Calculator or software |
| --- | --- | --- |
| [EAM_Zhou](EAM_Zhou/README.md) | Bulk, elastic, surface, phonon, and point-defect properties of 16 elemental metals | ASE `LAMMPSlib` and the bundled Zhou EAM files |
| [MoNbTaVW](MoNbTaVW/README.md) | Properties of five bcc metals and one multicomponent alloy | Calorine `CPUNEP` and the bundled MoNbTaVW potential |
| [UNEP_v1](UNEP_v1/README.md) | Benchmark calculations and plots from archived reference data | Calorine `CPUNEP` for calculated examples and Matplotlib for plots |
| [Griffith fracture toughness](Griffith_Fracture_Toughness/README.md) | Ideal cleavage toughness for prescribed cubic elastic constants and surface energies | NumPy |
