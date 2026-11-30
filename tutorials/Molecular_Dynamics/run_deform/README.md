# Uniaxial deformation

`run_deform.py` equilibrates BCC V, Nb, Mo, Ta, W, and VNbMoTaW at 300 K, then lengthens the cell along z. It builds the initial 3 × 3 × 3 supercells and uses the bundled `../potentials/nep.txt`.

Use these commands from the `Molecular_Dynamics` scratch copy with a compatible GPUMD executable on `PATH`.

```sh
cd run_deform
python run_deform.py
```

Each `<formula>/bcc/300K/utc_tensile/` directory contains the prepared inputs. GPUMD writes `thermo.out`, `dump.xyz`, and `restart.xyz` during the tensile stage. Check that the box length increases along z. `deform` takes a length increment in Å per step, which the script computes from the initial cell length, the strain rate in s⁻¹, and a time step of 1 fs. Each case uses 30,000 equilibration steps and two million tensile steps. [Shared requirements and setup](../README.md) · [GPUMD deformation command](https://gpumd.org/gpumd/input_parameters/deform.html)
