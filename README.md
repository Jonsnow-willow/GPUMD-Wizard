![GPUMD-Wizard](https://raw.githubusercontent.com/Jonsnow-willow/GPUMD-Wizard/v3.0.0/G-Wizard.png)

# GPUMD-Wizard
GPUMD-Wizard provides Python workflows for atomistic structure preparation, material-property evaluation, and simulation setup. It uses [ASE](https://wiki.fysik.dtu.dk/ase/index.html) (Atomic Simulation Environment) objects and calculators to connect alloy and defect structures with property calculations, extended-XYZ datasets, and [GPUMD](https://github.com/brucefan1983/GPUMD) runs.

## Features
* Construct and perturb bulk, alloy, and defect structures using ASE objects.
* Evaluate material properties with ASE-compatible calculators, including equations of state, elastic constants, phonons, surfaces, and defects.
* Process extended-XYZ datasets and select candidate configurations for external potential-training workflows.
* Prepare GPUMD input files and run simulations, including irradiation workflows.
* Perform calculator-driven molecular dynamics and hybrid molecular-dynamics/Monte-Carlo sampling.

## Tutorials

* [Material-property calculations](https://github.com/Jonsnow-willow/GPUMD-Wizard/tree/v3.0.0/tutorials/Calculatiing_Material_Properties) include scripts and selected outputs for EAM and NEP potentials.
* [Structure and dataset generation](https://github.com/Jonsnow-willow/GPUMD-Wizard/tree/v3.0.0/tutorials/Generate_Train_set) covers bulk alloys, perturbations, vacancies, and interstitial configurations.
* [GPUMD workflows](https://github.com/Jonsnow-willow/GPUMD-Wizard/tree/v3.0.0/tutorials/Molecular_Dynamics) cover relaxation, deformation, deposition, crystallization, and irradiation.
* [Data-processing tools](https://github.com/Jonsnow-willow/GPUMD-Wizard/tree/v3.0.0/tutorials/tools) help prepare and inspect external calculation data.

## Installation

GPUMD-Wizard requires Python 3.10 or newer. These commands create a virtual
environment and install the latest release from [PyPI](https://pypi.org/project/gpumd-wizard/).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade gpumd-wizard
```

On Windows, activate the environment with `.venv\Scripts\activate`.
To install the version [archived on Zenodo](https://doi.org/10.5281/zenodo.25701522),
run `python -m pip install gpumd-wizard==3.0.0`.

To work with the development version, run these commands in an activated virtual environment.

```bash
git clone --branch main https://github.com/Jonsnow-willow/GPUMD-Wizard.git
cd GPUMD-Wizard
python -m pip install .
```

Pip installs ASE, NumPy, calorine, phonopy, spglib and Matplotlib automatically.
See [pyproject.toml](https://github.com/Jonsnow-willow/GPUMD-Wizard/blob/v3.0.0/pyproject.toml)
for the version requirements.

GPUMD execution requires a separately installed [GPUMD executable](https://gpumd.org/).
LAMMPS-based tutorials require LAMMPS with its Python interface. These external
programs are not needed for the quick example.
NEP calculations additionally require a suitable potential file.

### Upgrading from 2.1.0

Version 3.0.0 changes the headings and layout of `MaterialProperties.out` and
the text returned by material-property methods. If your scripts parse these
lines, check the [release notes](https://github.com/Jonsnow-willow/GPUMD-Wizard/releases/tag/v3.0.0)
and update the parsers. For the full 6 × 6 elastic stiffness matrix in GPa,
use `properties.elastic_constant()["Cij"]`.

## Quick example

This four-atom Cu example uses ASE's built-in EMT calculator on a CPU. Run it in a
scratch directory because property methods append results to `MaterialProperties.out`
and `MaterialProperties.xyz` in the current working directory.

```python
from ase.calculators.emt import EMT
from wizard.structure.atoms import AlloyInfo
from wizard.calc.calculator import MaterialCalculator

atoms = AlloyInfo("Cu", "fcc", 3.61).create_bulk_atoms((1, 1, 1))
properties = MaterialCalculator(atoms, EMT(), clamped=True)
print("\n".join(properties.lattice_constant()))
```

With `clamped=True`, the reported lattice constants remain 3.6100 Å and the
volume is 11.761 Å³/atom. Omit it to relax the structure before evaluation.

See the [core API reference](https://github.com/Jonsnow-willow/GPUMD-Wizard/blob/v3.0.0/docs/api.md) for input and output units, return
values, and the files each workflow produces.

## Authors:

| Name                  | contact                           |
| --------------------- | --------------------------------- |
| Jiahui Liu            | liujiahui@zgci.ac.cn              |

## Citations

| Reference             | cite for what?                    |
| --------------------- | --------------------------------- |
| [1]                   | NEP + ZBL |
| [2]                   | UNEP |
| [3]                   | MoNbTaVW |
| [4]                   | for any work that used `GPUMD`    |

## References

[1] Jiahui Liu, Jesper Byggmästar, Zheyong Fan, Ping Qian, and Yanjing Su,
[Large-scale machine-learning molecular dynamics simulation of primary radiation damage in tungsten](https://doi.org/10.1103/PhysRevB.108.054312),
Phys. Rev. B **108**, 054312 (2023).

[2] Keke Song, Rui Zhao, Jiahui Liu, Yanzhou Wang, Eric Lindgren, Yong Wang, Shunda Chen, Ke Xu, Ting Liang, Penghua Ying, Nan Xu, Zhiqiang Zhao, Jiuyang Shi, Junjie Wang, Shuang Lyu, Zezhu Zeng, Shirong Liang, Haikuan Dong, Ligang Sun, Yue Chen, Zhuhua Zhang, Wanlin Guo, Ping Qian, Jian Sun, Paul Erhart, Tapio Ala-Nissila, Yanjing Su, Zheyong Fan,
[General-purpose machine-learned potential for 16 elemental metals and their alloys](https://doi.org/10.1038/s41467-024-54554-x),
Nature Communications **15**, 10208 (2024).

[3] Jiahui Liu, Jesper Byggmästar, Zheyong Fan, Bing Bai, Ping Qian, and Yanjing Su,
[Utilizing a machine-learned potential to explore enhanced radiation tolerance in the MoNbTaVW high-entropy alloy](https://www.sciencedirect.com/science/article/pii/S0022311525003988),
Journal of Nuclear Materials, 156004 (2025).

[4] Ke Xu, Hekai Bu, Shuning Pan, Eric Lindgren, Yongchao Wu, Yong Wang, Jiahui Liu, Keke Song, Bin Xu, Yifan Li, Tobias Hainer, Lucas Svensson, Julia Wiktor, Rui Zhao, Hongfu Huang, Cheng Qian, Shuo Zhang, Zezhu Zeng, Bohan Zhang, Benrui Tang, Yang Xiao, Zihan Yan, Jiuyang Shi, Zhixin Liang, Junjie Wang, Ting Liang, Shuo Cao, Yanzhou Wang, Penghua Ying, Nan Xu, Chengbing Chen, Yuwen Zhang, Zherui Chen, Xin Wu, Wenwu Jiang, Esme Berger, Yanlong Li, Shunda Chen, Alexander J. Gabourie, Haikuan Dong, Shiyun Xiong, Ning Wei, Yue Chen, Jianbin Xu, Feng Ding, Zhimei Sun, Tapio Ala-Nissila, Ari Harju, Jincheng Zheng, Pengfei Guan, Paul Erhart, Jian Sun, Wengen Ouyang, Yanjing Su, Zheyong Fan, [GPUMD 4.0: A high-performance molecular dynamics package for versatile materials simulations with machine-learned potentials](https://doi.org/10.1002/mgea.70028), MGE Advances **3**, e70028 (2025).
