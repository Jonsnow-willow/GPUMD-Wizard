# Data-processing tools

These scripts convert calculation data, select structures, or plot analysis
results. Install [GPUMD-Wizard](../../README.md#installation) first. Each script
reads and writes relative to the current working directory. From the repository
root, save the script directory as `tools="$PWD/tutorials/tools"`, then move to a
working directory containing copies of your inputs. Run the relevant command
from the table there.

| Command | Purpose and inputs | Additional requirements | Outputs |
| --- | --- | --- | --- |
| `python "$tools/calc_ase_vasp.py"` | Read an extended XYZ `train.xyz` and prepare VASP input for each frame. Use an empty scratch directory apart from the input. | VASP PAW datasets available to ASE via `VASP_PP_PATH`. | Numbered directories with files such as `INCAR`, `POSCAR`, and `POTCAR`. The script replaces any existing numbered directories it uses. |
| `python "$tools/extract_vasp_xyz.py"` | Collect frames from `vasprun.xml` files below the working directory. The results need stress and free energy for conversion to virial and frame energy. | `tqdm`. | Writes `train.xyz` in extended XYZ format and prints the number of collected frames and any unreadable files. |
| `python "$tools/fit_zbl_para.py"` | Fit a screened repulsive curve for W–W dimers from `dimer.xyz`. Each frame supplies two positions in Å and a total energy in eV. | SciPy and Matplotlib. Use an interactive backend to view the plot. | Prints the six fitted parameters and displays the data and fitted curve. |
| `python "$tools/peform_pca.py"` | Compare atomwise NEP descriptors for `train.xyz` and `test.xyz`, using `nep.txt`. | Calorine, scikit-learn, and Matplotlib. | Writes `pca.png` and prints descriptor dimensions and explained variance ratios. |
| `python "$tools/select_by_fps_from_pynep.py"` | Select frames from `test.xyz` by farthest-point sampling of mean NEP descriptors from `nep.txt`. | Calorine and SciPy. | Appends selected frames to `train.xyz`. Use a fresh working directory to create a separate selected dataset. |
