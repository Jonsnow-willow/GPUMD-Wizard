# Generate candidate training structures

Start with periodic Nb and Nb-binary bulk cells. Use that shared set to generate
vacancies, self-interstitials, Frenkel pairs, or strained and displaced cells.
Each downstream example reads the same bulk set independently.

Install GPUMD-Wizard using the [repository instructions](../../README.md#installation).
The bundled [NEP89 potential](potentials/nep89_20250409.txt) is read by
calorine's CPU calculator for the steps that load a model.

## Prepare a scratch copy

From the repository root, copy the scripts and potential into an empty
directory. This preserves the relative input paths and avoids appending new
frames to the checked-in example outputs.

```bash
source_workflow="$PWD/tutorials/Generate_Train_set"
workflow="$(mktemp -d)/Generate_Train_set"
mkdir -p "$workflow/potentials"
cp "$source_workflow/potentials/nep89_20250409.txt" "$workflow/potentials/"

for step in create_init_alloys create_vac_atoms create_sia_atoms create_fks_atoms create_rattled_atoms; do
    mkdir -p "$workflow/$step"
    cp "$source_workflow/$step/$step.py" "$workflow/$step/"
done

(cd "$workflow/create_init_alloys" && python create_init_alloys.py)
printf '%s\n' "$workflow"
```

Run the remaining examples from their own directories under `$workflow`.
Keep `create_init_alloys/train.xyz` in place so they can read it. Use a fresh
scratch copy for an independent rerun.

| Step | Extended XYZ output | Frames for the supplied settings |
| --- | --- | ---: |
| [Bulk cells](create_init_alloys/README.md) | `create_init_alloys/train.xyz` | 39 |
| [Vacancies](create_vac_atoms/README.md) | `create_vac_atoms/train.xyz` | 117 |
| [Self-interstitials](create_sia_atoms/README.md) | `create_sia_atoms/train.xyz` | 117 |
| [Frenkel pairs](create_fks_atoms/README.md) | `create_fks_atoms/train.xyz` | 39 |
| [Strained and displaced cells](create_rattled_atoms/README.md) | `create_rattled_atoms/rattled_train.xyz` | 117 |

The files contain candidate structures for a separate labeling step. Cell
vectors and Cartesian positions are in Å. Element occupations, defect sites,
and perturbations are sampled randomly, so use the frame and atom counts to
check a rerun.
