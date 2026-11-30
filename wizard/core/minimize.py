from ase.optimize import BFGS, LBFGS, FIRE, GPMin
from ase.optimize.sciopt import SciPyFminBFGS
from ase.filters import FrechetCellFilter
from ase.units import GPa
from ase import Atoms

def relax(atoms: Atoms,
          fmax: float = 0.001,
          steps: int = 500,
          minimizer: str = 'bfgs',
          constant_cell: bool = False,
          constant_volume: bool = False,
          hydrostatic_strain: bool = False,
          scalar_pressure: float = 0.0,
          *,
          require_convergence: bool = False,
          **kwargs) -> None:
    """
    Relax atomic positions and optionally the cell in place.

    Parameters
    ----------
    atoms : ase.Atoms
        Structure with an attached calculator that supplies forces. Cell
        relaxation also requires stress. With ``constant_cell=True``, an ASE
        optimizable such as a NEB path can also be supplied.
    fmax : float, optional
        ASE optimizer force threshold (eV/Å for atomic forces). For a variable
        cell, the filtered cell degrees of freedom also enter the convergence
        check.
    steps : int, optional
        Maximum number of optimizer steps.
    minimizer : {'bfgs', 'lbfgs', 'bfgs-scipy', 'fire', 'gpmin'}, optional
        ASE optimizer to run.
    constant_cell : bool, optional
        If True, relax atomic positions with the cell held fixed.
    constant_volume : bool, optional
        If True, constrain volume during variable-cell relaxation.
    hydrostatic_strain : bool, optional
        If True, restrict variable-cell strain to uniform scaling.
    scalar_pressure : float, optional
        Applied pressure in GPa for variable-cell relaxation. Positive values
        indicate compression.
    require_convergence : bool, optional
        If True, raise if the optimizer finishes without meeting the force
        threshold. The default leaves the last geometry in place.
    **kwargs : dict
        Additional ASE optimizer settings, such as ``logfile`` and
        ``trajectory``.

    Raises
    ------
    RuntimeError
        If convergence is required and the optimizer does not converge.
    """
    if constant_cell:
        ucf = atoms
    else:
        ucf = FrechetCellFilter(
            atoms,
            hydrostatic_strain=hydrostatic_strain,
            constant_volume=constant_volume,
            scalar_pressure=scalar_pressure * GPa,
        )
    kwargs['logfile'] = kwargs.get('logfile', None)
    if minimizer == 'bfgs':
        dyn = BFGS(ucf, **kwargs)
    elif minimizer == 'lbfgs':
        dyn = LBFGS(ucf, **kwargs)
    elif minimizer == 'bfgs-scipy':
        dyn = SciPyFminBFGS(ucf, **kwargs)
    elif minimizer == 'fire':
        dyn = FIRE(ucf, **kwargs)
    elif minimizer == 'gpmin':
        dyn = GPMin(ucf, **kwargs)
    else:
        raise ValueError(f'Unknown minimizer: {minimizer}')

    converged = dyn.run(fmax=fmax, steps=steps)
    if require_convergence and not converged:
        raise RuntimeError(
            f'{minimizer} relaxation did not converge within {steps} steps (fmax={fmax:g})'
        )
