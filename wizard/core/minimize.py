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
    """Relax atoms and optionally their cell, with an opt-in convergence check."""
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
