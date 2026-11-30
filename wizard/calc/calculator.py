from itertools import combinations_with_replacement
from math import gcd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt 
import numpy as np
import os

from ase import Atom, Atoms
from ase.build import cut, rotate, surface
from ase.constraints import FixedLine
from ase.calculators.calculator import Calculator
from ase.formula import Formula
from ase.mep import NEB
from ase.units import J
from calorine.tools import get_elastic_stiffness_tensor

from .phono import PhonoCalc
from ..core.minimize import relax
from ..structure.atoms import SUPPORTED_LATTICE_TYPES, Morph, AlloyInfo
from ..utils.io import dump_xyz
from ..utils.tools import plot_band_structure

class MaterialCalculator():
    """Evaluate material properties with an ASE calculator."""

    def __init__(self, 
                 atoms: Atoms, 
                 calculator: Calculator, 
                 clamped: bool = False, 
                 **kwargs):
        """
        Prepare an atomic structure as the reference for property calculations.

        Property methods may append structures to ``MaterialProperties.xyz``
        and text summaries to ``MaterialProperties.out`` in the current working
        directory. Plot and curve methods also write task-specific files.

        Parameters
        ----------
        atoms : Atoms
            Input ASE structure, which is copied before attaching the calculator.
        calculator : Calculator
            ASE calculator that supplies potential energy. Relaxation and phonons
            require forces, and variable-cell relaxation also requires stress.
        clamped : bool, optional
            If True, evaluate the input geometry as the reference without an
            initial relaxation. Individual property methods may still relax
            their own structures.
        **kwargs : dict
            Settings for ``wizard.core.minimize.relax``, such as ``fmax``,
            ``steps``, and ``require_convergence``. Individual methods may
            impose constraints or use a separate solver's defaults.

        Attributes
        ----------
        atoms : Atoms
            The reference structure used for property calculations.
        calc : Calculator
            The calculator used for energy evaluation.
        kwargs : dict
            Relaxation keyword arguments.
        atom_energy : float
            Reference energy per atom (eV/atom).
        info : str
            Output label composed from formula and config_type.
        """
        if not isinstance(atoms, Atoms):
            raise TypeError('Input configuration must be an ASE Atoms object'
                            f', not type {type(atoms)}.')
        if not isinstance(calculator, Calculator):
            raise TypeError('Input calculator must be an ASE Calculator object'
                            f', not type {type(calculator)}.')
        
        atoms = atoms.copy()
        atoms.calc = calculator
        if not clamped:    
            relax(atoms, **kwargs)
        self.atoms = atoms
        self.calc = calculator
        self.clamped = clamped
        self.kwargs = kwargs
        self.atom_energy = atoms.get_potential_energy() / len(atoms)
        formula = atoms.info.get('formula', atoms.get_chemical_formula())
        config_type = atoms.info.get('config_type')
        self.info = f'{formula}_{config_type}' if config_type else formula
        self.symbols = sorted(set(atoms.get_chemical_symbols()))
        self._report_tail = None

    def _report_heading(self) -> list[str]:
        atoms = self.atoms
        actual = atoms.get_chemical_formula(empirical=True)
        material = atoms.info.get('formula') or atoms.info.get('nominal_formula') or actual
        try:
            declared = Formula(str(material), strict=True)
        except ValueError:
            declared = None  # User-supplied formula labels can be free text.
        if declared:
            declared, _ = declared.reduce()
            if len(declared.count()) == 1:
                material = str(declared)

        parts = [str(material)]
        config = atoms.info.get('config_type')
        if config:
            lattice, *details = str(config).split('_')
            if lattice.lower() in SUPPORTED_LATTICE_TYPES:
                config = ' '.join([lattice.upper(), *details])
            parts.append(str(config))
        parts.append(f"{len(atoms)} {'atom' if len(atoms) == 1 else 'atoms'}")
        heading = [' · '.join(parts)]
        if declared != actual:
            heading.append(f"  Actual composition        {atoms.get_chemical_formula()}")
        return heading

    def _write_report(self, lines: list[str]) -> list[str]:
        with open('MaterialProperties.out', 'a', encoding='utf-8') as report:
            # Keep the check and append together when calculators share a file.
            # Closing the descriptor releases the lock on both platforms.
            if os.name == 'nt':
                import msvcrt
                report.seek(0)
                msvcrt.locking(report.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(report, fcntl.LOCK_EX)

            stat = os.fstat(report.fileno())
            identity = (stat.st_dev, stat.st_ino)
            block = [''] if stat.st_size else []
            if self._report_tail != (identity, stat.st_size):
                block.extend(self._report_heading())
                block.append('')
            block.extend(lines)
            report.write('\n'.join(block) + '\n')
            report.flush()
            self._report_tail = (identity, report.tell())
        return lines
    
    def isolate_atom_energy(self) -> list[str]:
        """
        Calculate reference energies of isolated atoms for each element type.

        Evaluate one atom per element in a periodic cubic cell of side 20 Å.
        Append the structures and energies to the XYZ and text reports.

        Returns
        -------
        list[str]
            Report lines with isolated-atom reference energies in eV.
        """
        output = ["  Isolated atom energies (eV)"]
        for symbol in self.symbols:
            atoms = Atoms([symbol], positions=[(0, 0, 0)], cell=[20, 20, 20], pbc=True)
            atoms.calc = self.calc
            iso_atom_energy = atoms.get_potential_energy()
            output.append(f"    {symbol:<2}  {iso_atom_energy:.4f}")
            dump_xyz('MaterialProperties.xyz', atoms)
        return self._write_report(output)
    
    def lattice_constant(self) -> list[str]:
        """
        Report the reference cell geometry and potential energy per atom.

        Append the reference structure and values to the XYZ and text reports.

        Returns
        -------
        list[str]
            Formatted cell lengths (Å), angles (degrees), length ratios,
            volumes (Å³ and Å³/atom), and energy (eV/atom).
        """
        atoms = self.atoms
        atom_energy = self.atom_energy
        a, b, c, alpha, beta, gamma = atoms.cell.cellpar()
        V = atoms.get_volume()               
        N = len(atoms)
        b_over_a = b / a if a > 1e-12 else float('nan')
        c_over_a = c / a if a > 1e-12 else float('nan')
        a_mean = (a + b + c) / 3.0
        output = [
            f"  Cell lengths (Å)        a = {a:.4f}    b = {b:.4f}    c = {c:.4f}    mean = {a_mean:.4f}",
            f"  Cell angles (°)         α = {alpha:.2f}    β = {beta:.2f}    γ = {gamma:.2f}",
            f"  Cell ratios             b/a = {b_over_a:.6f}    c/a = {c_over_a:.6f}",
            f"  Volume                  {V:.3f} Å³    {V/N:.3f} Å³/atom",
            f"  Energy per atom         {atom_energy:.4f} eV/atom",
        ]
        dump_xyz('MaterialProperties.xyz', atoms)
        return self._write_report(output)
    
    def elastic_constant(self, epsilon: float = 1e-3) -> dict:
        """
        Compute elastic stiffness using strained structures and calorine.

        The strain calculations use calorine's default relaxation settings.
        Append the reference structure and selected stiffness components to the
        XYZ and text reports.

        Parameters
        ----------
        epsilon : float, optional
            Dimensionless strain amplitude (default 1e-3).

        Returns
        dict
            ``Cij`` is the 6-by-6 stiffness tensor in GPa, in Voigt order
            (xx, yy, zz, yz, xz, xy). ``output`` contains the text report lines.
        """
        atoms = self.atoms.copy()
        atoms.calc = self.calc
        Cij = get_elastic_stiffness_tensor(atoms, epsilon=epsilon)
        
        output = [
            "  Elastic constants (GPa)",
            f"    C11 = {Cij[0][0]:7.2f}    C12 = {Cij[0][1]:7.2f}    C13 = {Cij[0][2]:7.2f}",
            f"    C33 = {Cij[2][2]:7.2f}    C44 = {Cij[3][3]:7.2f}    C66 = {Cij[5][5]:7.2f}",
        ]
        dump_xyz('MaterialProperties.xyz', atoms)
        return {
            'output': self._write_report(output),
            'Cij': Cij
        }
    
    def eos_curve(self) -> str:
        """
        Sample energy versus volume by scaling the reference structure.

        Scale the cell and atomic positions uniformly from 0.90 to 1.19 in
        steps of 0.01, and evaluate the energy at each geometry. Append each
        configuration to ``MaterialProperties.xyz`` and write the sampled
        volume (Å³/atom) and energy (eV/atom) to
        ``eos_curve_out/{info}_eos_curve.out``.

        Returns
        -------
        str
            Path to ``eos_curve_png/{info}_eos_curve.png``.
        """
        atoms = self.atoms.copy()
        atoms.calc = self.calc
        os.makedirs('eos_curve_out', exist_ok=True)
        os.makedirs('eos_curve_png', exist_ok=True)
        volumes, energies = [], []
        origin_cell = atoms.cell.copy()
        for scale in np.arange(0.9, 1.20, 0.01):
            atoms.set_cell(scale * origin_cell, scale_atoms = True)
            volumes.append(atoms.get_volume() / len(atoms))
            energies.append(atoms.get_potential_energy() / len(atoms))
            dump_xyz('MaterialProperties.xyz', atoms)
        fig, ax = plt.subplots()
        plt.subplots_adjust(left=0.15, right=0.95, top=0.95, bottom=0.15)
        font_size = 12
        ax.plot(volumes, energies, '-o')
        ax.set_xlabel('Volume(A$^3$/atom)', fontsize=font_size)
        ax.set_ylabel('Energy (eV/atom)', fontsize=font_size)
        ax.set_title(f'{self.info} EOS Curve', fontsize=font_size)
        fig_path = os.path.join('eos_curve_png',f'{self.info}_eos_curve.png')
        fig.savefig(fig_path)
        plt.close(fig)
        with open(os.path.join('eos_curve_out',f'{self.info}_eos_curve.out'), 'w') as f:
            f.write("Volume(A^3/atom)   Energy(eV/atom)\n")
            for volume, energy in zip(volumes, energies):
                f.write(f"{volume:.2f}   {energy:.4f}\n")
        return fig_path
    
    def dimer_curve(self, distances: np.ndarray = np.arange(1.2, 2.8, 0.1)) -> list[str]:
        """
        Sample dimer energies for each unique pair of elements, including self-pairs.

        Append the configurations to ``MaterialProperties.xyz`` and write each
        pair's data to ``dimer_curve_out/{s1}_{s2}_dimer.out``. The numerical
        energies in these files are per atom (eV/atom), although the header says
        ``Energy(eV)``.

        Parameters
        ----------
        distances : array-like, optional
            A sequence of interatomic distances (in Å) at which to evaluate the dimer energy
            (default: np.arange(1.2, 2.8, 0.1)).
        Returns
        -------
        list[str]
            Paths to the PNG figures in ``dimer_curve_png``.
        """
        fig_paths = []
        os.makedirs('dimer_curve_out', exist_ok=True)
        os.makedirs('dimer_curve_png', exist_ok=True)

        for s1, s2 in combinations_with_replacement(self.symbols, 2):
            energies = []

            for d in distances:
                atoms = Atoms(symbols=[s1, s2], positions=[[0, 0, 0], [d, 0, 0]],
                              pbc = [True, True, True], cell= [[20,0,0],[0,30,0],[0,0,40]])
                atoms.calc = self.calc
                energy = atoms.get_potential_energy() / len(atoms)
                energies.append(energy)
                dump_xyz("MaterialProperties.xyz", atoms)

            plt.rcParams.update({'font.size': 12}) 
            fig, ax = plt.subplots()
            plt.subplots_adjust(left=0.15, right=0.95, top=0.95, bottom=0.15)
            ax.plot(distances, energies, "-o")
            ax.set_xlabel("Distance (Å)")
            ax.set_ylabel("Energy (eV/atom)")
            ax.set_title(f"{s1}-{s2} Dimer")
            fig_path = os.path.join('dimer_curve_png', f'{s1}_{s2}_dimer.png')
            fig.savefig(fig_path)
            plt.close(fig)
            fig_paths.append(fig_path)
            out_path = os.path.join('dimer_curve_out', f'{s1}_{s2}_dimer.out')
            with open(out_path, "w") as f:
                f.write("Distance(A)   Energy(eV)\n")
                for distance, energy in zip(distances, energies):
                    f.write(f"{distance:.2f}   {energy:.4f}\n")
        return fig_paths

    def phonon_dispersion(self, special_points: dict = None, labels_path: list = None) -> str:
        """
        Plot phonon dispersion from finite-displacement forces using Phonopy.

        The input structure sets the calculation cell, so supply a supercell
        appropriate for the potential and material.

        Parameters
        ----------
        special_points : dict[str, tuple[float, float, float]] | None
            Labels and points in fractional reciprocal coordinates. If None,
            use the special points of the detected Bravais lattice.
        labels_path : list[list[str]] | None
            Connected paths as lists of labels, for example
            ``[['N', 'G', 'H', 'P', 'G']]`` for bcc. If None, use the ASE band path.

        Returns
        -------
        str
            Path to ``phonon/{info}_phono.png``.
        """
        atoms = self.atoms.copy()
        calc = self.calc
        PhonoCalc(atoms, calc).get_band_structure(special_points=special_points, labels_path=labels_path)
        fig_path = plot_band_structure(atoms, self.info)
        return fig_path
             
    def formation_energy_surface(self, hkl: tuple = (1, 0, 0), layers: int = 10, shuffle_symbols: bool = False) -> float:
        """
        Calculate the mean surface formation energy of the two slab faces.

        Relax the periodic bulk reference and a copy with vacuum at fixed
        cells. Divide the energy difference by twice the in-plane area.
        Append both structures to ``MaterialProperties.xyz`` and report the
        result in J/m² in ``MaterialProperties.out``.

        Parameters
        ----------
        hkl : tuple[int, int, int], optional
            Miller index of the surface (default: (1, 0, 0)).
            Use three-index ASE notation. For hcp, basal, prismatic,
            first-order pyramidal, and second-order pyramidal examples are
            ``(0, 0, 1)``, ``(1, 0, 0)``, ``(1, 0, 1)``, and ``(1, 1, 2)``.
        layers : int, optional
            Number of equivalent layers for ASE's oriented bulk repeat
            (default: 10, minimum: 1).
        shuffle_symbols : bool, optional
            If True, randomly assign the existing symbols to sites before
            copying the bulk to the slab. The same assignment is used in both.

        Returns
        -------
        float
            Surface formation energy in meV/Å².
        """
        if layers < 1:
            raise ValueError('layers must be positive')
        divisor = gcd(*hkl)
        indices = tuple(index // divisor for index in hkl) if divisor > 1 else hkl

        atoms = self.atoms
        bulk = surface(atoms, indices, layers=max(layers, 2))
        # Matching sites in adjacent repeats give the full stacking translation.
        # Reduce its lateral shift by whole in-plane vectors for an equivalent cell.
        normal = layers * (bulk.positions[len(atoms)] - bulk.positions[0])
        normal -= round(normal[1] / bulk.cell[1, 1]) * bulk.cell[1]
        normal -= round(normal[0] / bulk.cell[0, 0]) * bulk.cell[0]
        if layers == 1:
            bulk = bulk[:len(atoms)]
        bulk.cell[2] = normal
        bulk.pbc = True

        if shuffle_symbols:
            Morph(bulk).shuffle_symbols()
        relax_kwargs = {**self.kwargs, 'constant_cell': True}
        bulk.calc = self.calc
        relax(bulk, **relax_kwargs)

        slab = bulk.copy()
        slab.pbc = [True, True, False]
        slab.cell[2, :2] = 0.0
        slab.center(vacuum=10, axis=2)
        slab.calc = self.calc
        relax(slab, **relax_kwargs)
        box = slab.get_cell()
        S = np.linalg.norm(np.cross(box[0], box[1]))
        bulk_energy = bulk.get_potential_energy()
        slab_energy = slab.get_potential_energy()
        formation_energy = (slab_energy - bulk_energy) / S / 2

        plane = ' '.join(map(str, hkl))
        dump_xyz('MaterialProperties.xyz', bulk)
        dump_xyz('MaterialProperties.xyz', slab)
        self._write_report([f"  Surface energy ({plane})    {formation_energy / J / 1e-20:.4f} J/m²"])
        return formation_energy * 1000
    
    def _formation_energy_defect(self, atoms: Atoms) -> float:
        atoms.calc = self.calc
        relax(atoms, **self.kwargs)
        return atoms.get_potential_energy() - self.atom_energy * len(atoms)

    def formation_energy_vacancy(self, index: int = 0) -> float:
        """
        Remove one atom and relax the vacancy structure.

        Subtract the number of remaining atoms times ``self.atom_energy``
        from the defect energy. For alloys this is a composition-averaged
        reference. Append the defect structure and result to the XYZ and text
        reports.

        Parameters
        ----------
        index : int, optional
            Index of the atom to remove for vacancy formation (default: 0).
        Returns
        -------
        float
            mono-vacancy formation energy in eV.
        """
        atoms = self.atoms.copy()
        Morph(atoms).create_vacancy(index = index)
        formation_energy = self._formation_energy_defect(atoms)
        dump_xyz('MaterialProperties.xyz', atoms)
        site = f"{self.atoms[index].symbol}[{index}]"
        self._write_report([f"  Vacancy formation energy    {formation_energy:.4f} eV    {site}"])
        return formation_energy

    def formation_energy_divacancies(self, index0: int = 0, index1: int = 1) -> float:
        """
        Remove two atoms and relax the divacancy structure.

        Use the same per-atom reference as ``formation_energy_vacancy`` and
        append the defect structure and result to the XYZ and text reports.

        Parameters
        ----------
        index0 : int, optional
            First site in the reference structure (default: 0).
        index1 : int, optional
            Second site in the reference structure (default: 1).

        Returns
        -------
        float
            Total divacancy formation energy in eV.
        """
        atoms = self.atoms.copy()
        index0, index1 = sorted((index0, index1))
        first_site = range(len(atoms))[index1]
        Morph(atoms).create_vacancy(index = index1)
        # Map the second deletion back to its site in the original structure.
        second_site = range(len(atoms))[index0]
        if second_site >= first_site:
            second_site += 1
        Morph(atoms).create_vacancy(index = index0)
        formation_energy = self._formation_energy_defect(atoms)
        dump_xyz('MaterialProperties.xyz', atoms)
        sites = f"{self.atoms[second_site].symbol}[{second_site}], {self.atoms[first_site].symbol}[{first_site}]"
        self._write_report([f"  Divacancy formation energy    {formation_energy:.4f} eV    {sites}"])
        return formation_energy

    def migration_energy_vacancy(self, index0: int = 0, index1: int = 1) -> list[float]:
        """
        Calculate a vacancy migration path using climbing-image NEB.

        The endpoint setup assigns the species from ``index0`` to ``index1``.
        Choose same-species sites to retain the expected alloy composition.
        The final endpoint and NEB use the relaxed initial endpoint's cell.
        Append the images to ``MaterialProperties.xyz``, write the energy
        span to ``MaterialProperties.out``, and save a plot under
        ``migration_energy_vacancy/``.

        Parameters
        ----------
        index0 : int, optional
            Index of the atom to be removed for the initial vacancy (default: 0).
        index1 : int, optional
            Index of the neighboring site to which the vacancy migrates (default: 1).

        Returns
        -------
        numpy.ndarray
            Image energies in eV relative to the lowest-energy image.
        """

        os.makedirs('migration_energy_vacancy', exist_ok=True)
        atoms = self.atoms.copy() 
        symbol = atoms[index0].symbol
        atoms[index1].symbol = symbol
        initial = atoms.copy()
        del initial[index0]
        final = atoms.copy()
        del final[index1]

        initial.calc = self.calc
        relax(initial, **self.kwargs)
        cell = initial.get_cell()
        final.set_cell(cell)
        final.calc = self.calc
        relax(final, **self.kwargs, constant_cell=True)

        images = [initial] + [initial.copy() for _ in range(11)] + [final]
        for i in images:
            i.calc = self.calc
        neb = NEB(images, climb=True, allow_shared_calculator=True)
        neb.interpolate()
        try:
            relax(neb, **self.kwargs, constant_cell=True)
        except Exception as exc:
            raise RuntimeError("Failed to relax vacancy migration NEB images.") from exc
        energies = [image.get_potential_energy() for image in images]
        energies = np.array(energies)
        migration_energy = max(energies) - min(energies)
        energies -= min(energies)
        for image in images:
            dump_xyz('MaterialProperties.xyz', image)  

        plt.rcParams.update({'font.size': 12}) 
        fig, ax = plt.subplots()
        plt.subplots_adjust(left=0.15, right=0.95, top=0.95, bottom=0.15)
        ax.plot(np.linspace(0, 1, len(energies)), energies, '-o')
        ax.set_xlabel('Reaction Coordinate')
        ax.set_ylabel('Energy (eV)')
        ax.set_title(f'{self.info} {symbol}-Vacancy Migration Energy')
        fig_path = os.path.join('migration_energy_vacancy', f'{self.info}_{symbol}-vacancy_migration_energy.png')
        fig.savefig(fig_path)   
        plt.close(fig)

        self._write_report([
            f"  Vacancy migration energy    {migration_energy:.4f} eV    {symbol}, sites {index0} → {index1}"
        ])
        
        return energies
    
    def formation_energy_sia(self, vector: tuple = (1, 1, 1), index: int = 0) -> float:
        """
        Form a split self-interstitial and relax the resulting structure.

        Use the same per-atom reference as ``formation_energy_vacancy`` and
        append the defect structure and result to the XYZ and text reports.

        Parameters
        ----------
        vector : tuple[float, float, float], optional
            Cartesian displacement in Å. The existing and added atoms are
            placed at plus and minus this displacement from the selected site
            (default: ``(1, 1, 1)``).
        index : int, optional
            Index of the site that supplies the new atom's species (default: 0).

        Returns
        -------
        float
            Self-interstitial atom formation energy in eV.
        """
        atoms = self.atoms.copy()
        Morph(atoms).create_self_interstitial_atom(vector, index = index)
        formation_energy = self._formation_energy_defect(atoms)
        dump_xyz('MaterialProperties.xyz', atoms)
        vector_label = ' '.join(map(str, vector))
        self._write_report([
            f"  Self-interstitial formation energy    {formation_energy:.4f} eV    "
            f"{self.atoms[index].symbol}[{index}], vector ({vector_label})"
        ])
        return formation_energy
    
class AlloyCalculator(MaterialCalculator):
    """Build an alloy reference structure and evaluate its properties."""

    def __init__(self, 
                 alloy_info: AlloyInfo,
                 calculator: Calculator,
                 supercell: tuple = (3, 3, 3), 
                 clamped: bool = False,
                 **kwargs): 
        """
        Initialize from a composition and lattice description.

        Parameters
        ----------
        alloy_info : AlloyInfo
            Composition, lattice type, and lattice parameters. For a
            multicomponent alloy, site occupations are sampled at construction.
        calculator : Calculator
            ASE calculator for the reference and derived structures.
        supercell : tuple[int, int, int], optional
            Repeat counts along the three cell vectors (default: ``(3, 3, 3)``).
        clamped : bool, optional
            If True, use the generated geometry as the initial reference.
        **kwargs : dict
            Relaxation settings as in ``MaterialCalculator``.
        """
        if not isinstance(alloy_info, AlloyInfo):
            raise TypeError('Input alloy_info must be an AlloyInfo object'
                            f', not type {type(alloy_info)}.')
        
        self.alloy_info = alloy_info
        self.supercell = supercell
        atoms = alloy_info.create_bulk_atoms(supercell = supercell)
        super().__init__(atoms, calculator, clamped, **kwargs)

    def formation_energy_interstitial(self, symbol: str, interstitial_type: str, num: int = 1, chemical_potential: float = None) -> float:
        """
        Add interstitial atoms at sampled sites and relax the structure.

        Subtract the perfect supercell energy and the added atoms' chemical
        potential from the defect energy. Append the relaxed structure and
        formation energy to the XYZ and text reports.

        Parameters
        ----------
        symbol : str
            Element symbol of the added atoms.
        interstitial_type : {'oct', 'tet'}
            Octahedral or tetrahedral sites for the reference lattice.
        num : int, optional
            Number of distinct sites sampled without replacement (default: 1).
        chemical_potential : float or None, optional
            Chemical potential of the added species in eV/atom. Required for
            alloys and foreign species. A same-species interstitial in a pure
            host uses the reference energy per atom when this is None.

        Returns
        -------
        float
            Total formation energy in eV for all added atoms.
        """
        if chemical_potential is None:
            if len(self.symbols) == 1 and self.symbols[0] == symbol:
                chemical_potential = self.atom_energy
            else:
                raise ValueError('chemical_potential should be provided for interstitial atoms '
                                 'that are not self-interstitials in a pure element.')

        atoms = self.atoms.copy()
        cell = atoms.get_cell()
        interstitial_sites = self.alloy_info.get_interstitial_sites(self.supercell, interstitial_type)
        indices = np.random.choice(len(interstitial_sites), num, replace = False)
        for index in indices:
            scaled_position = interstitial_sites[index]
            atoms.append(Atom(symbol = symbol, position = np.dot(scaled_position, cell)))
        atoms.wrap()
        atoms.calc = self.calc
        relax(atoms, **self.kwargs)
        reference_energy = self.atom_energy * len(self.atoms)
        defect_energy = atoms.get_potential_energy()
        formation_energy = defect_energy - reference_energy - num * chemical_potential
        dump_xyz('MaterialProperties.xyz', atoms)
        self._write_report([
            f"  Interstitial formation energy    {formation_energy:.4f} eV    "
            f"{symbol}, site {interstitial_type}, count {num}"
        ])
        return formation_energy
    
    def stacking_fault(self, a: tuple, b: tuple, miller: tuple, distance: float) -> np.ndarray:
        '''
        Sample the stacking-fault energy along an in-plane displacement.

        Append the relaxed configurations to ``MaterialProperties.xyz``, write
        the peak energy in meV/Å² to ``MaterialProperties.out``, and save a plot
        in the working directory.

        Parameters
        ----------
        a, b : tuple
            In-plane vectors used to construct and orient the slab. The shift
            is applied along the oriented first vector.
        miller : tuple
            Plane indices used as a label in the report and plot filename.
        distance : float
            Scale factor for the total displacement. The scan uses
            ``distance * numpy.linalg.norm(a)`` as its endpoint.

        Returns
        -------
        numpy.ndarray
            Eleven energies in eV/Å² relative to the unshifted slab, normalized
            by twice the in-plane cell area.

        Notes
        -----
        Example cut vectors and plane labels:

        ---------------------------------------------------------------------------------------------------
        For FCC-Al                  |   For BCC-Nb
        surf. I        surf. II     |   surf. I              surf. II            surf. III
        (-1, 1,  0)    (-1, 1,  0)  |   (-1, 1, -2)          ( 1,-1,  0)         ( 1, -4/5, 1/5)
        ( 1, 1, -2)    ( 1, 1,  0)  |   (-1, 1,  1) <111>    ( 1, 1, -1) <111>   ( 1,  1,    -1)  <111>
        ( 1, 1,  1)    ( 0, 0,  1)  |   ( 1, 1,  0) {110}    ( 1, 1,  2) {112}   ( 1,  2,     3)  {123}
                                    
        ---------------------------------------------------------------------------------------------------
        For HCP-Ti 
        for basal {0001} Normal--[0001]          for prism {10-10} Normal--[10-10]              
        uvws =  [[-2,1,1,0],  [[-1, 0,0]          uvws =  [[-1,2,-1, 0],    [[0,1,0] 
                 [0,-1,1,0],   [-1,-2,0]                   [0, 0, 0, 1],     [0,0,1] 
                 [0, 0,0,1]]   [ 0, 0,1]]                  [1, 0,-1, 0]]     [2,1,0]] 
             
        ---------------------------------------------------------------------------------------------------                                                       
        for Pyramidal I narrow  {10-11} Normal: None    for Pyramidal I wide {10-11} Normal: None   
        uvws = [[-1, 2,-1, 0],  [0,  1,0]               uvws = [[-1,-1,  2, 3],     [[-1,-1,1]      
                [-1, 0, 1, 2],  [-2,-1,2]                       [-1, 0,  1, 2],      [-2,-1,2]      
                 {1,  0,-1, 1}]                                  {1,  0, -1, 1}]                 
                                                                                                                                                         
        for Pyramidal II {11-22} Normal       
        uvws =  [[-1,-1, 2,3],     [[-1,-1,1]
                [-1, 1, 0,0],      [-1, 1,0]
                {1,1,-2,  2}       [N,  N,N]]                                                                         
        ---------------------------------------------------------------------------------------------------
        Hexagonal Miller direction indices to Miller-Bravais indices and back:
        [-1,-1,2,3] = [-1,-1,1]
        [-1, 1,0,0] = [-1, 1,0]
        ---------------------------------------------------------------------------------------------------
        ''' 
        atoms = self.atoms.copy()
        atoms.calc = self.calc

        slab = cut(atoms, a, b, clength=None, origo=(0,0,0), nlayers = 18, extend=1.0, tolerance=0.01, maxatoms=None)
        rotate(slab, a, (1,0,0), b, (0,1,0), center=(0,0,0))
        slab.calc = self.calc
        relax(slab, constant_cell=True, **self.kwargs)
        slab.center(axis=2)
        box = slab.get_cell()
        S = np.linalg.norm(np.cross(box[0], box[1])) * 2

        shift_distance = np.linalg.norm(np.array(a)) * distance
        shift_indices = [atom.index for atom in slab if atom.position[2] > 1/2 * slab.cell[2][2]]
        slide_steps = shift_distance / 10
        
        energies = []
        for i in range(11):
            slab_shift = slab.copy()
            slab_shift.positions[shift_indices] += [slide_steps * i, 0, 0]
            slab_shift.set_constraint(
                FixedLine(indices=range(len(slab_shift)), direction=(0, 0, 1))
            )
            slab_shift.calc = self.calc
            relax(slab_shift, constant_cell=True, **self.kwargs)
            defects_energy = slab_shift.get_potential_energy() / S
            energies.append(defects_energy)
            dump_xyz('MaterialProperties.xyz', slab_shift)

        energies = np.array(energies)
        energies -= energies[0]
        miller_str = '-'.join(map(str, miller))
        plane = ' '.join(map(str, miller))
        self._write_report([f"  Peak stacking fault energy ({plane})    {max(energies) * 1000:.4f} meV/Å²"])

        plt.plot(np.linspace(0, 1, len(energies)), energies, marker='o', label=f'{self.info}')  
        plt.legend()
        plt.savefig(f'{self.info}_{miller_str}_stacking_fault.png')
        plt.close()
        return energies
    
    def _bcc_metal_screw_move(self, final_model: str, energy_divisor: float = 1.0, image_count: int = 15) -> np.ndarray:
        initial = self.alloy_info.create_screw_atoms(model = 'initial')
        final = self.alloy_info.create_screw_atoms(model = final_model)
        final.set_chemical_symbols(initial.get_chemical_symbols())

        initial.calc = self.calc
        relax(initial, constant_cell=True, **self.kwargs)
        final.calc = self.calc
        relax(final, constant_cell=True, **self.kwargs)

        images = [initial] + [initial.copy() for _ in range(image_count)] + [final]
        for image in images:
            image.calc = self.calc
        neb = NEB(images, climb=True, allow_shared_calculator=True)
        neb.interpolate()
        try:
            relax(neb, constant_cell=True, minimizer='fire', fmax=0.02,
                  steps=500, logfile='-')
        except Exception as exc:
            raise RuntimeError(f'Failed to relax {final_model} screw NEB images.') from exc

        energies = np.array([image.get_potential_energy() for image in images])
        energies = (energies - energies[0]) / energy_divisor
        migration_energy = max(energies)
        for image in images:
            dump_xyz('MaterialProperties.xyz', image)  

        coords = np.linspace(0, 1, len(energies))
        model_label = final_model.replace('_', ' ')
        self._write_report([f"  Screw migration energy ({model_label})    {migration_energy:.4f} eV"])

        plt.plot(coords, energies, marker='o', label=f'{self.info}_{final_model}')
        plt.legend()
        plt.savefig(f'{self.info}_{final_model}_screw_migration.png')
        plt.close()
        return energies
    
    def bcc_metal_screw_dipole_move(self, image_count: int = 15) -> np.ndarray:
        """
        Evaluate a BCC screw-dislocation dipole's migration path using NEB.

        Append the images and barrier to the XYZ and text reports and save a
        plot in the current directory.

        Parameters
        ----------
        image_count : int, optional
            Number of intermediate images between the two endpoints.

        Returns
        -------
        numpy.ndarray
            Image energies relative to the initial image in eV per dislocation.
        """
        return self._bcc_metal_screw_move('dipole_move', energy_divisor=2.0, image_count=image_count)
    
    def bcc_metal_screw_one_move(self, image_count: int = 15) -> np.ndarray:
        """
        Evaluate the path for moving one BCC screw dislocation using NEB.

        Append the images and barrier to the XYZ and text reports and save a
        plot in the current directory.

        Parameters
        ----------
        image_count : int, optional
            Number of intermediate images between the two endpoints.

        Returns
        -------
        numpy.ndarray
            Image energies relative to the initial image in eV.
        """
        return self._bcc_metal_screw_move('one_move', image_count=image_count)

    
