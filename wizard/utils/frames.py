from wizard.utils.io import dump_xyz
from wizard.structure.atoms import Morph
from calorine.tools import relax_structure
import numpy as np 
import random 
import re

class MultiMol(): 
    """Select, transform, and write a sequence of ASE ``Atoms`` frames.

    The supplied frames are stored by reference. Selectors return lists of the
    selected frames, and structure generation methods return new copies. The
    calculator-based selectors attach calculators to the frames they evaluate.
    Random operations use Python's ``random`` or NumPy's ``random`` module.
    """
    
    def __init__(self, frames):         
        """Store the sequence of ASE ``Atoms`` to process."""
        self.frames = frames

    def select_by_size(self, num):
        """Return frames containing exactly ``num`` atoms."""
        select_set = []
        for atoms in self.frames:
            if len(atoms) == num:
                select_set.append(atoms)
        return select_set
    
    def select_by_symbols(self, *symbols):
        """Return frames whose elements all belong to ``symbols``."""
        select_set = []
        for atoms in self.frames:
            chemical_symbols = atoms.get_chemical_symbols()
            if any(chemical_symbol not in symbols for chemical_symbol in chemical_symbols):
                continue
            else:
                select_set.append(atoms)
        return select_set
    
    def select_by_num_of_symbols(self, num):
        """Return frames containing exactly ``num`` distinct elements."""
        select_set = []
        for atoms in self.frames:
            s = atoms.get_chemical_symbols()
            unique_elements = set(s)
            if len(unique_elements) == num:
                select_set.append(atoms)
        return select_set

    def select_by_formulars(self, *formulars):
        """Match frames to the element sets in ``formulars``, ignoring counts."""
        select_set = []
        symbols_lists = []
        for formula in formulars:
            symbols_lists.append(re.findall('([A-Z][a-z]*)', formula))
        for atoms in self.frames:
            symbols = atoms.get_chemical_symbols()
            for symbols_list in symbols_lists:
                if set(symbols) == set(symbols_list):
                    select_set.append(atoms)
                    break
        return select_set
    
    def select_by_config_type(self, config_type):
        """Return frames with the specified ``atoms.info['config_type']`` label."""
        select_set = []
        for atoms in self.frames:
            if atoms.info['config_type'] == config_type:
                select_set.append(atoms)
        return select_set
    
    def select_by_1th_distance(self, min = 3.5, max = 100):
        """Select frames whose smallest nonzero pair distance is within the bounds.

        Distances use the minimum-image convention. ``min`` and ``max`` are
        exclusive bounds in Å. Frames without a nonzero pair distance are skipped.
        """
        select_set = []
        for atoms in self.frames:
            distances = atoms.get_all_distances(mic=True)
            non_zero_distances = distances[distances > 0]
            if non_zero_distances.size == 0:
                continue
            min_distance = np.min(non_zero_distances)
            if min_distance > min and min_distance < max:
                select_set.append(atoms)
        return select_set
    
    def select_by_force(self, force_min, force_max):
        """Select frames with all force components within exclusive bounds in eV/Å.

        Forces are read from ``atoms.info['forces']``.
        """
        select_set = []
        for atoms in self.frames:
            f = np.concatenate(atoms.info['forces'])
            if np.all((f > force_min) & (f < force_max)):
                select_set.append(atoms)
        return select_set
    
    def select_random(self, num):
        """Sample ``num`` frames without replacement using Python's ``random``."""
        select_set = []
        select_set = random.sample(self.frames, num)
        return select_set
    
    def select_by_force_error(self, calc, error_min = 0, error_max = 100):
        """Select frames with any absolute force-component error within bounds.

        ``calc`` predicts the forces and ``atoms.info['forces']`` supplies the
        reference. The error bounds are exclusive and expressed in eV/Å.
        """
        select_set = []
        for atoms in self.frames:
            atoms.calc = calc
            f_1 = np.concatenate(atoms.get_forces())
            f_2 = np.concatenate(atoms.info['forces'])
            diff = abs(f_1 - f_2)
            if np.any((diff > error_min) & (diff < error_max)):
                select_set.append(atoms)
        return select_set
    
    def select_by_coherent_energy(self, calc, coh = {}, e_min = 0, emax = 10000):
        """Filter multielement frames by total energy relative to elemental references.

        Evaluate total energy with ``calc`` and subtract ``coh[symbol]`` in eV
        for each atom. ``e_min`` and ``emax`` are exclusive bounds in eV per frame.
        """
        select_set = []
        for atoms in self.frames:
            if len(set(atoms.symbols)) == 1:
                continue
            atoms.calc = calc
            energy = atoms.get_potential_energy()
            for atom in atoms:
                energy -= coh[atom.symbol]
            if energy > e_min and energy < emax:
                select_set.append(atoms)
        return select_set
       
    def active_learning(self, calcs, error_min = 0, error_max = 100, n = 1000000):
        """Select up to ``n`` frames based on disagreement between calculators.

        For each frame, compute the standard deviation of each force component
        across ``calcs``. Compare the largest per-atom norm of those deviations
        with the exclusive bounds in eV/Å. If more than ``n`` frames qualify,
        sample ``n`` of them without replacement.
        """
        Train_set = []
        for atoms in self.frames:
            forces = []
            for calc in calcs:
                atoms.calc = calc
                forces.append(atoms.get_forces())
            forces = np.std(forces, axis=0)
            forces = np.linalg.norm(forces, axis=1)
            delta = np.max(forces)
            if delta > error_min and delta < error_max:
                Train_set.append(atoms)
                
        if len(Train_set) > n:
            Train_set = random.sample(Train_set, n)
        return Train_set

    def calculate_forces_for_symbol(self, calc, symbol):
        """Return reference and predicted force vectors in eV/Å for an element.

        The first slice contains reference forces from ``atoms.info['forces']``.
        The second contains corresponding predictions. This method attaches
        ``calc`` to the frames in place.
        """
        ref_force = []
        model_force = []
        for atoms in self.frames:
            atoms.calc = calc
            for atom in atoms:
                if atom.symbol == symbol:
                    ref_force.append(atoms.info['forces'][atom.index])
                    model_force.append(atoms.get_forces()[atom.index])
        return np.array([ref_force, model_force])
    
    def calc(self, calc):
        """Return frame copies evaluated with an ASE calculator.

        ``calc`` must provide energy, forces, and stress. The copies store
        total ``energy`` in eV, ``forces`` in eV/Å, and ASE Voigt ``stress``
        in eV/Å³ in ``atoms.info``.
        """
        frames = []
        for atoms in self.frames:
            atoms_copy = atoms.copy()
            atoms_copy.calc = calc
            atoms_copy.info['energy'] = atoms_copy.get_potential_energy()
            atoms_copy.info['forces'] = atoms_copy.get_forces()
            atoms_copy.info['stress'] = atoms_copy.get_stress()
            frames.append(atoms_copy)
        return frames

    def deform(self, scale = np.arange(0.95, 1.06, 0.05)):
        """Return a copy of each frame for each dimensionless cell scale factor.

        The cell and Cartesian atomic positions scale together.
        """
        frames = []
        for atoms in self.frames:
            for s in scale:
                atoms_copy = atoms.copy()
                atoms_copy.set_cell(atoms.get_cell() * s, scale_atoms=True)
                frames.append(atoms_copy)
        return frames
    
    def random_strain(self, ratio = 0.04):
        """Return one randomly strained copy per frame.

        Each deformation-matrix component is perturbed from the identity by
        a uniform random value between ``-ratio`` and ``ratio``. The ratio is
        dimensionless. Positions follow the cell deformation.
        """
        frames = []
        for atoms in self.frames:
            atoms_copy = atoms.copy()
            strain_matrix = np.eye(3) + 2 * ratio * (np.random.random((3,3)) - 0.5)
            new_cell = np.dot(atoms.get_cell(), strain_matrix)
            atoms_copy.set_cell(new_cell, scale_atoms=True)
            frames.append(atoms_copy)
        return frames
    
    def random_displacement(self, max_displacement = 0.4):
        """Return one position-perturbed copy per frame.

        Each Cartesian component receives an independent uniform displacement
        in the range from ``-max_displacement`` to ``max_displacement`` in Å.
        """
        frames = []
        for atoms in self.frames:
            atoms_copy = atoms.copy()
            atoms_copy.positions += np.random.uniform(-max_displacement, max_displacement, atoms_copy.positions.shape)
            frames.append(atoms_copy)
        return frames
    
    def get_vacancies(self, calc = None, num = [1,3,6]):
        """Return a vacancy-containing copy for each frame and count in ``num``.

        Sites are chosen at random without replacement. Pass an ASE calculator
        as ``calc`` to relax each generated configuration with calorine.
        """
        frames = []
        for atoms in self.frames:
            for n in num:
                atoms_copy = atoms.copy()
                Morph(atoms_copy).create_vacancies(n)
                if calc is not None:
                    atoms_copy.calc = calc
                    relax_structure(atoms_copy)
                frames.append(atoms_copy)
        return frames
    
    def get_sias(self, calc = None, vectors = [(1,1,1),(1,0,0),(1,1,0)]):
        """Return a self-interstitial configuration for each frame and vector.

        Each copy starts from a randomly selected atom site. The original and
        inserted atoms are displaced to opposite sides of that site by the
        given Cartesian vector in Å. Pass ``calc`` to relax the generated
        configurations with calorine at ``fmax=0.05`` eV/Å.
        """
        frames = []
        for atoms in self.frames:
            for v in vectors:
                atoms_copy = atoms.copy()
                i = random.randint(0, len(atoms_copy) - 1)
                Morph(atoms_copy).create_self_interstitial_atom(vector=v, index=i)
                if calc is not None:
                    atoms_copy.calc = calc
                    relax_structure(atoms_copy, fmax=0.05)
                frames.append(atoms_copy)
        return frames

    def subtract_isolated_atom_energy(self, isolated_atom_energy = {}):
        """Subtract the per-element isolated-atom energies in eV in place.

        The result replaces the total energy stored in ``atoms.info['energy']``
        for each frame.
        """
        for atoms in self.frames:
            for atom in atoms:
                atoms.info['energy'] -= isolated_atom_energy[atom.symbol]

    def shuffle_symbols(self):
        """Shuffle chemical symbols within each frame in place."""
        for atoms in self.frames:
            s = atoms.get_chemical_symbols()
            random.shuffle(s)
            atoms.set_chemical_symbols(s)

    def dump(self, filename):
        """Append all frames to ``filename`` in extended XYZ format."""
        for atoms in self.frames:
            dump_xyz(filename, atoms)
