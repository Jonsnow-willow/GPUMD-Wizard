from wizard.structure.atoms import AlloyInfo
from calorine.tools import relax_structure
import itertools

class Generator:
    """Enumerate elemental and binary compositions on selected lattices.

    Parameters
    ----------
    elements : sequence of str
        Target elements used for unary structures and binary pairs.
    symbols : sequence of str, optional
        Additional elements to pair with each target element.
    lattice_types : sequence of str
        Lattice prototypes for each composition. Use lowercase names.
    adjust_ratios : int, optional
        For a value `n`, generate binary ratios `i:(n-i)` for
        `i` from 1 to `n-1`. The default generates equal-ratio binaries.
    """

    def __init__(self, elements = [], symbols= None, lattice_types = ['bcc', 'fcc', 'hcp'], adjust_ratios = None):
        self.alloy_infos = []        
        combinations = list(itertools.combinations(elements, 2))
        if symbols is not None:
            symbols = list(set(symbols) - set(elements))
            if symbols:
                combinations += [(a, b) for a in symbols for b in elements]
        formulas = []
        if adjust_ratios is not None:
            ratio = int(adjust_ratios)
            for a, b in combinations:
                for i in range(1, ratio):
                    formulas.append(f"{a}{i}{b}{ratio-i}")
        else:
            formulas = [''.join(combination) for combination in combinations]
        for element in elements:
            formulas.append(element)

        for formula in formulas:
            for lattice_type in lattice_types:
                if lattice_type == 'hcp':
                    self.alloy_infos.append(AlloyInfo(formula, lattice_type, 3.5, 4.5))
                else:
                    self.alloy_infos.append(AlloyInfo(formula, lattice_type, 3.5))

    def __str__(self):
        for alloy_info in self.alloy_infos:
            print(alloy_info)
        return ''

    def get_alloy_infos(self):
        """Return the stored list of `AlloyInfo` objects."""
        return self.alloy_infos
    
    def get_bulk_structures(self, calc = None, supercell = {'bcc': (3,3,3), 'fcc': (3,3,3), 'hcp': (3,3,3)}):
        """Build a list of new periodic ASE structures.

        `supercell` maps each requested lattice type to its three repeat
        counts. If `calc` is supplied, attach that ASE calculator to each
        structure and relax it with Calorine before returning the list.
        """
        frames = []
        for alloy_info in self.alloy_infos:
            atoms = alloy_info.create_bulk_atoms(supercell[alloy_info.lattice_type])
            if calc is not None:
                atoms.calc = calc
                relax_structure(atoms)
            frames.append(atoms)
        return frames
       
        
                
            


        
            

        
        




