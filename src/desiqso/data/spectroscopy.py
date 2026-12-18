"""
This module contains utility functions to handle and process atomic spectroscopy data.
"""

# Packages import
from __future__ import annotations
import astropy.units as u
from dataclasses import dataclass
from enum import StrEnum
import numpy as np
from pathlib import Path
import re
from typing import Iterable, Iterator, Sequence, overload

# Local imports
from src.desiqso.config import (ATOMIC_DATA_TABLE_FILE, LINE_LIST_FILE,)

# Function to load the atomic data from the "atom.dat" file and store it in a dictionary
def load_atom() -> dict[str, dict[str, list]]:
    """
    This function loads the atomic spectroscopy data from the `ATOMIC_DATA_TABLE_FILE` file and stores it in a dictionary for easy access. The dictionary is structured as follows:
     {
        "species_1": {
            "l": [list of wavelengths for species_1],
            "f": [list of oscillator strengths for species_1],
            "g": [list of gamma values for species_1],
            "m": mass of species_1 (if available)
        },
        "species_2": {
            ...
        },
        ...
     }
    """

    # Initializing dictionary
    atom : dict[str, dict[str, list]] = {}

    # Read the "atom" data file line by line and put it into a dictionary
    with open(ATOMIC_DATA_TABLE_FILE, "r") as file:
        for line in file:
            
            # Avoiding commented lines
            if line[0] != "!" and line[0] != "#":
                line = line.strip("\n")
                line = re.split(r"[\s]+", line.strip())
                species = line[0]
                l0 = float(line[1])
                f  = float(line[2])
                g  = float(line[3])
                
                # Retrieving line element
                element = species[0]+species[1:].replace("I","").replace("V","")

                # Retrieving the mass of the species, if available
                m = .0
                if len(line) >= 5:
                    if line[4].replace(".","").strip().isdigit():
                        m = float(line[4])

                # If the species is not already in the dictionary
                if species not in atom:
                    # Check if other species of the same element is already in the dictionary and has a mass
                    ms = [atom[key]["m"] for key in atom if key[0]+key[1:].replace("I","").replace("V","") == element]
                    if len(ms) >= 1:
                        m = ms[0]
                    # Add the species to the dictionary
                    atom[species] = {"l":[l0], "f":[f], "g":[g], "m":m,}
                # If the species is already in the dictionary, add the new line of the species
                else:
                    atom[species]["l"].append(l0)
                    atom[species]["f"].append(f)
                    atom[species]["g"].append(g)

    # Returning the dictionary
    return atom

# Class to represent a single atomic transition
@dataclass(frozen=True, slots=True)
class Transition:
    """
    Class representing a single atomic transition, including its properties such as wavelength, oscillator strength, gamma value, and mass. 
    
    This class is immutable and uses slots for memory efficiency.
    """

    # Attributes
    trans: str
    ion: str
    l0: float
    f: float
    gam: float
    m: float

    # String representation of the `Transition` object
    def __str__(self):
        return f"<Transition:\t{self.trans}\t{self.ion}\tl0={self.l0:.4f}\tf={self.f:.4f}\tgam={self.gam:.4e}\tm={self.m:.4f}>"

    # Property methods to access the attributes of the `Transition` object
    @property
    def wavelength(self) -> u.Quantity:
        """Returns the wavelength of the transition in Angstroms as an Astropy `Quantity`."""
        return self.l0 * u.angstrom
    @property
    def oscillator_strength(self) -> float:
        """Returns the oscillator strength of the transition."""
        return self.f
    @property
    def gamma(self) -> u.Quantity:
        """Returns the gamma value of the transition in s^-1 as an Astropy `Quantity`."""
        return self.gam * u.s**-1
    @property
    def mass(self) -> u.Quantity:
        """Returns the mass of the transition in atomic mass units."""
        return self.m * u.u

    # Method to calculate the strength of the transition based on its oscillator strength
    def strength(self) -> float:
        """
        Returns a simple strength proxy for the transition: its oscillator strength `f`.
        """
        return self.f

# Class to represent a list of transitions
class LineList(Sequence[Transition]):
    """
    This class represents a list of atomic transitions represented as `Transition` objects, providing methods to filter and sort the transitions based on various criteria. 
    
    It inherits from `Sequence`, allowing it to behave like a standard Python sequence (e.g., supporting indexing and iteration).
    """

    # Initializing the LineList with a list of Transition objects
    def __init__(self, transitions: Iterable[Transition] = ()):
        self._transitions = tuple(transitions)

    # Class method to create a LineList from a file
    @classmethod
    def from_file(cls, filename: str | Path) -> "LineList":
        """"""
        # Making sure the filename is a Path object
        path = Path(filename)
        # If the file does not exist, raise an error
        if not path.exists():
            raise FileNotFoundError(f"The file {path} does not exist.")
        # If the path is not a file, raise an error
        if not path.is_file():
            raise ValueError(f"The path {path} is not a file.")
        
        # Loading the transitions fron the file
        rows = np.genfromtxt(path, comments="#", dtype=None, encoding="utf-8", autostrip=True, invalid_raise=True)
        # If the file is empty, raise an error
        if rows.size == 0:
            raise ValueError(f"The file {path} is empty.")

        rows = np.atleast_1d(rows)
        # Creating a list of Transition objects from the rows
        transitions = []
        for line_number, row in enumerate(rows, start=1):
            if len(row) != 6:
                raise ValueError(f"Line {line_number} in {path} does not have 6 columns.")
            trans, ion, l0, f, gam, m = row
            transitions.append(Transition(trans=trans, ion=ion, l0=float(l0), f=float(f), gam=float(gam), m=float(m)))

        # Returning a new LineList object containing the transitions
        return cls(transitions=transitions)

    # Implementing the abstract methods of the Sequence class
    def __len__(self) -> int:
        return len(self._transitions)
    
    @overload
    def __getitem__(self, index: int) -> Transition: ...
    @overload
    def __getitem__(self, index: slice) -> "LineList": ...
    def __getitem__(self, index: int | slice) -> Transition | "LineList":
        if isinstance(index, slice):
            return LineList(self._transitions[index])
        else:
            return self._transitions[index]
    
    def __iter__(self) -> Iterator[Transition]:
        return iter(self._transitions)
    
    def __add__(self, other: "LineList" | Iterable[Transition]) -> "LineList":
        if isinstance(other, LineList):
            return LineList(self._transitions + other._transitions)
        elif isinstance(other, Iterable):
            return LineList(self._transitions + tuple(other))
        else:
            raise TypeError(f"Unsupported operand type(s) for +: 'LineList' and '{type(other).__name__}'")
    
    def __str__(self) -> str:
        return "\n".join(str(t) for t in self._transitions)

    # Method to filter the LineList by species
    def for_species(self, species: str) -> "LineList":
        """
        Returns a new `LineList` containing only the transitions for the specified species.
        
        Parameters:
            species (str): The species to filter by (e.g., "CIV", "SiIV").
        Returns:
            LineList: A new `LineList` containing only the transitions for the specified species.
        """
        # Return a new LineList containing only the transitions for the specified species
        return LineList(trans for trans in self if trans.ion == species)

    # Method to find transitions around a given wavelength within a specified tolerance
    def around(self, wavelength: float, tolerance: float, *, species: str | None = None) -> "LineList":
        """
        Find lines within an absolute wavelength tolerance, in Angstom.

        Parameters:
            wavelength (float): The central wavelength to search around, in Angstrom.
            tolerance (float): The absolute wavelength tolerance, in Angstrom.
            species (str, optional): If provided, only return lines of this species.
        Returns:
            LineList: A new LineList containing the transitions that match the criteria.
        """
        # Raise an error if the tolerance is negative
        if tolerance <= 0:
            raise ValueError("Tolerance must be non-negative.")
        # Return a new LineList with the transitions that match the criteria
        return LineList(trans for trans in self if (abs(trans.l0 - wavelength) <= tolerance and (species is None or trans.ion == species)))

    # Method to find the strongest transitions based on oscillator strength
    def strongest(self, count: int = 1, *, species: str | None = None, wavelength_range: tuple[float, float] | None = None, descending: bool = True) -> "LineList":
        """
        Returns the strongest transitions based on oscillator strength `f`.

        Parameters:
            count (int): The number of strongest transitions to return.
            species (str, optional): If provided, only consider transitions of this species.
            wavelength_range (tuple[float, float], optional): If provided, only consider transitions within this wavelength range.
            descending (bool, optional): If True, return the strongest transitions first; if False, return the weakest first. Defauls to True.
        Returns:
            LineList: A new `LineList` containing the strongest transitions.
        """

        # Raise an error if the count is not positive
        if count <= 0:
            raise ValueError("Count must be non-negative.")
        # Raise an error if the wavelength range provided is not valid
        if wavelength_range is not None:
            if not isinstance(wavelength_range, tuple) or len(wavelength_range) != 2:
                raise ValueError("wavelength_range must be a tuple of two floats.")
            if not all(isinstance(x, (int, float)) for x in wavelength_range):
                raise ValueError("wavelength_range must contain only numbers.")
            if wavelength_range[0] >= wavelength_range[1]:
                raise ValueError("wavelength_range must be a tuple of two floats where the first is less than the second.")

        # Filter the transitions by species, if provided
        selected = (trans for trans in self if (species is None or trans.ion == species) and (wavelength_range is None or (wavelength_range[0] <= trans.l0 <= wavelength_range[1])))
        # Sort the selected transitions by oscillator strength
        sorted_lines = sorted(selected, key=lambda x: x.f, reverse=descending)
        # Return a new LineList containing the strongest transitions
        return LineList(sorted_lines[:count])

    # Method to sort the LineList by wavelength
    def sorted_by_wavelength(self, *, descending: bool = False) -> "LineList":
        """
        Returns a new `LineList` sorted by wavelength.

        Parameters:
            descending (bool, optional): If True, sort in descending order; if False, sort in ascending order. Defaults to False.
        Returns:
            LineList: A new `LineList` sorted by wavelength.
        """
        return LineList(sorted(self, key=lambda x: x.l0, reverse=descending))

    # Method to convert the LineList to a structured NumPy array
    def to_array(self) -> np.ndarray:
        """
        Convert the `LineList` to a structured NumPy array with appropriately sized strings.
        """
        # Determine the maximum string lengths for 'trans' and 'ion' fields to create a structured array
        dtype = np.dtype([
            ("trans", f"U{max((len(t.trans) for t in self), default=1)}"),
            ("ion", f"U{max((len(t.ion) for t in self), default=1)}"),
            ("l0", "f8"), ("f", "f8"), ("gam", "f8"), ("mass", "f8"),
        ])
        # Create a structured array and populate it with the transition data
        out = np.empty(len(self), dtype=dtype)
        for i, t in enumerate(self):
            out[i] = (t.trans, t.ion, t.l0, t.f, t.gam, t.m)
        # Return the structured array
        return out

    # Method to create an array of the wavelengths of the transitions in the LineList
    def wavelengths(self) -> np.ndarray:
        """
        Returns an array of the wavelengths of the transitions in the `LineList`.
        """
        return np.array([trans.l0 for trans in self])

    # Method to create an array of the oscillator strengths of the transitions in the LineList
    def oscillator_strengths(self) -> np.ndarray:
        """
        Returns an array of the oscillator strengths of the transitions in the `LineList`.
        """
        return np.array([trans.f for trans in self])

    # Method to create an array of the gamma values of the transitions in the LineList
    def gammas(self) -> np.ndarray:
        """
        Returns an array of the gamma values of the transitions in the `LineList`.
        """
        return np.array([trans.gam for trans in self])

line_list = Path(LINE_LIST_FILE)
LINES = LineList.from_file(line_list)

class Ions(StrEnum):
    """
    This class contains the ions names used in the code.
    """

    AlII = "AlII"
    AlIII = "AlIII"

    BI = "BI"
    
    CI = "CI"
    CII = "CII"
    CII_star = "CIIa"
    CIII = "CIII"
    CIV = "CIV"
    CaII = "CaII"
    ClIV = "ClIV"
    CoIII = "CoIII"
    CrII = "CrII"
    CrIII = "CrIII"
    CuI = "CuI"
    CuII = "CuII"

    DI = "DI"

    FeI = "FeI"
    FeII = "FeII"

    HI = "HI"

    MnII = "MnII"

    NII = "NII"
    NIII = "NIII"
    NiII = "NiII"

    OI = "OI"

    PII = "PII"

    SI = "SI"
    SII = "SII"
    SiII = "SiII"
    SiIV = "SiIV"

    VIII = "VIII"

    YII = "YII"

    ZnII = "ZnII"
