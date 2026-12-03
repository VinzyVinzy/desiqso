"""
This module contains utility functions to handle and process atomic spectroscopy data.
"""

# Packages import
import re

# Local imports
from src.desiqso.config import ATOMIC_DATA_TABLE_FILE

# Function to load the atomic data from the "atom.dat" file and store it in a dictionary
def load_atom() -> dict[str, dict[str, list]]:
    """
    This function loads the atomic spectroscopy data from the `ATOMIC_DATA_TABLE_FILE` file and stores it in a dictionary for easy access. The dictionary is structured as follows:
     {
        "species_1": {
            "l": [list of wavelengths for species_1],
            "f": [list of oscillator strengths for species_1],
            "g": [list of statistical weights for species_1],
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
