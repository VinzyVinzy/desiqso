"""
This module contains the entry point for the `make download-spectra` command.

It first checks the status of the downloaded spectra and then proceeds to download the necessary data.
Then, it downloads the magnitudes and physical data for the quasar spectra from the databases associated 
with the DESI-DR1 program, using TAP queries.
"""

# Local imports
from src.desiqso.analysis.metallicity import curve_of_growth
from src.desiqso.config import (SPECTRA_PLOTS_FOLDER,)
from src.desiqso.data.spectroscopy import (LINES, Ions,)

# Entry point for the `make download-spectra` command
if __name__ == "__main__":

    # Defining the metal lines to be analyzed
    l_SiII = LINES.strongest(count=4, species=Ions.SiII, wavelength_range=(1300, 2400))
    l_FeII = LINES.strongest(count=7, species=Ions.FeII, wavelength_range=(1300, 2400))
    l_SII  = LINES.around(1253., tolerance=2., species=Ions.SII)
    l_CIV  = LINES.strongest(count=2, species=Ions.CIV, wavelength_range=(1500, 1600))
    l_NiII = LINES.strongest(count=3, species=Ions.NiII, wavelength_range=(1300, 1800))
    l_ZnII = LINES.strongest(count=2, species=Ions.ZnII, wavelength_range=(2000, 2100))
    l_AlII = LINES.around(1670, tolerance=2., species=Ions.AlII)
    l_AlIII= LINES.strongest(count=2, species=Ions.AlIII, wavelength_range=(1850, 1870))
    l_SiIV = LINES.strongest(count=2, species=Ions.SiIV, wavelength_range=(1390, 1410))

    # List of metal lines and associated initial guesses for the curve-of-growth analysis
    metal_lines_list = [
        (l_SiII, [16.0, 40.0]),
        (l_FeII, [15.5, 40.0]),
        (l_SII,  [13.5, 35.0]),
        (l_CIV,  [15.0, 50.0]),
        (l_NiII, [14.0, 35.0]),
        (l_ZnII, [13.0, 35.0]),
        (l_AlII, [14.5, 35.0]),
        (l_AlIII,[13.5, 50.0]),
        (l_SiIV, [13.5, 35.0]),
    ]

    # Looping over the defined metal lines and performing the curve-of-growth analysis for each
    for l_, initial_guesses in metal_lines_list:
        # Performing the curve-of-growth analysis for the current metal lines
        curve_of_growth(l_, initial_guesses=initial_guesses)
