"""
This module contains functions to load spectrum data from local `.fits` files as `SpectrumRecord` instances for both DESI and SDSS data. It can currently be done using its filename.

This module also contains the function to load the composite spectrum from the data available.
"""

# Importing necessary libraries
from astropy.io import fits
import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
import os
from scipy.interpolate import interp1d

# Local imports
from src.desiqso.config import (DESI_SPECTRA_FOLDER, COMPOSITE_SPECTRA_FOLDER,)
from src.desiqso.models.spectrum import SpectrumRecord
    
# Function to load a spectrum as a `SpectrumRecord` instance from its filename
def load_spectrum_from_filename(filename : str, folder : str = DESI_SPECTRA_FOLDER) -> SpectrumRecord:
    """
    Load a spectrum as a `SpectrumRecord` instance from its filename.

    :param filename: The filename of the spectrum to load.
    :type filename: `str`
    :param folder: The folder where the spectrum file is located.
    :type folder: `str`

    :return: A `SpectrumRecord` instance representing the loaded spectrum.
    :rtype: `SpectrumRecord`
    """

    # Load the spectrum data from the current file using `astropy.io.fits`
    with fits.open(os.path.join(folder, filename), memmap=False) as hdul:
        # Convert the loaded spectrum data into a python object to easily manipulate it for the 
        # spectra analysis and returns it
        return SpectrumRecord.from_fits(hdul)

def load_sdss_spectrum(filename : str) -> SpectrumRecord:
    """"""

    with fits.open(filename, memmap=False) as hdul:
        
        # Extract the relevant data and metadata from the FITS file
        data = hdul[1].data
        hdr = hdul[0].header

        # Create a SpectrumRecord instance from the extracted data and metadata
        record = SpectrumRecord(
            wavelength = 10 ** data["loglam"],
            flux = data["flux"],
            err = data["ivar"] ** -0.5,
            redshift = 0.,
            redshift_err=0.,
            redshift_wrn=0.,
            name = filename.split("/")[-1].replace(".fits", ""),
            data_release = "SDSS-DR20",
            model = data["model"],
            mask = data["and_mask"],
            spectype = "QSO",
            specid = None,
            ra = hdr.get("PLUG_RA", None),
            dec = hdr.get("PLUG_DEC", None),
            chi_2=None,
            tsnr2_qso=None,
        )

        return record

# Function to load the Vanden Berk+01 and Selsing+16 composite spectra and combine them into a single spectrum
def load_composite_spectrum(wave_fuse : float = 5000.) -> tuple[np.ndarray, np.ndarray]:
    """
    This function loads a combinaison of the Vanden Berk+01 and Selsing+16 composite spectra to span the rest-frame wavelength range [800.5, 11349.7] Å. We combine the two spectra at 5000 Å (by default) to keep the best from both of them.

    Parameters:
        wave_fuse (float): The wanted rest-frame wavelength (in Angstroms) at which the two composite spectra are combined. Defaults to 5000 Å.

    Returns:
        tuple[np.ndarray, np.ndarray]: A tuple containing the rest-frame wavelength and flux arrays for the combined composite spectrum.
    """

    # Load the Vanden Berk+01 composite spectrum
    vanden01 = np.loadtxt(os.path.join(COMPOSITE_SPECTRA_FOLDER, "VandenBerk2001.dat"))
    if vanden01.ndim != 2 or vanden01.shape[1] < 2:
        raise ValueError(f"[ERROR] The composite spectrum file is not in the expected format. It should have at least two columns (wavelength and flux).")

    # Load the Selsing+16 composite spectrum
    selsing16 = np.loadtxt(os.path.join(COMPOSITE_SPECTRA_FOLDER, "Selsing2015.dat"))
    if selsing16.ndim != 2 or selsing16.shape[1] < 2:
        raise ValueError(f"[ERROR] The composite spectrum file is not in the expected format. It should have at least two columns (wavelength and flux).")

    # Extract wavelength and flux from the composite spectrum (third column, if available, is the error)
    wave_vdb = vanden01[:, 0] * u.AA
    flux_vdb = vanden01[:, 1]
    wave_sel = selsing16[:, 0] * u.AA
    flux_sel = selsing16[:, 1]

    # Select the normalisation wavelength range (4000-4600 Å)
    norm_reg = ((wave_vdb >= 4000 * u.AA) & (wave_vdb <= 4600 * u.AA))
#    norm_reg = ((wave_vdb >= 1060 * u.AA) & (wave_vdb <= 1140 * u.AA)) # other normalisation range
    # Interpolate the Selsing+16 composite onto the Vanden Berk+01 wavelength grid
    f_interp = interp1d(wave_sel, flux_sel, bounds_error=False, fill_value=np.nan)
    flux_sel_interp = f_interp(wave_vdb)
    # Compute the normaliztion factor and rescale the Vanden Berk+01 composite
    ratio = (flux_sel_interp[norm_reg] / flux_vdb[norm_reg])
    flux_sel_scaled = flux_sel / np.nanmedian(ratio)
    # Combining the two composites into a single spectrum
    mask_vdb = wave_vdb < wave_fuse * u.AA
    mask_sel = wave_sel >= wave_fuse * u.AA
    wave_combined = np.concatenate([wave_vdb[mask_vdb], wave_sel[mask_sel]])
    flux_combined = np.concatenate([flux_vdb[mask_vdb], flux_sel_scaled[mask_sel]])
    sort_idx = np.argsort(wave_combined.value)
    wave_rest = wave_combined[sort_idx]
    flux_rest = flux_combined[sort_idx]

    # Debug tool to plot the composite spectrum
    if False:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(wave_rest, flux_rest, label="Combined composite", lw=3.)
        ax.plot(wave_sel, flux_sel_scaled, label="Selsing+16")
        ax.plot(wave_vdb, flux_vdb, label="Vanden Berk+01")
        plt.legend()
        plt.show(block=True)
        os._exit(1)

    # Remove invalid rows
    valid = (np.isfinite(wave_rest.value) & np.isfinite(flux_rest) & (wave_rest.value > 0))
    wave_rest = wave_rest[valid]
    flux_rest = flux_rest[valid]

    # Return the rest-frame wavelength and flux arrays as a tuple
    return wave_rest, flux_rest
