"""
This module contains utility functions used in all of the project.
"""

# Importing necessary libraries
import ast
from astropy.coordinates import Angle
import astropy.units as u
import numpy as np
import pandas as pd

# Local imports
from src.desiqso.config import (CORE_TRANSMISSION_THRESHOLD, SNR_THRESHOLD, CORRELATION_PARAM_THRESHOLD,)
from src.desiqso.constants import (C_KMS, Categories, Col, ColNames, H2_LYMAN_WERNER_BANDS,)
from src.desiqso.data.sample import load_search_sample_table

# Utility function to normalize an array using the min-max normalization
def normalize(x : np.ndarray) -> np.ndarray:
    """
    Normalize an array by subtracting the minimum and dividing by the range.

    :param x: The array to normalize.
    :type x: np.ndarray
    :return np.ndarray: The normalized array.
    """

    # Compute and return the normalized array
    return (x - np.min(x)) / (np.max(x) - np.min(x))

# Utility function to obtain all caracteritics of a synthetic profile from its filename
def get_profile_characteristics(filename : str) -> tuple[str] : 
    """
    Retrieves the characteristics of a synthetic profile from its filename.

    The filename is expected to follow the naming convention :
    "h2_profile_res-V_ntot-W_J-0-1..._Texc-X_b-Y_pix-Z.npy"

    :param filename: The filename of the synthetic profile.
    :return tuple[str]: A tuple containing the characteristics of the synthetic profile.
    """
    
    # If the file name is one of the basic profiles
    if filename == "synth_a":
        return "?", 20.0, "?"
    elif filename == "synth_b":
        return "?", 21.0, "?"
    # If the filename is one of the synthetic profiles
    else :  
        # Split the filename
        name_split = filename.split("_")
        # Retrieve the characteristics
        T_exc = name_split[5][5:]
        J = name_split[4][2:]
        Ntot = name_split[3][5:]
        res = name_split[2][4:]
        b_param = name_split[6][2:]
        pix_size = name_split[7][4:-4]
        # Return the characteristics
        return T_exc, J, Ntot, res, b_param, pix_size

# Utility function to parse a cell from a `pd.DataFrame`
def parse_cell(x):
    """
    This utility function is used to parse a cell from a `pd.DataFrame` object. 
    It takes a cell as input and returns a list of values. It is currently used 
    to parse the `J_core_transmissions` column of the `AnalysisResults` DataFrame.
    """

    # Check the type of the cell
    if isinstance(x, list):
        # If the cell is a list, return the list
        return [float(v) for v in x]
    # If the cell is a string
    if isinstance(x, str):
        # Remove the numpy wrapper
        x = x.replace("np.float64", "")
        # Parse the string as a list
        return [float(v) for v in ast.literal_eval(x)]
    
    # Return the parsed cell
    return x

# Utility function to compute the grade of a synthetic profile using its core transmissions
def compute_grade(J_core_transmissions : list[float]) -> int:
    """
    Utility function to compute the grade of a synthetic profile using its core transmissions.

    :param J_core_transmissions: The core transmissions of the synthetic profile.
    :type J_core_transmissions: list[float]
    :return int: The grade of the synthetic profile (between 0 and 5).
    """

    # Return the number of core transmissions below the threshold
    return sum(core_trans < CORE_TRANSMISSION_THRESHOLD for core_trans in J_core_transmissions)

# Utility function to check that the computed continuum is valid
def _is_valid_continuum(continuum : float) -> bool:
    """
    Utility function to check that the computed continuum is valid.
    A continuum is valid if it is finite and greater than 0.

    :param continuum: The computed continuum.
    :type continuum: float
    :return bool: True if the computed continuum is valid, False otherwise.
    """

    # Return True if the computed continuum is valid, False otherwise
    return np.isfinite(continuum) and continuum > 0

# Utility function to compute the relative speed between two redshifts
def compute_relative_speed(z_abs : float, z_qso : float) -> float:
    """
    Utility function to compute the relative speed between two redshifts.

    :param z1: The first redshift.
    :type z1: float
    :param z2: The second redshift.
    :type z2: float
    :return float: The relative speed between the two redshifts.
    """

    # Return the relative speed between the two redshifts
    return C_KMS * ((z_abs - z_qso) / (1 + z_qso))

# Utility function to check if a row is associated with a valid spectrum
def _is_valid(row : pd.Series) -> int:
    """
    This function returns 1 if the row is associated with a valid spectrum, 0 otherwise.

    :param row: The row to check.
    :type row: pd.Series
    :return int: 1 if the row is associated with a valid spectrum, 0 otherwise.
    """

    # Condition a row needs to satisfy to be considered valid
    condition = (row[ColNames.SNR] > SNR_THRESHOLD) & (row[ColNames.CORR_PARAM] > CORRELATION_PARAM_THRESHOLD) & (row[ColNames.BEST_FIT_FLAG] == 1)
   
    # Return 1 if the row is valid, 0 otherwise
    return 1 if condition else 0

# Utility function to compute the weights for a given column in a table
def compute_column_weights(table : pd.DataFrame, column : str) -> np.ndarray:
    """
    This function computes the weights for a given column in a table. The weights are computed as the inverse of the number of occurrences of each value in the column.

    :param table: The table to compute the weights for.
    :type table: pd.DataFrame
    :param column: The column to compute the weights for.
    :type column: str
    :return np.ndarray: The weights for each value in the column.
    """

    # Return the computed weights
    return np.ones_like(table[column]) / len(table)

# Utility function to compute the excitation temperature for each rotational level from the ground level
def compute_excitation_temperature(T_exc0 : float) -> list[float]:
    """
    This function computes the excitation temperature for each rotational level from the ground level.

    :param T_exc: The excitation temperature of the ground level.
    :type T_exc: float
    :return list[float]: The list of excitation temperatures for all the rotational levels.
    """

    # List of excitation temperatures
    Texc = [T_exc0, T_exc0, 240., 240., 240., 240., 240.]

    # Return the excitation temperature for the rotational level
    return Texc

# Utility function to compute the magnitude from a flux
def compute_legacy_magnitude(flux : pd.Series, mw_transmission : pd.Series) -> pd.Series:
    """
    This function computes the magnitude from a flux using the formula : m = -2.5 * log10(flux/mw_transmission) + 22.5

    :param flux: The flux to compute the magnitude from.
    :type flux: pd.Series
    :param mw_transmission: The Milky Way transmission in the band.
    :type mw_transmission: pd.Series
    :return pd.Series: The computed magnitudes.
    """

    # Return the computed magnitudes
    return -2.5 * np.log10(flux/mw_transmission) + 22.5

# Utility function to compute a constant continuum level from a spectrum
def compute_constant_continuum(wavelength : np.ndarray, flux : np.ndarray, err : np.ndarray, redshift : float) -> float:
    """
    This function computes a constant continuum level from a spectrum.

    :param wavelength: The wavelength array of the spectrum.
    :type wavelength: np.ndarray
    :param flux: The flux array of the spectrum.
    :type flux: np.ndarray
    :param err: The error array of the spectrum.
    :type err: np.ndarray
    :param redshift: The redshift of the spectrum.
    :type redshift: float
    :return float: The computed constant continuum level.
    """

    # Determining Lyman-Werner region for the spectrum using its redshift
    region = ((wavelength >= H2_LYMAN_WERNER_BANDS[0] * (1. + redshift)) & (wavelength <= H2_LYMAN_WERNER_BANDS[1] * (1. + redshift)))

    # Extract valid flux values (remove NaN/inf)
    flux_region = flux[region]
    flux_region = flux_region[np.isfinite(flux_region)]

    # Compute constant continuum value
    #continuum_value = np.quantile(flux_region, 0.75) * 4./3.
    #continuum_value = np.quantile(flux_region, 0.80)
    continuum_value = np.nanquantile(flux[region], 0.90)*1.1 - 1.3*np.nanmedian(err[region])

    # Check if the computed value is not valid, which is the case if it is finite and greater than 0
    if not _is_valid_continuum(continuum_value):
        # Return NaN for invalid values
        return np.nan
    
    return continuum_value

# Utility function to compute the SMC Bar extinction curve for a given wavelength grid
def smc_extinction_curve(wave : u.Quantity) -> np.ndarray:
    """
    Compute the SMC Bar extinction curve using the Fitzpatrick & Massa (1990 - FM90) parametrisation with Gordon+03 SMC Bar reported mean parameters.

    Parameters:
       wavelength (astropy.units.Quantity): Rest-frame wavelength grid on which to compute the extinction curve.
    
    Returns:
        tau (np.ndarray): Extinction curve A(lambda)/A(V) computed.
    """

    # Convert the wavelengths to inverse microns
    x = (1. / wave).to(1. / u.micron).value

    # SMC Bar parameters (Gordon+03)
    x0      = 4.600
    gamma   = 1.000
    c1      =-4.959
    c2      = 2.264
    c3      = 0.389
    c4      = 0.461
    rv      = 2.740

    # Drude profile to reproduce the 2175Å bump
    dx = x**2 / ((x**2 - x0**2)**2 + x**2 * gamma**2)

    # Far-UV curvature
    fx = np.zeros_like(x)
    mask_fuv = x > 5.9
    fx[mask_fuv] = (0.5392 * (x[mask_fuv] - 5.9)**2 + 0.05644 * (x[mask_fuv] - 5.9)**3)

    # FM90 parametrisation
    tau_fm = (c1 + c2*x + c3*dx + c4*fx) / rv + 1.

    # Infrared extension
    x_join = 2.269
    tau_ir = 1.11 * 1.415 * (x / x_join)**1.7
    # Normalisation at the junction
    idx = np.argmin(np.abs(x - x_join))
    norm = tau_fm[idx] / tau_ir[idx]

    # Combine optical/UV and infrared extinction curves before returning
    tau = np.where(x > x_join, tau_fm, tau_ir*norm)
    return tau

# Utility function to print a ready to use LaTeX table from our results to use in the paper
def make_results_table_latex() -> None:
    """
    This function prints a ready to use LaTeX table from our results to use in the paper. It retrieves the relevant data from the `search_sample` table and formats it into a LaTeX table format.
    """

    # Loading the data and selecting only the confirmed and unsure candidates
    data = load_search_sample_table()
    cand = data[data[Col.CATEGORY].isin([Categories.CONFIRMED, Categories.UNSURE])]
    # Looping over the table rows and printing the relevant information in LaTeX format
    for _, row in cand.iterrows():
        ra_h, ra_m, ra_s = Angle(row[Col.RA], unit="deg").hms
        dec_d, dec_m, dec_s = Angle(row[Col.DEC], unit="deg").dms
        ra_str = f"{int(ra_h):02d}:{int(ra_m):02d}:{abs(ra_s):05.2f}"
        sign = "+" if row[Col.DEC] >= 0 else "-"
        dec_str = f"{sign}{int(abs(dec_d)):02d}:{int(abs(dec_m)):02d}:{abs(dec_s):05.2f}"
        rel_str = f"{"+" if row[Col.REL_SPEED] >= 0 else "-"}{abs(row[Col.REL_SPEED]):07.2f}"
        if row[Col.CATEGORY] == Categories.CONFIRMED:
            print(f"\t{ra_str} & {dec_str} & {row[Col.QSO_Z]:.3f} & {row[Col.Z]:.3f} & {rel_str} & {row[Col.LOG_N_HI]} & {row[Col.F_LEAK]:.3f} & A"+" \\\\")
        else:
            print(f"\t{ra_str} & {dec_str} & {row[Col.QSO_Z]:.3f} & {row[Col.Z]:.3f} & {rel_str} & 00.0 & 0.000 & B"+" \\\\")

    # Returning to the calling function
    return
