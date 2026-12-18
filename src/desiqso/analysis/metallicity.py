"""
This module contains the functions to perform a curve-of-growth analysis for a given set of metal lines, using either a provided spectrum or the median absorption stacked spectrum for the confirmed subsample. It plots the observed equivalent widths and the theoretical curve of growth, and saves the figure to the `METALLICITY_FIGURES_FOLDER`.
"""

# Do not show numpy warnings (neccessary for the VoigtFit package)
import warnings
warnings.filterwarnings("ignore",
    message="Input line 1 contained no data.*",
    category=UserWarning
)

# Packages import
from astropy.constants.codata2022 import c
import astropy.units as u
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares
from tqdm import tqdm
from VoigtFit.funcs.voigt import Voigt

# Local imports
from src.desiqso.config import (settings, SPECTRA_PLOTS_FOLDER, METALLICITY_FIGURES_FOLDER,)
from src.desiqso.data.spectroscopy import (LineList,)

# Function to perform the curve-of-growth analysis for a given set of metal lines
def curve_of_growth(lines : LineList, *, initial_guesses: list[float] | None = None, wave : np.ndarray | None = None, flux : np.ndarray | None = None, flux_err : np.ndarray | None = None) -> None:
    """
    This function performs a curve-of-growth analysis for a given set of metal lines, using either a provided spectrum or the median absorption stacked spectrum for the confirmed subsample. It plots the observed equivalent widths and the theoretical curve of growth, and saves the figure to the `METALLICITY_FIGURES_FOLDER`.

    Parameters:
        lines (LineList): A `LineList` object containing the metal lines to analyze.
        initial_guesses (list[float], optional): Initial guesses for the fit parameters [logN, b]. If not provided, default values of [14.0, 20.0] will be used.
        wave (np.ndarray, optional): Wavelength array of the spectrum. If not provided, the median absorption stacked spectrum will be used.
        flux (np.ndarray, optional): Flux array of the spectrum. If not provided, the median absorption stacked spectrum will be used.
        flux_err (np.ndarray, optional): Flux error array of the spectrum. If not provided, the median absorption stacked spectrum will be used.
    Returns:
        None
    """

    # If the spectrum is not provided, load the median absorption stacked spectrum for the confirmed subsample, if available
    if wave is None or flux is None or flux_err is None:
        # Load the median absorption stacked spectrum for the confirmed subsample, if available
        cache_dir = Path(SPECTRA_PLOTS_FOLDER) / "absorption_stacks/cache"
        cache_file = cache_dir / "abs_stacks.npz"
        if cache_file.exists():
            print(f"\n[INFO] No spectrum provided. Loading the median absorption stack of the confirmed subsample from {cache_file}...")
            with np.load(cache_file) as cache:
                wave = cache["rest_grid"]
                flux = cache["conf_stack_abs"]
                flux_err = cache["conf_stack_abs_err"]
        else:
            print(f"\n[INFO] The absorption stacks file {cache_file} does not exist. Please run the `build_absorption_stacks()` function first.\n")
            return
    # Else, making sure that the provided spectrum is valid
    else:
        wave, flux, flux_err = np.asarray(wave, dtype=float), np.asarray(flux, dtype=float), np.asarray(flux_err, dtype=float)
        if wave.size == 0 or flux.size == 0 or flux_err.size == 0:
            raise ValueError("The provided spectrum arrays must not be empty.")
        if not (wave.ndim == flux.ndim == flux_err.ndim == 1):
            raise ValueError("The provided spectrum arrays must be one-dimensional.")
        if not (len(wave) == len(flux) == len(flux_err)):
            raise ValueError("The provided spectrum arrays must have the same length.")

    # Making the metal lines list global so it can be accessed in the residuals function
    global metal_lines
    metal_lines = lines

    # Informing the user
    print(f"[INFO] Realizing the curve-of-growth analysis for {len(metal_lines)} metal lines of {metal_lines[0].ion}...")

    # ===============================================================
    # Measuring the equivalent widths and fitting the curve of growth
    # ===============================================================

    # List to store the measured equivalent widths and their uncertainties
    global ew_observed, ew_observed_err
    ew_observed = np.zeros(len(metal_lines), dtype=float)
    ew_observed_err = np.zeros(len(metal_lines), dtype=float)
    # Looping over the metal lines to measure their equivalent width
    for line in tqdm(metal_lines, desc="Measuring equivalent widths", total=len(metal_lines), unit="line"):
        # Initialize the equivalent width and its uncertainty to NaN, and try measuring with different smoothing widths
        ew, ew_err = np.nan, np.nan
        for smooth in [3, 2, 1]:
            try:
                ew, ew_err = ew_measured(wave, flux, flux_err, line.l0, smooth_pixels=smooth)
                # If the measurement is successful, print the result and break out of the smoothing loop
                ew_observed[metal_lines.index(line)] = ew
                ew_observed_err[metal_lines.index(line)] = ew_err
                break
            except Exception:
                continue
        # If all smoothing attempts fail, print a warning message
        if np.isnan(ew) or np.isnan(ew_err):
            tqdm.write(f"\tLine {line.trans} at {line.l0:.4f} Å: Failed to measure EW after all smoothing attempts.")

    # Checking if the initial guesses for the fit parameters are provided, else using default values
    if initial_guesses is None:
        initial_guesses = [14.0, 20.0]  # Default initial guesses for logN and b
    else:
        if len(initial_guesses) != 2:
            raise ValueError("Initial guesses must be a list of two values: [logN, b].")
        if not all(isinstance(x, (int, float)) for x in initial_guesses):
            raise ValueError("Initial guesses must be numeric values.")
        if initial_guesses[0] <= 0 or initial_guesses[1] <= 0:
            raise ValueError("Initial guesses for logN and b must be positive.")
    # Fitting with initial guesses at logN = 14.0 and b = 20 km/s
    fit = least_squares(residuals, x0=initial_guesses, bounds=([10.0, 1.], [20.0, 100.],),)
    logN_fit, b_fit = fit.x

    # Retrieving the uncertainties from the covariance matrix
    jacobian = fit.jac
    covariance = np.linalg.pinv(jacobian.T @ jacobian)
    logN_err, b_err = np.sqrt(np.diag(covariance))
    # Informing the user of the fit results
    print("[INFO] Curve of growth fit results:")
    print(f"\tlogN = {logN_fit:.1f} ± {logN_err:.1f} dex") 
    print(f"\tb = {b_fit:.0f} ± {b_err:.0f} km/s")
    print(f"\tChi-squared = {np.sum(fit.fun**2):.2f}\n")

    # ==================================
    # Plotting the curve-of-growth (CoG)
    # ==================================

    # Retrieving the data for each transition to plot the CoG
    l0_A = metal_lines.wavelengths()
    l0_cm = np.array([line.wavelength.to(u.cm).value for line in metal_lines])
    f = metal_lines.oscillator_strengths()
    gamma_s = metal_lines.gammas()

    # Considering only valid transitions for plotting the CoG
    valid = np.isfinite(ew_observed) & np.isfinite(ew_observed_err) & (ew_observed > 0) & (ew_observed_err > 0)
    valid &= np.isfinite(l0_cm) & np.isfinite(f) & np.isfinite(gamma_s) & (l0_cm > 0) & (f > 0) & (gamma_s >= 0)

    # Observed CoG coordinates
    x_obs = np.log10(f[valid] * l0_cm[valid])
    y_obs = np.log10(ew_observed[valid] / l0_A[valid])
    y_err = ew_observed_err[valid] / (ew_observed[valid] * np.log(10.))
 
    # Drawing a smooth curve for the theoretical CoG by evaluating it at many points
    l0_ref, gamma_ref = np.median(l0_A[valid]) * u.angstrom, np.median(gamma_s[valid]) / u.s
    x_grid = np.linspace(np.min(x_obs) - .3, np.max(x_obs) + .3, 200)
    f_grid = 10 ** x_grid / l0_ref.to(u.cm).value
    ew_grid = np.array([ew_theoretical(logN=logN_fit, b_kms=b_fit, l0=l0_ref, f=fi, gamma=gamma_ref) for fi in f_grid])
    y_grid = np.log10(ew_grid / l0_ref.value)

    # Creating the figure with its axes
    settings["xtick.top"] = True
    plt.rcParams.update(settings)
    plt.ioff()
    fig, ax = plt.subplots(figsize=(7, 12))
    # Plotting the measurements
    ax.errorbar(x_obs, y_obs, yerr=y_err, color="k", fmt="", ls="", lw=2., capsize=5., zorder=2)
    # Plotting the theoretical CoG curve
    ax.plot(x_grid, y_grid, color="r", ls="-", lw=3, zorder=1)

    # Setting the axes labels
    ax.set_xlabel(r"$\log_{10}\,f \lambda (\mathrm{cm}^{-1})$")
    ax.set_ylabel(r"$\log_{10}\,W_r / \lambda$")
    ax.annotate(metal_lines[0].ion, xy=(.05, .95), xycoords="axes fraction", fontsize=20, ha="left", va="center")
    ax.annotate(rf"$\log\,\mathrm{{N\,(cm^{{-2}})}}={logN_fit:.1f}\pm{logN_err:.1f}$", xy=(.95, .1), xycoords="axes fraction", fontsize=16, ha="right", va="center")
    ax.annotate(rf"$\mathrm{{b_{{eff}}\,(km\,s^{{-1}})}}={b_fit:.0f}\pm{b_err:.0f}$", xy=(.95, .05), xycoords="axes fraction", fontsize=16, ha="right", va="center")
    # Saving the figure to the metallicity analysis results folder
    figpath = Path(METALLICITY_FIGURES_FOLDER) / f"curve_of_growth/{metal_lines[0].ion}.png"
    figpath.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(figpath, bbox_inches="tight", dpi=300)
    plt.close(fig)

    # Returning to the calling function
    return

# Function to measure the equivalent width of an absorption line in a spectrum
def ew_measured(wave : np.ndarray, flux : np.ndarray, flux_err : np.ndarray, line_wave : float, *, sideband_width: float = 10., max_search_width: float = 1.5, smooth_pixels: int = 3) -> tuple[float, float]:
    """
    Measure an absorption-line equivalent width (EW) and its uncertainty.

    The line boundaries are found by walking outward from the line center until the s;oothed flux no longer rises toward the continuum. Continuum level and slope are estimated from fixed-width sidebands beside the line.

    Parameters
    ----------
    wave : np.ndarray
        The wavelength array of the spectrum.
    flux : np.ndarray
        The flux array of the spectrum.
    flux_err : np.ndarray
        The flux error array of the spectrum.
    line_wave : float
        The rest-frame wavelength of the absorption line to measure.
    sideband_width : float, optional
        Width in Angstroms of each continuum sideband.
    max_search_width : float, optional
        Maximum distance in Angstroms to search for each line boundary.
    smooth_pixels : int, optional
        Width of the moving-average smoothing window used only to detect
        boundaries. Use 1 to disable smoothing.

    Returns
    -------
    ew : float
        The measured equivalent width of the absorption line (in Angstroms).
    ew_err : float
        The uncertainty in the measured equivalent width (in Angstroms).
    """

    # Making sure all inputs are arrays so slicing and numerical operations are consistent.
    wave     = np.asarray(wave, dtype=float)
    flux     = np.asarray(flux, dtype=float)
    flux_err = np.asarray(flux_err, dtype=float)

    # Checking that the input arrays are valid
    if wave.ndim != 1 or flux.ndim != 1 or flux_err.ndim != 1:
        raise ValueError("Input arrays must be one-dimensional.")
    if not (len(wave) == len(flux) == len(flux_err)):
        raise ValueError("Input arrays must have the same length.")
    if not np.all(np.diff(wave) > 0):
        raise ValueError("Wavelength array must be strictly increasing.")
    if sideband_width <= 0 or max_search_width <= 0 or smooth_pixels < 1:
        raise ValueError("Widths must be positive and smooth_pixels must be at least 1.")

    # Ignore pixels with invalid values during boundary detection and fitting
    valid = np.isfinite(wave) & np.isfinite(flux) & np.isfinite(flux_err) & (flux_err > 0)

    # Find the pixel nearest to the expected line center
    center_idx = np.argmin(np.abs(wave - line_wave))
    if not valid[center_idx]:
        raise ValueError("The line center pixel is invalid (NaN or non-positive error).")

    # Restrict the search to valid pixels near the expected line wavelength
    search_region = valid & (np.abs(wave - line_wave) <= max_search_width)
    search_indices = np.flatnonzero(search_region)
    if search_indices.size < 3:
        raise ValueError("Not enough valid pixels in the search region to measure the line.")
    
    # Smooth the flux to make the boundary search less sensistive to sngle-pixel noise
    width = max(1, int(smooth_pixels))
    kernel = np.ones(width) / width
    safe_flux = np.where(valid, flux, 0.)
    numerator = np.convolve(safe_flux, kernel, mode="same")
    denominator = np.convolve(valid.astype(float), kernel, mode="same")
    smooth_flux = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=(denominator > 0))

    # Walk left while flux rises toward the line center, stop at a local minimum or when the maximum search distance is reached
    left_idx = center_idx
    while left_idx > 0 and ((wave[center_idx] - wave[left_idx]) < max_search_width):
        next_idx = left_idx - 1
        if not valid[next_idx]:
            break
        if smooth_flux[next_idx] >= smooth_flux[left_idx]:
            left_idx = next_idx
        else:
            break
    # Same for the right side
    right_idx = center_idx
    while (right_idx < wave.size) and ((wave[right_idx] - wave[center_idx]) < max_search_width):
        next_idx = right_idx + 1
        if not valid[next_idx]:
            break
        if smooth_flux[next_idx] >= smooth_flux[right_idx]:
            right_idx = next_idx
        else:
            break

    # Require the detected line window to extend on both sides of the line center
    if left_idx == center_idx or right_idx == center_idx:
        raise ValueError("Failed to detect line boundaries on both sides of the line center.")

    # Define the continuum sidebands outside the line window
    left_side = valid & (wave >= (wave[left_idx] - sideband_width)) & (wave < wave[left_idx])
    right_side = valid & (wave > wave[right_idx]) & (wave <= (wave[right_idx] + sideband_width))
    if not np.any(left_side) or not np.any(right_side):
        raise ValueError("Not enough valid pixels in the continuum sidebands to estimate the continuum.")

    # Estimate the continuum level by averaging the sidebands medians
    continuum = .5 * (np.median(flux[left_side]) + np.median(flux[right_side]))
    if not np.isfinite(continuum) or continuum <= 0:
        raise ValueError("Estimated continuum level is invalid (NaN or non-positive).")

    # Selecting the original, unsmoothed flux pixels between the line boundaries
    line_region = np.arange(left_idx, right_idx + 1)
    line_wave = wave[line_region]
    line_flux = flux[line_region]
    line_err = flux_err[line_region]

    # Normaliwe the line flux by the estimated continuum and integrate absorption depth
    normalized_flux = line_flux / continuum
    ew = float(np.trapezoid(1. - normalized_flux, line_wave))

    # Compute each pixel's weight in the trapezoidal integration
    wave_steps = np.diff(line_wave)
    integration_weights = np.zeros(line_region.size, dtype=float)
    integration_weights[:-1] += wave_steps / 2.
    integration_weights[1:] += wave_steps / 2.
    
    # Propagate the line-pixel flux errors, treating the continuum as fixed
    ew_var = np.sum((integration_weights * line_err / continuum) ** 2)
    ew_err = float(np.sqrt(ew_var))

    # If the measured equivalent width is negative even with the propagated error, raise a warning
    if ew < 0 and (ew + ew_err) < 0:
        raise ValueError("Measured equivalent width is negative even with propagated error.")

    # Return the measured equivalent width and its uncertainty
    return ew, ew_err

# Function to compute a transition's theoretical equivalent width from its column density and oscillator strength
def ew_theoretical(logN: float, b_kms: float, l0: u.Quantity, f: float, gamma: u.Quantity) -> float:
    """
    This function computes the theoretical equivalent width of an absorption line given its column density, Doppler parameter, rest-frame wavelength, oscillator strength, and damping constant.
    
    Parameters:
        logN (float): The logarithm (base 10) of the column density of the absorbing species in cm^-2.
        b_kms (float): The Doppler parameter in km/s.
        l0 (u.Quantity): The rest-frame wavelength of the transition in Angstroms.
        f (float): The oscillator strength of the transition (dimensionless).
        gamma (u.Quantity): The damping constant of the transition in s^-1.
    Returns:
        float: The theoretical equivalent width of the absorption line in Angstroms.
    """

    # Checking that the input parameters are valid
    if logN <= 0 or b_kms <= 0 or l0.value <= 0 or f <= 0 or gamma < 0:
        raise ValueError(f"All input parameters must be positive, except for gamma which can be zero. Current values: logN = {logN}, b_kms = {b_kms}, l0 = {l0}, f = {f}, gamma = {gamma}")

    # Convert the input parameters to the appropriate units
    N_cm2 = 10 ** logN
    gam_s = gamma.to(u.s**-1).value
    b_cms = (b_kms * u.km / u.s).to(u.cm / u.s).value

    C_KM_S    = c.to(u.km / u.s).value

    # Velocity-bin edges and midpoints
    velocity_edges_kms = np.linspace(-5000., 5000., 20000 + 1,)
    velocity_centers_kms = .5 * (velocity_edges_kms[:-1] + velocity_edges_kms[1:])
    # Wavelength-bin edges and midpoints
    wavelength_centers_A = l0.to(u.angstrom).value / (1. - velocity_centers_kms / C_KM_S)
    wavelength_edges_A = l0.to(u.angstrom).value / (1. - velocity_edges_kms / C_KM_S)

    # Calculate the optical-depth profile using VoigtFit
    tau = Voigt(wavelength_centers_A, l0.to(u.angstrom).value, f, N_cm2, b_cms, gam_s)
    # Convert optical depth to absorbed fraction
    absorbed_fraction = 1. - np.exp(-tau)

    # Each wavelength bin's contribution to the equivalent width is the absorbed fraction times the bin width
    wavelength_bin_widths_A = np.diff(wavelength_edges_A)
    # Compute the equivalent width by integrating the absorbed fraction over the wavelength bins
    ew = np.sum(absorbed_fraction * wavelength_bin_widths_A)

    # Return the theoretical equivalent width in Angstroms
    return ew

# Function to compute the residuals between the observed and theoretical equivalent widths for a set of metal lines, given a set of fit parameters (logN and b)
def residuals(fit_parameters : list[float]) -> np.ndarray:
    """
    Function to compute the residuals between the observed and theoretical equivalent widths for a set of metal lines, given a set of fit parameters (logN and b).
    """

    # Unpack the fit parameters
    logN, b = fit_parameters

    # Predict the equivalent width for each transition
    ew_model = np.array([ew_theoretical(logN=logN, b_kms=b, l0=line.wavelength, f=line.f, gamma=line.gamma) for line in metal_lines])

    # Standardize the residuals: (model - observed) / uncertainty
    return (ew_model - ew_observed) / ew_observed_err
