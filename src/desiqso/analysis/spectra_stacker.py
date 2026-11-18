"""
This module contains functions to create and plot stacked spectra from a set of individual spectra. 

The main function, `spectra_stacker`, retrieves the analysis results, loads the synthetic H₂ profiles, and computes the stacked spectra using different stacking methods (raw, inverse variance weighted, mean, and median). The resulting stacked spectra are then plotted and saved in the specified output folder.
"""

# Packages import
from astropy.convolution import (convolve, Gaussian1DKernel,)
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from VoigtFit.container.lines import lineList

# Local imports
from src.desiqso.analysis.absorption_masks import compute_h2_absorption_masks
from src.desiqso.data.synthetic_profiles import wl_grid_const_speed
from src.desiqso.config import (settings, SPECTRA_PLOTS_FOLDER, COMPOSITE_SPECTRA_BUILT_FOLDER,)
from src.desiqso.constants import (ColNames, Modes, Categories, COLUMN_FILE_LABELS,)
from src.desiqso.data.loader import load_spectrum_from_filename
from src.desiqso.models.dataset import AnalysisResults
from src.desiqso.models.profile import ProfileManager
from src.desiqso.models.spectrum import SpectrumRecord
from src.desiqso.utils.helpers import compute_constant_continuum

# Do not show numpy warnings (neccessary for the VoigtFit package)
import warnings
warnings.filterwarnings("ignore",
    message="Input line 1 contained no data.*",
    category=UserWarning
)

# Function to build the composite quasar spectra for our different sample 
def build_composite_spectra() -> None:
    """"""

    # Creating the cache directory
    cache_dir = Path(COMPOSITE_SPECTRA_BUILT_FOLDER) / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Defining the cache file
    cache_file = cache_dir / "composite_spectra.npz"

    # Checking whether a cached version already exists
    if cache_file.exists():
        print("\n[INFO] Loading stacked spectra from cache...\n")
        with np.load(cache_file) as cache:
            rest_grid = cache["rest_grid"]
            conf_stack = cache["conf_stack"]
            conf_ncontrib = cache["conf_ncontrib"]
            unsu_stack = cache["unsu_stack"]
            unsu_ncontrib = cache["unsu_ncontrib"]
            reje_stack = cache["reje_stack"]
            reje_ncontrib = cache["reje_ncontrib"]
            sear_stack = cache["sear_stack"]
            sear_ncontrib = cache["sear_ncontrib"]

    # If there are no cached version, build the composite spectra
    else:
        print("\n[INFO] Building composite spectra...\n")

        AnalysisResults.load_results()
        data = AnalysisResults.results_survey(thresholds_dict={ColNames.QSO_Z : (2.6, None), ColNames.SNR : (3.0, None)})
        conf = data[ColNames.CATEGORY].isin([Categories.CONFIRMED])
        unsu = data[ColNames.CATEGORY].isin([Categories.UNSURE])
        reje = data[ColNames.CATEGORY].isin([Categories.REJECTED])
        sear = data[ColNames.CATEGORY].isin([Categories.OTHER])

        # Creating a common rest-frame wavelength grid, with a constant velocity pixel size
        rest_grid = wl_grid_const_speed(800., 2500., 5.)

        # Reference wavelength interval for constant rescaling
        ref_wave = [2000., 2040.]

        # Initialising accumulation arrays
        conf_flux_sum = np.zeros_like(rest_grid)
        conf_ncontrib = np.zeros_like(rest_grid, dtype=int)
        unsu_flux_sum = np.zeros_like(rest_grid)
        unsu_ncontrib = np.zeros_like(rest_grid, dtype=int)
        reje_flux_sum = np.zeros_like(rest_grid)
        reje_ncontrib = np.zeros_like(rest_grid, dtype=int)
        sear_flux_sum = np.zeros_like(rest_grid)
        sear_ncontrib = np.zeros_like(rest_grid, dtype=int)

        # Looping over the table to plot the stacked spectrum
        for _, row in tqdm(data.iterrows(), total=len(data), desc="Retrieving spectra data for building composite", unit="spectra"):

            # Loading the spectrum
            spectrum = load_spectrum_from_filename(row[ColNames.FILENAME])

            # Selecting the corresponding redshift to rebin the spectrum
            z = spectrum.redshift

            # Transforming the wavelength into the quasar rest frame and retrieving the relevant values
            rest_wave = spectrum.wavelength / (1. + z)
            flux = spectrum.flux * (1. + z)
            ivar = spectrum.ivar / (1. + z)**2

            # Selecting valid pixels
            valid = (np.isfinite(rest_wave) & np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0))
            if np.sum(valid) < 2:
                continue

            # Sorting the arrays by wavelength
            order = np.argsort(rest_wave[valid])
            wave = rest_wave[valid][order]
            flux = flux[valid][order]
            ivar = ivar[valid][order]

            # Calculating the reference flux using the dedicated spectral region
            ref_mask = ((wave >= ref_wave[0]) & (wave <= ref_wave[1]))
            if not np.any(ref_mask):
                continue
            ref_flux = np.median(flux[ref_mask])
            if not np.isfinite(ref_flux) or ref_flux <= 0:
                continue

            # Rescaling the spectrum by a constant, and the inverse variance
            flux_scaled = flux / ref_flux
            ivar_scaled = ivar / ref_flux**2

            # Interpolating onto the common wavelength grid
            flux_interp = np.interp(rest_grid, wave, flux_scaled, left=np.nan, right=np.nan)
            ivar_interp = np.interp(rest_grid, wave, ivar_scaled, left=0, right=0)

            # Identifying the valid interpolated pixels
            valid_interp = (np.isfinite(flux_interp) & (ivar_interp > 0))

            # Accumulating the fluxes
            if conf.loc[row.name]:
                conf_flux_sum[valid_interp] += flux_interp[valid_interp]
                conf_ncontrib[valid_interp] += 1
            if unsu.loc[row.name]:
                unsu_flux_sum[valid_interp] += flux_interp[valid_interp]
                unsu_ncontrib[valid_interp] += 1 
            if reje.loc[row.name]:
                reje_flux_sum[valid_interp] += flux_interp[valid_interp]
                reje_ncontrib[valid_interp] += 1 
            if sear.loc[row.name]:
                sear_flux_sum[valid_interp] += flux_interp[valid_interp]
                sear_ncontrib[valid_interp] += 1           

        # Computing the arithmetic means
        conf_stack = np.divide(conf_flux_sum, conf_ncontrib, out=np.full_like(conf_flux_sum, np.nan), where=(conf_ncontrib > 0))
        unsu_stack = np.divide(unsu_flux_sum, unsu_ncontrib, out=np.full_like(unsu_flux_sum, np.nan), where=(unsu_ncontrib > 0))
        reje_stack = np.divide(reje_flux_sum, reje_ncontrib, out=np.full_like(reje_flux_sum, np.nan), where=(reje_ncontrib > 0))
        sear_stack = np.divide(sear_flux_sum, sear_ncontrib, out=np.full_like(sear_flux_sum, np.nan), where=(sear_ncontrib > 0))

        # Saving the results
        np.savez_compressed(
            cache_file,
            rest_grid=rest_grid,
            conf_stack=conf_stack,
            conf_ncontrib=conf_ncontrib,
            unsu_stack=unsu_stack,
            unsu_ncontrib=unsu_ncontrib,
            reje_stack=reje_stack,
            reje_ncontrib=reje_ncontrib,
            sear_stack=sear_stack,
            sear_ncontrib=sear_ncontrib
        )

        print(f"\n[INFO] Composite spectra saved to {cache_file}\n")

    # Creating the figures directory
    figures_dir = Path(COMPOSITE_SPECTRA_BUILT_FOLDER) / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Turn off interactive mode to prevent visual artifacts and update plot settings
    plt.ioff()
    settings["ytick.right"] = True
    settings["xtick.top"]   = True
    plt.rcParams.update(**settings)

    # Initializing dictionaries
    spectra = {
        "Confirmed": conf_stack,
        "Unsure": unsu_stack,
        "Rejected": reje_stack,
        "Search sample": sear_stack
    }
    ncontrib = {
        "Confirmed": conf_ncontrib,
        "Unsure": unsu_ncontrib,
        "Rejected": reje_ncontrib,
        "Search sample": sear_ncontrib
    }

    # Wavelength windows of interest (rest-frame Angstroms)
    windows = {
        "UV continuum"          : (1000, 1150),
        "Ly-alpha emission"     : (1150, 1300),
        "C IV emission"         : (1450, 1650),
        "C III emission"        : (1800, 2000),
        "Si IV & O IV emission" : (1350, 1450),
        "Complete spectrum"     : (800, 2500),
    }

    # Defining plot colors and alphas
    colors = {
        "Confirmed"     : "tab:green",
        "Unsure"        : "tab:orange",
        "Rejected"      : "tab:red",
        "Search sample" : "black",
    }
    alphas = {
        "Confirmed"     : 0.8,
        "Unsure"        : 0.5,
        "Rejected"      : 0.5,
        "Search sample" : 0.8,
    }

    # Looping over the wavelength windows
    for window_name, (wave_min, wave_max) in windows.items():
        
        # Selecting the spectral region
        mask = ((rest_grid >= wave_min) & (rest_grid <= wave_max))
        wave = rest_grid[mask]
        if len(wave) == 0:
            continue

        # Creating the figure
        fig, (ax, ax_n) = plt.subplots(2, 1, figsize=(11,7), sharex=True, gridspec_kw={"height_ratios":[3,1], "hspace":0.05})

        # Upper panel: composite spectra
        all_flux = []
        for name, flux in spectra.items():
            flux_window = flux[mask]
            ax.plot(wave, flux_window, color=colors[name], alpha=alphas[name], lw=1.3, label=name)
            all_flux.extend(flux_window[np.isfinite(flux_window)])
        if len(all_flux) > 0:
            ymin, ymax = np.nanpercentile(all_flux, [0.2,99.8])
            margin = .1 * (ymax - ymin)
            if margin == 0:
                margin = .1 * max(abs(ymax), 1.)
            ax.set_ylim(ymin - margin, ymax + margin)
        ax.set_xlim(wave_min, wave_max)
        ax.set_ylabel(r"Normalised flux density")
        ax.legend(title="Sample", fontsize=10, title_fontsize=10, loc="best", frameon=True)
        ax.grid(True, alpha=.3, linestyle="--")

        # Lower panel: number of contributing spectra
        all_ncontrib = []
        for name, counts in ncontrib.items():
            counts_window = counts[mask]
            ax_n.plot(wave, counts_window, color=colors[name], lw=1.2, label=name)
            all_ncontrib.extend(counts_window[np.isfinite(counts_window)])
        ax_n.set_yscale("log")
        if len(all_ncontrib) > 0:
            ymax_n = np.max(all_ncontrib)
            ax_n.set_ylim(0, ymax_n * 1.1 if ymax_n > 0 else 1)
        ax_n.set_ylabel(r"$N_{\rm contrib}$")
        ax_n.set_xlabel(r"Rest-frame wavelength [$\AA$]")
        ax_n.legend(title="Sample", fontsize=8, title_fontsize=8, loc="best", frameon=True)
        ax_n.grid(True, alpha=.3, which="both", linestyle="--")

        # Saving the figure
        filename = (f"composite_{window_name.lower().replace(' ', '-')}.png")
        fig.savefig(figures_dir / filename, dpi=200, bbox_inches="tight")
        plt.close(fig)
    
    # Returning to the main program
    return

#
def build_absorption_stacks() -> None:
    """"""

    # Cache directory
    cache_dir = Path(SPECTRA_PLOTS_FOLDER) / "absorption_stacks/cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "h2_median_stacks.npz"

    # Check whether the cache exists
    if cache_file.exists():
        print("\n[INFO]Loading cached median stacks...\n")
        with np.load(cache_file) as cache:
            rest_grid = cache["rest_grid"]
            conf_stack_abs = cache["conf_stack_abs"]
            conf_abs_ncontrib = cache["conf_abs_ncontrib"]
            conf_stack_em = cache["conf_stack_em"]
            conf_em_ncontrib = cache["conf_em_ncontrib"]
            unsu_stack = cache["unsu_stack"]
            unsu_ncontrib = cache["unsu_ncontrib"]
            reje_stack = cache["reje_stack"]
            reje_ncontrib = cache["reje_ncontrib"]
    # If there are no cached spectra
    else:
        print("\n[INFO] Computing median stacks...\n")
        # Loading the quasar composite spectrum from our search sample
        comp_dir = Path(COMPOSITE_SPECTRA_BUILT_FOLDER) / "cache"
        comp_dir.mkdir(parents=True, exist_ok=True)
        comp_file = comp_dir / "composite_spectra.npz"
        if comp_file.exists():
            print("\n[INFO] Loading composite spectrum from cache...\n")
            with np.load(comp_file) as cache:
                composite_wave = cache["rest_grid"]
                composite_flux = cache["sear_stack"]
        else:
            print("\n[ERROR] No composite spectrum found for continuum normalization...\n")
            os._exit(1)
       
        # Loading the data
        AnalysisResults.load_results(verbose=False)
        data = AnalysisResults._results.copy()
        conf = data[data[ColNames.CATEGORY].isin([Categories.CONFIRMED])].copy()
        unsu = data[data[ColNames.CATEGORY].isin([Categories.UNSURE])].copy()
        reje = data[data[ColNames.CATEGORY].isin([Categories.REJECTED])].copy()
        
        # Creating a common rest-frame wavelength grid, with a constant velocity pixel size
        rest_grid = wl_grid_const_speed(800., 2500., 20.)

        # Extract spectra and absorbers
        conf_spectra = [load_spectrum_from_filename(spectrum) for spectrum in conf[ColNames.FILENAME]]
        conf_zabs = conf[ColNames.Z].tolist()
        conf_zem = conf[ColNames.QSO_Z].tolist()
        unsu_spectra = [load_spectrum_from_filename(spectrum) for spectrum in unsu[ColNames.FILENAME]]
        unsu_zabs = unsu[ColNames.Z].tolist()
        reje_spectra = [load_spectrum_from_filename(spectrum) for spectrum in reje[ColNames.FILENAME]]
        reje_zabs = reje[ColNames.Z].tolist()

        # Confirmed stack using absorption redshift
        conf_stack_abs, conf_abs_ncontrib = median_stack(conf_spectra, conf_zabs, rest_grid, composite_wave, composite_flux)
        # Confirmed stack using emission redshift
        conf_stack_em, conf_em_ncontrib = median_stack(conf_spectra, conf_zem, rest_grid, composite_wave, composite_flux)
        # Unsure stack
        unsu_stack, unsu_ncontrib = median_stack(unsu_spectra, unsu_zabs, rest_grid, composite_wave, composite_flux)
        # Rejected stack
        reje_stack, reje_ncontrib = median_stack(reje_spectra, reje_zabs, rest_grid, composite_wave, composite_flux)

        # Save results
        np.savez_compressed(cache_file, rest_grid=rest_grid, conf_stack_abs=conf_stack_abs, conf_abs_ncontrib=conf_abs_ncontrib, conf_stack_em=conf_stack_em, conf_em_ncontrib=conf_em_ncontrib, unsu_stack=unsu_stack, unsu_ncontrib=unsu_ncontrib, reje_stack=reje_stack, reje_ncontrib=reje_ncontrib)
        print(f"[INFO] Stacks saved to {cache_file}\n")
    
    # Defining the wavelengths windows to plot
    wavelength_windows = [
        (1090., 1240.),
        (1240., 1390.),
        (1390., 1540.),
        (1540., 1690.),
        (1690., 1840.),
        (1840., 1990.),
        (1990., 2140.),
        (2140., 2290.),
        (2290., 2440.),
    ]
    # Metal lines dictionary
    metal_lines = [
        ("Si II", 1250.),
        ("Si II", 1253.),
        ("Si II", 1259.),
        ("Si II", 1260.),
        ("C I", 1277.),
        ("O I", 1302.),
        ("Si II", 1304.),
        ("Ni II", 1317.),
        ("C I", 1328.),
        ("C II", 1334.),
        ("C II*", 1335.7),
        ("Ni II", 1370.),
        ("Si IV", 1393.),
        ("Si IV", 1402.),
        ("Ni II", 1454.),
        ("Si II", 1526.),
        ("C IV", 1548.),
        ("C IV", 1550.),
        ("C I", 1560.),
        ("Fe II", 1608.),
        ("Fe II", 1611.),
        ("C I", 1656.),
        ("Al II", 1670.),
        ("Ni II", 1709.),
        ("Ni II", 1741.),
        ("Ni II", 1751.),
        ("Si II", 1808.),
        ("Al III", 1854.),
        ("Al III", 1862.),
        ("Zn II / Mg I", 2026.),
        ("Cr II", 2056.),
        ("Zn II / Cr II", 2062.),
        ("Cr II", 2066.),
        ("Fe II", 2249.),
        ("Fe II", 2260.),
        ("Fe II", 2344.),
        ("Fe II", 2374.),
        ("Fe II", 2382.),
    ]

    # Plotting the stacked spectra
    plt.ioff()
    print("[INFO] Plotting the median stacked spectra...\n")
    for stack, category in [(conf_stack_abs, "confirmed_abs"), (conf_stack_em, "confirmed_em"), (unsu_stack, "unsure"), (reje_stack, "rejected")]:
        fig, axes = plt.subplots(9, 1, figsize=(12, 15), sharex=False)
        for ax, (wmin, wmax) in zip(axes, wavelength_windows):
            mask = (rest_grid >= wmin) & (rest_grid <= wmax) & np.isfinite(stack)
            x, y = rest_grid[mask], stack[mask]
            ax.plot(x, y, color="black", lw=.8)
            ax.axhline(y=1., color="gray", ls="--", lw=.8)
            for label, wavelength in metal_lines:
                if wmin <= wavelength <= wmax:
                    yline = np.interp(wavelength, x, y)
                    ax.vlines(wavelength, ymin=0., ymax=yline-.05, color="tab:blue", lw=.8)
                    ax.text(wavelength, .02, label, rotation=90, color="tab:blue", fontsize=7, ha="right", va="bottom", transform=ax.get_xaxis_transform())
            ax.set_xlim(wmin, wmax)
            ax.set_ylim(max(0, np.nanmin(y) - .15), np.nanmax(y) + .05)
        axes[-1].set_xlabel(r"Rest-frame wavelength [$\AA$]")
        fig.supylabel("Normalized median flux density", x=0.02)
        save_dir = Path(SPECTRA_PLOTS_FOLDER) / "absorption_stacks/figures"
        save_dir.mkdir(parents=True, exist_ok=True)
        plt.tight_layout()
        fig.savefig(save_dir / f"{category}_median_stack.png", dpi=200)
        plt.close(fig)

    return

#
def median_stack(spectra : list[SpectrumRecord], abs_redshifts : list[float], rest_grid : np.ndarray, composite_wave : np.ndarray, composite_flux : np.ndarray, norm_window : tuple[float] = (1450.,1500.)) -> tuple[np.ndarray]:
    """"""

    normalized_spectra = []

    # Interpolate the composite onto the stacking grid
    composite = np.interp(rest_grid, composite_wave, composite_flux, left=np.nan, right=np.nan)

    # Normalization window
    norm_mask = ((rest_grid >= norm_window[0]) & (rest_grid <= norm_window[1]) & np.isfinite(composite) & (composite > 0))
    
    # Looping over the quasar spectra
    for spectrum, zabs in zip(spectra, abs_redshifts):
        # Shift wavelength to absorber rest frame
        rest_wave = spectrum.wavelength / (1 + zabs)
        # Interpolate observed flux onto the common grid
        flux = np.interp(rest_grid, rest_wave, spectrum.flux * (1. + zabs), left=np.nan, right=np.nan)
        # Mask invalid pixels using inverse variance
        ivar = np.interp(rest_grid, rest_wave, spectrum.ivar, left=0, right=0)
        flux[ivar <= 0] = np.nan
        flux[~np.isfinite(flux)] = np.nan
        # Divide by the reference composite spectrum
        normalized = flux / composite
        # Determine individual normalization factor
        valid = norm_mask & np.isfinite(normalized)
        if np.sum(valid) < 10:
            continue
        norm_factor = np.nanmedian(normalized[valid])
        if not np.isfinite(norm_factor) or norm_factor <= 0:
            continue
        # Final normalized spectrum
        normalized /= norm_factor
        normalized_spectra.append(normalized)
    
    # Convert to a 2D array
    normalized_spectra = np.asarray(normalized_spectra)
    # Number of contributing spectra at each wavelength
    ncontrib = np.sum(np.isfinite(normalized_spectra), axis=0)
    # Median stack
    stack = np.nanmedian(normalized_spectra, axis=0)

    return stack, ncontrib

# 
def compute_stacked_spectra(data : pd.DataFrame, output_folder : str) -> tuple[list[tuple[str, np.ndarray, np.ndarray]], np.ndarray]:
    """"""
    
    # Creating the cache directory
    cache_dir = Path(output_folder) / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Defining the cache file
    cache_file = cache_dir / "stacked_spectra.npz"

    # Checking whether a cached version already exists
    if cache_file.exists():
        print("[INFO] Loading stacked spectra from cache...")

        # Loading cached arrays
        with np.load(cache_file) as cache:
            rest_grid = cache["rest_grid"]
            stacks = [
                ("Raw", cache["raw_flux"], cache["raw_err"]),
                ("Inverse variance weighted", cache["ivar_weighted_flux"], cache["ivar_weighted_err"]),
                ("Mean", cache["mean_flux"], cache["mean_err"]),
                ("Median", cache["med_flux"], cache["med_err"]),
            ]

    # If there are no cached version
    else:
        print("[INFO] Computing stacked spectra (this may take some time)...")

        # Creating a wavelength grid with a constant velocity step (i.e. constant pixel size in speed (5 km/s))
        rest_grid = wl_grid_const_speed(800., 2500., 5.)

        # Initializing the lists of the spectra fluxes and inverse variances
        fluxes = []
        ivars = []

        # Looping over the table to plot the stacked spectrum
        for _, row in tqdm(data.iterrows(), total=len(data), desc="Retrieving spectra data for stacking", unit="spectra"):

            # Loading the spectrum
            spectrum = load_spectrum_from_filename(row[ColNames.FILENAME])

            # Converting the wavelength and flux to rest frame of the absorber
            wave_rest = spectrum.wavelength / (1 + row[ColNames.Z])

            # Interpolating the spectrum flux and inverse variance to the common grid
            flux_interp = np.interp(rest_grid, wave_rest, spectrum.flux * (1 + row[ColNames.Z]), left=np.nan, right=np.nan)
            ivar_interp = np.interp(rest_grid, wave_rest, spectrum.ivar / (1 + row[ColNames.Z])**2, left=0, right=0)

            # Appending the flux  and inverse variance rebinned on the common grid to their respective list
            fluxes.append(flux_interp)
            ivars.append(ivar_interp)
            
        # Converting the fluxes, inverse variances and continua lists into numpy arrays for easier handling
        fluxes = np.asarray(fluxes)
        ivars  = np.asarray(ivars)
        
        # Creating useful masks for easier handling
        valid = np.isfinite(fluxes) & (ivars > 0)
        n_valid = np.sum(valid, axis=0)

        # Computing the raw stack flux (sum of all the fluxes)
        raw_flux = np.nansum(np.where(valid, fluxes, np.nan), axis=0)
        # Computing the raw stack variance
        vars = np.divide(1., np.where(valid, ivars, np.nan), out=np.zeros_like(ivars), where=valid)
        raw_var = np.sum(vars, axis=0)
        # Computing the raw stack error from the variance
        raw_err = np.sqrt(raw_var)

        # Computing the inverse variance summed stack
        ivar_sum = np.sum(vars, axis=0)
        # Computing the inverse variance weighted stacked flux
        ivar_weighted_flux = np.sum(fluxes * vars, axis=0) / ivar_sum
        # Computing the inverse variance weighted stacked error
        ivar_weighted_err = np.sqrt(np.divide(1.0, ivar_sum, out=np.full_like(ivar_sum, np.nan), where=ivar_sum > 0))

        # Computing the mean stack flux (mean of all the fluxes)
        mean_flux = np.nanmean(fluxes, axis=0)
        # Computing the mean stack variance
        mean_var = np.sum(vars, axis=0) / (n_valid**2)
        # Computing the mean stack error from the variance
        mean_err = np.sqrt(mean_var)

        # Computing the median stack flux (median of all the fluxes)
        med_flux = np.nanmedian(fluxes, axis=0)
        # Computing the median absolute deviation to use as a proxy for the variance
        mad = np.nanmedian(np.abs(fluxes - med_flux), axis=0)
        # Computing the median stack error from the variance
        med_err = 1.4826 * mad / np.sqrt(np.maximum(n_valid, 1))

        # Creating a list of tuple containing the name of the stack, the flux and the error associated for plotting
        stacks = [
            ("Raw", raw_flux, raw_err),
            ("Inverse variance weighted", ivar_weighted_flux, ivar_weighted_err),
            ("Mean", mean_flux, mean_err),
            ("Median", med_flux, med_err),
        ]

        # Saving the results to cache
        print("[INFO] Saving stacked spectra to cache...")

        np.savez_compressed(
            cache_file,
            rest_grid=rest_grid,
            raw_flux=raw_flux,
            raw_err=raw_err,
            ivar_weighted_flux=ivar_weighted_flux,
            ivar_weighted_err=ivar_weighted_err,
            mean_flux=mean_flux,
            mean_err=mean_err,
            med_flux=med_flux,
            med_err=med_err,
        )

    # Retrun the stacked spectra to the calling function
    return stacks, rest_grid

# Function to create a stacked spectrum of the provided spectra
def plot_stacked_spectra(data : pd.DataFrame, output_folder : str, profile_name : str) -> None:
    """
    This function creates a stacked spectrum of the provided spectra using different 
    stacking methods (raw, inverse variance weighted, mean, and median). The stacked
    spectrum is then plotted in different wavelength windows for better visualisation 
    of the metal lines and comparison with the synthetic H₂ profile used for the 
    cross-correlation analysis.

    :param data: A pandas DataFrame containing the spectra data to be stacked.
    :type data: pd.DataFrame
    :param output_folder: The folder where the stacked spectrum plots will be saved.
    :type output_folder: str
    :param profile_name: The name of the synthetic profile used for the cross-correlation analysis.
    :type profile_name: str
    """

    # Inform user
    print("\n[INFO] Plotting stacked spectrum using different methods...")

    # Computing the stacked spectra
    stacks, rest_grid = compute_stacked_spectra(data, output_folder)

    # Update output folder
    output_folder += "/figures/"

    # Turn off interactive mode to prevent visual artifacts
    plt.ioff()
    # Update plot settings
    settings["ytick.right"] = True
    settings["xtick.top"]   = True
    plt.rcParams.update(**settings)

    # Inform user
    print("\n[INFO] Plotting stacked spectrum...")

    # Retrieving the synthetic profile corresponding to the provided profile name
    profile = ProfileManager.get(profile_name)

    # Looping over the stacks computed for plotting the resulting spectrum, with the corresponding metal lines
    for name, flux, err in tqdm(stacks, total=len(stacks), desc="Plotting stacked spectrum", unit="stacks"):

        # Computing the the continuum of the stacked spectrum using the associated function
        continuum = compute_constant_continuum(rest_grid, flux, err, 0.0)

        # Initialize figure
        _, ax = plt.subplots(figsize=(24,10))

        # Plotting the raw stacked spectrum
        plt.plot(rest_grid, flux, color="k", alpha=0.2, label="Unsmoothed stacked spectrum")        
        # Overplot the smoothed stacked spectrum (raw stacked spectrum convolved with a 1D Gaussian Kernel using astropy.convolution)
        plt.plot(rest_grid, convolve(flux, Gaussian1DKernel(3)), color="k", label="Smoothed stacked spectrum")

        # Setting the axis labels
        plt.xlabel(r"Rest-frame wavelength $(\AA)$")
        plt.ylabel(r"$f_{\lambda}\ [10^{-17}\ erg\ s^{-1}\ cm^{-2}\ \AA^{-1}]$")
        
        # Displaying the information about the number of spectra stacked
        ax.text(0.02, 0.05, f"N = {len(data)} spectra", transform=ax.transAxes, fontsize=16, va='top')
        # Adding legend
        plt.legend(loc="lower right", fontsize=10)
        # Adding a grid
        plt.grid(True, alpha=0.1)

        # Defining the list of windows to plot for better visualisation of the lines
        windows = [
            ("Metal Window", 1240, 1390),
            ("Metal Window", 1390, 1540),
            ("Metal Window", 1540, 1690),
            ("Metal Window", 1690, 1840),
            ("Metal Window", 1840, 1990),
            ("Metal Window", 1990, 2140),
            ("Metal Window", 2140, 2290),
            ("Metal Window", 2290, 2440),
            ("CII Lines Window", 1330, 1340),
            ("Correlation Window", 1010, 1135),
        ]

        # Lopping over the windows
        for window, xmin, xmax in windows:

            # Defining the mask for the current window
            mask_window = (rest_grid >= xmin) & (rest_grid <= xmax)

            # If the current window contains the correlation window
            if window == "Correlation Window":

                # Compute masks for H₂ absorption features and synthetic profile
                mask_data, _, h2_synthetic_flux_rebinned = compute_h2_absorption_masks(rest_grid, 0.0, profile, np.zeros_like(rest_grid))
                # Overplot the synthetic profile used for the cross-correlation analysis
                plt.plot(rest_grid, continuum*h2_synthetic_flux_rebinned, alpha=0.5, color="b", label=rf"$H_{{2}}$ profile used for fitting")
                # Overplot absorption features used for the cross-correlation analysis
                plt.scatter(rest_grid[mask_data], continuum*h2_synthetic_flux_rebinned[mask_data], alpha=0.3, color="blue", s=10)
                # Overplot the associated complete synthetic profile for comparaison
                complete_profile = profile.get_complete_profile()
                _, _, h2_synthetic_flux_rebinned_complete = compute_h2_absorption_masks(rest_grid, 0.0, complete_profile, np.zeros_like(rest_grid))
                plt.plot(rest_grid, continuum*h2_synthetic_flux_rebinned_complete, alpha=0.5, color="green", label=rf"Complete $H_{{2}}$ profile")

                # Setting the corresponding y-axis range
                plt.ylim(np.nanmin(flux[mask_data])-0.15*continuum, np.nanmax(flux[mask_data])+0.08*continuum)
                # Updating the legend
                plt.legend(loc="lower right", fontsize=10)

            # Else, setting a personalized y-axis range for better visualisation of the metal lines
            else:
                # Computing the finite flux values in the current window
                finite_flux = flux[mask_window & np.isfinite(flux)]
                # If there are no finite flux values in the current window, skip to the next window to avoid errors when setting the y-axis limites
                if len(finite_flux) == 0:
                    continue
                # Establishing the y-axis limits with a margin of 10% of the flux range in the current window for better visualisation
                ymin = np.min(finite_flux)
                ymax = np.max(finite_flux)
                margin = 0.1 * (ymax - ymin)
                plt.ylim(ymin - margin, ymax + 2. * margin)

                # If the current window needs metal lines labelling
                if window not in ["Correlation Window", "CII Lines Window"]:
                    # Calling the function to plot the metal absorption lines labels on the plot
                    plot_metal_lines(ax, rest_grid, flux, xmin, xmax, ymin, ymax)
            
            # Setting the corresponding x-axis range for the current window
            plt.xlim(xmin, xmax)

            # Setting the plot title
            plt.title(f"{window}\n"+rf"{xmin}-{xmax} $\AA$")

            # Saving the figure
            output_file = os.path.join(output_folder, f"{"-".join(name.lower().split(" "))}/{xmin}-{xmax}_{"-".join(window.lower().split(" "))}.png")
            os.makedirs(os.path.dirname(output_file), exist_ok=True)
            plt.savefig(output_file, dpi=300)

            # Inform user
            tqdm.write(f"[INFO] {name} stacked spectrum saved in `{output_file}`")

        # Closing figure
        plt.close()

    # Return to the main function
    return

# Function to plot the metal lines labels on the stacked spectrum plot
def plot_metal_lines(ax : plt.Axes, wavelength : np.ndarray, flux : np.ndarray, xmin : float, xmax : float, ymin : float, ymax : float) -> None:
    """
    This function plots the metal lines labels on the stacked spectrum plot. 
    It retrieves the metal lines of interest from the line list of the VoigtFit 
    package, filters them based on the provided wavelength range, and then 
    annotates the plot with the corresponding labels.

    :param ax: The matplotlib Axes object on which to plot the metal lines labels.
    :type ax: plt.Axes
    :param wavelength: The wavelength array of the stacked spectrum.
    :type wavelength: np.ndarray
    :param flux: The flux array of the stacked spectrum.
    :type flux: np.ndarray
    :param xmin: The minimum wavelength of the current window.
    :type xmin: float
    :param xmax: The maximum wavelength of the current window.
    :type xmax: float
    :param ymin: The minimum flux value of the current window.
    :type ymin: float
    :param ymax: The maximum flux value of the current window.
    :type ymax: float
    :return: None
    """
    
    # List of the metal lines of interest for the analysis
    lines = [
        "SII_1250",   "SII_1253",  "SII_1259",  "SiII_1260", "CI_1277",
        "OI_1302",    "SiII_1304", "NiII_1317", "CI_1328",   "CII_1334", 
        "CIIa_1335.7","NiII_1370", "SiIV_1393", "SiIV_1402", "NiII_1454", 
        "SiII_1526",  "CIV_1548",  "CIV_1550",  "CI_1560",   "FeII_1608", 
        "FeII_1611",  "CI_1656",   "AlII_1670", "NiII_1709", "NiII_1741", 
        "NiII_1751",  "SiII_1808", "AlIII_1854","AlIII_1862","ZnII_2026", 
        "MgI_2026",   "CrII_2056", "ZnII_2062", "CrII_2062", "CrII_2066", 
        "FeII_2249",  "FeII_2260", "FeII_2344", "FeII_2374", "FeII_2382",
    ]

    # Initializing the dictionnary containing the name of the ion as key and the wavelength of the corresponding line as value for the lines of the ions of interest
    metal_lines = {}

    # Looping over the database of lines
    for row in lineList:
        # If the line transition is in the list of lines of interest and if the line wavelength is in the current window, adding it to the metal lines dictionnary for labelling on the plot
        if row["trans"] in lines:
            # If the line wavelength is in the current window, adding it to the metal lines dictionnary for labelling on the plot
            if xmin <= row["l0"] <= xmax:
                metal_lines[row["trans"]] = row["l0"]
    
    # Regrouping the lines by wavelength
    grouped = defaultdict(list)
    for label, wave in metal_lines.items():
        grouped[label.split("_")[1]].append((label, wave))
    
    # Initializing the dictionnary containing the merged metal lines
    merged_lines = {}
    # Looping over the grouped lines to merge the lines with a similar wavelength together
    for wave, items in grouped.items():
        # If it is a single line, keep it as it is
        if len(items) == 1:
            # Unpacking the label and wavelength of the line
            label, wave = items[0]
            # Adding the line to the merged lines dictionnary
            merged_lines[label] = wave
        # If there are multiple lines with a similar wavelength, merge them together
        else :
            # Retrieving the labels and wavelengths of the lines to merge
            labels = [item[0].split("_")[0] for item in items]
            waves = [item[1] for item in items]
            # Computing the mean wavelength of the lines to merge
            merged_wave = np.mean(waves)
            # Creating a merged label
            merged_label = " / ".join(sorted(set(labels))) + f"_{merged_wave:.1f}"
            # Adding the merged line to the dictionnary
            merged_lines[merged_label] = merged_wave

    # Looping over the metal lines retrieved to plot their labels on the spectrum
    for label, wave in merged_lines.items():
        # Computing the y position of the label using the flux array at the given wavelength
        mask = np.abs(wavelength - wave) <= 2.
        local = flux[mask & np.isfinite(flux)]
        y_base = np.nanmax(local) - .05*(ymax-ymin) if len(local) > 0 else ymax
        # Labelling the line with an arrow
        ax.annotate(label.split("_")[0], xy=(wave, y_base), xytext=(wave, y_base + .1*(ymax-ymin)), rotation=90, ha="center", va="bottom", fontsize=12, arrowprops=dict(arrowstyle="-", color="k", lw=.5))

    # Return to the main function
    return

# Function to create different stacked spectra from the analysis results
def spectra_stacker(mode : str = Modes.ALL, thresholds_dict : dict = {}) -> None:
    """
    This function creates the stacked spectra from the analysis results 
    using the provided mode and thresholds. It retrieves the analysis results, 
    loads the synthetic H₂ profiles, and computes the stacked spectra for 
    different stacking methods (raw, inverse variance weighted, mean, and 
    median). The resulting stacked spectra are then plotted and saved in 
    the specified output folder.

    :param mode: The mode of the analysis results to retrieve (default is `Modes.ALL`).
    :type mode: str
    :param thresholds_dict: A dictionary containing the thresholds for the analysis results (default is an empty dictionary).
    :type thresholds_dict: dict
    :return: None
    """

    # Loading cross-correlation analysis results
    AnalysisResults.load_results()
    # Loading synthetic H₂ profiles
    ProfileManager.load_all()

    # Retrieving the table
    table = AnalysisResults.results_survey(mode=mode, profile_name="all", thresholds_dict=thresholds_dict,)

    # Define folderpath using the mode and thresholds
    folderpath = f"{SPECTRA_PLOTS_FOLDER}stacked/{mode}"
    # Adding thresholds
    for key, value in thresholds_dict.items():
        # Skipping None values
        if value == (None, None):
            continue
        # Updating folderpath
        folderpath += f"_{COLUMN_FILE_LABELS[key]}-{value[0]}-{value[1]}"

    # Calling the function computing and plotting the stacked spectra from the selection
    plot_stacked_spectra(table, folderpath, profile_name="h2_profile_res-2650.0_ntot-20.0_J-0-1_Texc-75.0_b-3.0_pix-5.0")
