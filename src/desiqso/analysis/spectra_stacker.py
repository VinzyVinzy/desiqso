"""
This module contains functions to create and plot stacked spectra from a set of individual spectra.
"""

# Packages import
import matplotlib.pyplot as plt
import numpy as np
import os
from pathlib import Path
from tqdm import tqdm

# Local imports
from src.desiqso.data.sample import load_search_sample_table
from src.desiqso.analysis.absorption import build_cnst_speed_wl_grid
from src.desiqso.config import (settings, SPECTRA_PLOTS_FOLDER, COMPOSITE_SPECTRA_FILE, COMPOSITE_SPECTRA_FIGURES_FOLDER,)
from src.desiqso.constants import (Col, ColNames, Categories,)
from src.desiqso.data.loader import load_spectrum_from_filename
from src.desiqso.data.spectroscopy import load_atom
from src.desiqso.models.spectrum import SpectrumRecord

# Do not show numpy warnings (neccessary for the VoigtFit package)
import warnings
warnings.filterwarnings("ignore",
    message="Input line 1 contained no data.*",
    category=UserWarning
)

# Function to build the composite quasar spectra for our different sample 
def build_composite_spectra(visualize : bool = False) -> None:
    """
    This function builds the composite quasar spectra for different samples: confirmed, confirmed with leaking Lyman-alpha emission and complete search sample. The built composite spectra are saved in the `COMPOSITE_SPECTRA_FILE` file, with their corresponding number of contributing spectra at each pixel.

    Parameters:
        visualize (bool): If True, the function will also generate and save plots of the composite spectra for different wavelength windows. Defaults to False.
    """

    # Creating the cache file
    cache_file = Path(COMPOSITE_SPECTRA_FILE)
    cache_file.parent.mkdir(parents=True, exist_ok=True)

    # Checking whether a cached version already exists
    if cache_file.exists():
        print("\n[INFO] Loading stacked spectra from cache...\n")
        with np.load(cache_file) as cache:
            rest_grid = cache["rest_grid"]
            conf_stack = cache["conf_stack"]
            conf_ncontrib = cache["conf_ncontrib"]
            leak_stack = cache["leak_stack"]
            leak_ncontrib = cache["leak_ncontrib"]
            sear_stack = cache["sear_stack"]
            sear_ncontrib = cache["sear_ncontrib"]
    # If there are no cached version, build the composite spectra
    else:
        print("\n[INFO] Building composite spectra...\n")

        data = load_search_sample_table()
        conf = data[Col.CATEGORY].isin([Categories.CONFIRMED])
        leak = conf & (data[Col.F_LEAK] > .03)
        sear = data[Col.CATEGORY].isin([Categories.OTHER])

        # Creating a common rest-frame wavelength grid, with a constant velocity pixel size
        rest_grid = build_cnst_speed_wl_grid(800., 2500., 5.)

        # Reference wavelength interval for constant rescaling
        ref_wave = [2000., 2040.]

        # Initialising accumulation arrays
        conf_flux_sum = np.zeros_like(rest_grid)
        conf_ncontrib = np.zeros_like(rest_grid, dtype=int)
        leak_flux_sum = np.zeros_like(rest_grid)
        leak_ncontrib = np.zeros_like(rest_grid, dtype=int)
        sear_flux_sum = np.zeros_like(rest_grid)
        sear_ncontrib = np.zeros_like(rest_grid, dtype=int)

        # Looping over the table to plot the stacked spectrum
        for _, row in tqdm(data.iterrows(), total=len(data), desc="Retrieving spectra data for building composite", unit="spectra"):

            # Loading the spectrum
            spectrum = load_spectrum_from_filename(row[Col.FILENAME])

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
            if leak.loc[row.name]:
                leak_flux_sum[valid_interp] += flux_interp[valid_interp]
                leak_ncontrib[valid_interp] += 1 
            if sear.loc[row.name]:
                sear_flux_sum[valid_interp] += flux_interp[valid_interp]
                sear_ncontrib[valid_interp] += 1           

        # Computing the arithmetic means
        conf_stack = np.divide(conf_flux_sum, conf_ncontrib, out=np.full_like(conf_flux_sum, np.nan), where=(conf_ncontrib > 0))
        leak_stack = np.divide(leak_flux_sum, leak_ncontrib, out=np.full_like(leak_flux_sum, np.nan), where=(leak_ncontrib > 0))
        sear_stack = np.divide(sear_flux_sum, sear_ncontrib, out=np.full_like(sear_flux_sum, np.nan), where=(sear_ncontrib > 0))

        # Saving the results
        np.savez_compressed(
            cache_file,
            rest_grid=rest_grid,
            conf_stack=conf_stack,
            conf_ncontrib=conf_ncontrib,
            leak_stack=leak_stack,
            leak_ncontrib=leak_ncontrib,
            sear_stack=sear_stack,
            sear_ncontrib=sear_ncontrib
        )
        print(f"\n[INFO] Composite spectra saved to {cache_file}\n")

    # If the user requested to visualize the results, generate the plots
    if visualize:
        print("\n[INFO] Plotting the generated composite spectra for visualization...\n")

        # Creating the figures directory
        figures_dir = Path(COMPOSITE_SPECTRA_FIGURES_FOLDER)
        figures_dir.mkdir(parents=True, exist_ok=True)

        # Turn off interactive mode to prevent visual artifacts and update plot settings
        plt.ioff()
        settings["ytick.right"] = True
        settings["xtick.top"]   = True
        plt.rcParams.update(**settings)

        # Initializing dictionaries
        spectra = {
            "Confirmed": conf_stack,
            rf"Leaking Ly-$\alpha$" : leak_stack,
            "Search sample": sear_stack,
        }
        ncontrib = {
            "Confirmed": conf_ncontrib,
            rf"Leaking Ly-$\alpha$" : leak_ncontrib,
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
            "Confirmed"     : "green",
            rf"Leaking Ly-$\alpha$" : "red",
            "Search sample" : "tab:blue",
        }
        alphas = {
            "Confirmed"     : 1.,
            rf"Leaking Ly-$\alpha$" : .8,
            "Search sample" : .5,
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

# Function to build a serie of absorption stacks for multiple sample with diverse methods
def build_absorption_stacks() -> None:
    """
    This function builds a series of absorption stacks for different samples: confirmed, unsure, rejected, and confirmed with leaking Lyman-alpha emission. The built absorption stacks are saved in the `{SPECTRA_PLOTS_FOLDER}/absorption_stacks/cache/h2_build_abs_stacks.npz` file, with their corresponding number of contributing spectra at each pixel.

    This function also plots the resulting absorption stacks for visualization in different windows with a selection of metal absorption lines, saving the plots to the `{SPECTRA_PLOTS_FOLDER}/absorption_stacks/figures/` directory.
    """

    # Cache directory
    cache_dir = Path(SPECTRA_PLOTS_FOLDER) / "absorption_stacks/cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "abs_stacks.npz"

    # Check whether the cache exists
    if cache_file.exists():
        print("\n[INFO]Loading cached median stacks...\n")
        with np.load(cache_file) as cache:
            rest_grid = cache["rest_grid"]
            conf_stack_abs = cache["conf_stack_abs"]
            conf_abs_ncontrib = cache["conf_abs_ncontrib"]
            conf_mean_stack_abs = cache["conf_mean_stack_abs"]
            conf_mean_abs_ncontrib = cache["conf_mean_abs_ncontrib"]
            conf_stack_em = cache["conf_stack_em"]
            conf_em_ncontrib = cache["conf_em_ncontrib"]
            conf_mean_stack_em = cache["conf_mean_stack_em"]
            conf_mean_em_ncontrib = cache["conf_mean_em_ncontrib"]
            unsu_stack = cache["unsu_stack"]
            unsu_ncontrib = cache["unsu_ncontrib"]
            reje_stack = cache["reje_stack"]
            reje_ncontrib = cache["reje_ncontrib"]
            leak_mean_stack_abs = cache["leak_mean_stack_abs"]
            leak_mean_abs_ncontrib = cache["leak_mean_abs_ncontrib"]
            leak_mean_stack_em = cache["leak_mean_stack_em"]
            leak_mean_em_ncontrib = cache["leak_mean_em_ncontrib"]
    # If there are no cached spectra
    else:
        print("\n[INFO] Computing median stacks...\n")
        # Loading the quasar composite spectrum from our search sample
        comp_file = Path(COMPOSITE_SPECTRA_FILE)
        if comp_file.exists():
            print("\n[INFO] Loading composite spectrum from cache...\n")
            with np.load(comp_file) as cache:
                composite_wave = cache["rest_grid"]
                composite_flux = cache["sear_stack"]
        else:
            print("\n[ERROR] No composite spectrum found for continuum normalization...\n")
            os._exit(1)
       
        # Loading the data
        data = load_search_sample_table()
        conf = data[data[Col.CATEGORY].isin([Categories.CONFIRMED])].copy()
        unsu = data[data[Col.CATEGORY].isin([Categories.UNSURE])].copy()
        reje = data[data[Col.CATEGORY].isin([Categories.REJECTED])].copy()
        leak = data[(data[Col.CATEGORY].isin([Categories.CONFIRMED])) & (data[Col.F_LEAK] > 0.03)].copy()
        
        # Creating a common rest-frame wavelength grid, with a constant velocity pixel size
        rest_grid = build_cnst_speed_wl_grid(800., 2500., 20.)

        # Extract spectra and absorbers
        conf_spectra = [load_spectrum_from_filename(spectrum) for spectrum in conf[ColNames.FILENAME]]
        conf_zabs = conf[ColNames.Z].tolist()
        conf_zem = conf[ColNames.QSO_Z].tolist()
        unsu_spectra = [load_spectrum_from_filename(spectrum) for spectrum in unsu[ColNames.FILENAME]]
        unsu_zabs = unsu[ColNames.Z].tolist()
        reje_spectra = [load_spectrum_from_filename(spectrum) for spectrum in reje[ColNames.FILENAME]]
        reje_zabs = reje[ColNames.Z].tolist()
        leak_spectra = [load_spectrum_from_filename(spectrum) for spectrum in leak[ColNames.FILENAME]]
        leak_zabs = leak[ColNames.Z].tolist()
        leak_zem = leak[ColNames.QSO_Z].tolist()

        # Confirmed median stack using absorption redshift
        conf_stack_abs, conf_stack_abs_err, conf_abs_ncontrib = build_abs_stack(conf_spectra, conf_zabs, rest_grid, composite_wave, composite_flux)
        # Confirmed mean stack using absorption redshift
        conf_mean_stack_abs, conf_mean_stack_abs_err, conf_mean_abs_ncontrib = build_abs_stack(conf_spectra, conf_zabs, rest_grid, composite_wave, composite_flux, mode="mean")
        # Confirmed median stack using emission redshift
        conf_stack_em, conf_stack_em_err, conf_em_ncontrib = build_abs_stack(conf_spectra, conf_zem, rest_grid, composite_wave, composite_flux)
        # Confirmed mean stack using emission redshift
        conf_mean_stack_em, conf_mean_stack_em_err, conf_mean_em_ncontrib = build_abs_stack(conf_spectra, conf_zem, rest_grid, composite_wave, composite_flux, mode="mean")
        # Unsure stack
        unsu_stack, unsu_stack_err, unsu_ncontrib = build_abs_stack(unsu_spectra, unsu_zabs, rest_grid, composite_wave, composite_flux)
        # Rejected stack
        reje_stack, reje_stack_err, reje_ncontrib = build_abs_stack(reje_spectra, reje_zabs, rest_grid, composite_wave, composite_flux)
        # Leaking Lyman alpha mean stack using emission redshift
        leak_mean_stack_em, leak_mean_stack_em_err, leak_mean_em_ncontrib = build_abs_stack(leak_spectra, leak_zem, rest_grid, composite_wave, composite_flux, mode="mean")
        # Leaking Lyman alpha mean stack using absorption redshift
        leak_mean_stack_abs, leak_mean_stack_abs_err, leak_mean_abs_ncontrib = build_abs_stack(leak_spectra, leak_zabs, rest_grid, composite_wave, composite_flux, mode="mean")

        # Save results
        np.savez_compressed(cache_file, rest_grid=rest_grid, 
                            conf_stack_abs=conf_stack_abs, conf_stack_abs_err=conf_stack_abs_err, conf_abs_ncontrib=conf_abs_ncontrib,
                            conf_mean_stack_abs=conf_mean_stack_abs, conf_mean_stack_abs_err=conf_mean_stack_abs_err, conf_mean_abs_ncontrib=conf_mean_abs_ncontrib,
                            conf_stack_em=conf_stack_em, conf_stack_em_err=conf_stack_em_err, conf_em_ncontrib=conf_em_ncontrib,
                            conf_mean_stack_em=conf_mean_stack_em, conf_mean_stack_em_err=conf_mean_stack_em_err, conf_mean_em_ncontrib=conf_mean_em_ncontrib,
                            unsu_stack=unsu_stack, unsu_stack_err=unsu_stack_err, unsu_ncontrib=unsu_ncontrib,
                            reje_stack=reje_stack, reje_stack_err=reje_stack_err, reje_ncontrib=reje_ncontrib,
                            leak_mean_stack_abs=leak_mean_stack_abs, leak_mean_stack_abs_err=leak_mean_stack_abs_err, leak_mean_abs_ncontrib=leak_mean_abs_ncontrib,
                            leak_mean_stack_em=leak_mean_stack_em, leak_mean_stack_em_err=leak_mean_stack_em_err, leak_mean_em_ncontrib=leak_mean_em_ncontrib,)
        print(f"[INFO] Stacks saved to {cache_file}\n")
    
    # Defining the wavelengths windows to plot
    wavelength_windows = [
#        (940., 1090.),
#        (1090., 1240.),
        (1240., 1390.),
        (1390., 1540.),
        (1540., 1690.),
        (1690., 1840.),
        (1840., 1990.),
        (1990., 2140.),
        (2140., 2290.),
        (2290., 2440.),
    ]
    
    # List of species whose metal lines are interesting
    line_species = ["SiII", "SiII*", "CI", "OI", "NiII", "CII", "CII*", "SiIV", "CIV", "FeII", "AlII", "AlIII", "ZnII", "MgI", "CrII", "H2J0", "H2J1", "SII"]
    atom = load_atom()
    # Collecting all transitions available
    candidates = []
    for species in line_species:
        for l0, f in zip(atom[species]["l"], atom[species]["f"]):
            candidates.append((species, l0, f))
    # Sorting the lines by oscillator strength, strongest first
    candidates.sort(key=lambda x: x[2], reverse=True)
    # Keeping only lines separated by at least 1 AA
    selected = []
    for species, l0, f in candidates:
        if all(abs(l0 - selected_l0) >= 1. for _, selected_l0, _ in selected):
            selected.append((species, l0, f))
    # Sorting the selected lines by wavelength
    selected.sort(key=lambda x: x[1])
    metal_lines = [(species, l0) for species, l0, _ in selected]

    # Plotting the stacked spectra
    plt.ioff()
    print("[INFO] Plotting the median stacked spectra...\n")
    parameters = [
        (conf_stack_abs, conf_abs_ncontrib,"confirmed_abs_median_stack"), 
        (conf_stack_em, conf_em_ncontrib, "confirmed_em_median_stack"), 
        (unsu_stack, unsu_ncontrib, "unsure_median_stack"), 
        (reje_stack, reje_ncontrib, "rejected_median_stack"), 
        (conf_mean_stack_abs, conf_mean_abs_ncontrib, "confirmed_abs_mean_stack"), 
        (conf_mean_stack_em, conf_mean_em_ncontrib, "confirmed_em_mean_stack"), 
        (leak_mean_stack_abs, leak_mean_abs_ncontrib, "leak_abs_mean_stack"), 
        (leak_mean_stack_em, leak_mean_em_ncontrib, "leak_em_mean_stack")
    ]
    for stack, ncontrib, category in parameters:
        fig, axes = plt.subplots(8, 1, figsize=(15, 13), sharex=False)
        for ax, (wmin, wmax) in zip(axes, wavelength_windows):
            mask = (rest_grid >= wmin) & (rest_grid <= wmax) & np.isfinite(stack)
            ax.text(0.95, 0.05, f"{np.median(ncontrib[mask]):.0f} spectra", transform=ax.transAxes, fontsize=8, color="gray")
            x, y = rest_grid[mask], stack[mask]
            ax.plot(x, y, color="black", lw=.8)
            ax.axhline(y=1., color="gray", ls="--", lw=.8)
            for label, wavelength in metal_lines:
                if wmin <= wavelength <= wmax:
                    yline = np.interp(wavelength, x, y)
                    ax.vlines(wavelength, ymin=0., ymax=yline-.05, color="tab:blue", lw=.8)
                    ax.text(wavelength, .02, label, rotation=90, color="tab:blue", fontsize=9, ha="right", va="bottom", transform=ax.get_xaxis_transform())
            ax.tick_params(axis="y", right=True, left=True, direction="in", length=10.,)
            ax.set_xlim(wmin, wmax)
            ax.set_ylim(max(0, np.nanmin(y) - .15), np.nanmax(y) + .05)
        axes[-1].set_xlabel(r"Rest-frame wavelength [$\AA$]")
        fig.supylabel("Normalized median flux density", x=0.02)
        save_dir = Path(SPECTRA_PLOTS_FOLDER) / "absorption_stacks/figures"
        save_dir.mkdir(parents=True, exist_ok=True)
        plt.tight_layout()
        fig.savefig(save_dir / f"{category}.png", dpi=200)
        plt.close(fig)

    # Returning to the main program
    return

# Function to build a single absorption stack for a given sample
def build_abs_stack(spectra : list[SpectrumRecord], abs_redshifts : list[float], rest_grid : np.ndarray, composite_wave : np.ndarray, composite_flux : np.ndarray, norm_window : tuple[float] = (1450.,1500.), mode : str = "median") -> tuple[np.ndarray, np.ndarray]:
    """
    This function builds a single absorption stack for a given sample of spectra, using either the median or mean stacking method. The spectra are normalized by a reference composite spectrum before stacking and by an individual normalization factor to constrain the flux values between 0 and 1.

    Parameters:
        spectra (list[SpectrumRecord]): List of quasar spectra from the sample to be stacked.
        abs_redshifts (list[float]): List of the redshifts corresponding to the absorption system found in each spectrum. Used to shift the wavelength to the absorber rest frame.
        rest_grid (np.ndarray): Array containing the rest-frame wavelength grid on which to build the stack.
        composite_wave (np.ndarray): Rest-frame wavelength array of the composite spectrum used for normalization.
        Composite_flux (np.ndarray): Flux array of the composite spectrum used for normalization.
        norm_window (tuple[float]): Wavelength interval used to compute the individual normalization factor for each spectrum of the provided sample. Defaults to (1450, 1500)Å.
        mode (str): The method used for building the stacked spectrum. Can be `mean` or `median`. Defaults to `median`.
    Returns:
        tuple[np.ndarray]: A tuple containing the array of the stacked flux corresponding to the provided `rest_grid` and the array containing the number of spectra contributing to each pixel of the final stack.
    """

    # Initializing the list of normalized spectra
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
    # Mean stack
    if mode == "mean":
        stack = np.nanmean(normalized_spectra, axis=0)
    # Median stack
    else:
        stack = np.nanmedian(normalized_spectra, axis=0)

    # Estimating bootstrap uncertainty for a median stack
    rng = np.random.default_rng(42)
    n_boot = 1000
    n_spec = normalized_spectra.shape[0]
    boot_stacks = np.full((n_boot, normalized_spectra.shape[1]), np.nan)
    for i in range(n_boot):
        # Resample whole spectra, preserving each spectrum's wavelength correlations
        idx = rng.integers(0, n_spec, size=n_spec)
        boot_stacks[i] = np.nanmedian(normalized_spectra[idx], axis=0)
    stack_err = np.nanstd(boot_stacks, axis=0, ddof=1)

    # Return the stacked flux and the number of contributing spectra at each pixel arrays
    return stack, stack_err, ncontrib
