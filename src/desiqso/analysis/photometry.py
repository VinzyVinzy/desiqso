"""
This module provides functions to perform synthetic photometry analysis on quasar spectra. It computes synthetic colors for a grid of quasar emission redshifts and visual extinctions using a composite spectrum. The computed synthetic colors are saved in cache files for future reference.
"""

# Packages import
import astropy.units as u
from matplotlib.colors import LogNorm
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
from pathlib import Path
import pickle
from scipy.interpolate import interp1d
from speclite.filters import load_filters
from tqdm import tqdm

# Local imports
from src.desiqso.config import (settings, PHOTOMETRY_ANALYSIS_FOLDER, PHOTOMETRY_FIGURES_FOLDER,)
from src.desiqso.constants import (Categories, Col, ColNames, MagColNames, Modes,)
from src.desiqso.data.loader import (load_spectrum_from_filename, load_composite_spectrum,)
from src.desiqso.data.sample import load_search_sample_table
from src.desiqso.models.dataset import AnalysisResults
from src.desiqso.utils.helpers import (compute_legacy_magnitude, smc_extinction_curve,)

# Function to compute synthetic photometry for a quasar using the VanedenBerk+01 and Selsing+16 combined composite spectrum
def quasar_synthetic_photometry(zem : float, Av : float, wave_rest : np.ndarray, flux_rest : np.ndarray) -> dict[str, float]:
    """
    Compute synthetic AB magnitudes and colors for a quasar using the Selsing+16 composite spectrum. The composite is attenuated by SMC dust at the quasar redshift, shifted to the observer frame, and integrated through the LSST-2016 g/r/i/z and WISE W1 filter.

    Parameters:
        zem (float): The quasar emission redshift.
        Av (float): The visual extinction to apply to the composite spectrum.
        wave_rest (np.ndarray): The rest-frame wavelength array of the composite spectrum in Å.
        flux_rest (np.ndarray): The rest-frame flux array of the composite spectrum in erg/s/cm²/Å.
    Returns:
        dict[str, float]: A dictionnary containing the emission redshift, the visual extinction, the synthetic g-band, r-band, i-band, z-band, and W1-band AB magnitudes, as well as the  synthetic colors.
    """

    # Check input parameters
    if not np.isfinite(zem) or zem < 0:
        raise ValueError(f"[ERROR] Invalid quasar emission redshift: {zem}. It must be a non-negative finite number.")
    if not np.isfinite(Av) or Av < 0:
        raise ValueError(f"[ERROR] Invalid visual extinction: {Av}. It must be a non-negative finite number.")

    # Check wavelength and flux arrays
    if len(wave_rest) < 2:
        raise ValueError(f"[ERROR] The composite spectrum does not contain enough valid data points after filtering.")
    if np.any(np.diff(wave_rest.value) <= 0):
        raise ValueError(f"[ERROR] The wavelength array is not strictly increasing after filtering.")
    if np.any(flux_rest < 0):
        raise ValueError(f"[ERROR] The composite spectrum contains negative flux values, which is not physically meaningful.")

    # Compute the extinction curve at each rest-frame wavelength
    tau = smc_extinction_curve(wave_rest)
    # Compute the attenuation factor for the given Av and apply it to the flux
    attenuation = 10 ** (-.4 * Av * tau)
    flux_att = flux_rest * attenuation

    # Redshift the spectrum into the observer frame
    wave_obs = wave_rest * (1. + zem)
    flux_obs = flux_att / (1. + zem)

    # Load the SDSS-2010 g/r/i/z and WISE W1 filters
    filters = load_filters("lsst2016-g", "lsst2016-r", "lsst2016-i", "lsst2016-z", "wise2010-W1")

    # Compute synthetic AB magnitudes through the filters
    flux = flux_obs * (u.erg / (u.s * u.cm**2 * u.AA)) # Ensure flux has correct units
    mags = filters.get_ab_magnitudes(flux, wave_obs)
    g_mag = float(mags["lsst-g"][0])
    r_mag = float(mags["lsst-r"][0])
    i_mag = float(mags["lsst-i"][0])
    z_mag = float(mags["lsst-z"][0])
    w1_mag = float(mags["wise2010-W1"][0])

    # Return the results as a dictionary
    return {"zem": zem, "Av": Av, "g_mag": g_mag, "r_mag": r_mag, "i_mag": i_mag, "z_mag": z_mag, "w1_mag": w1_mag, "g-r": g_mag - r_mag, "g-i": g_mag - i_mag, "g-z": g_mag - z_mag, "r-i": r_mag - i_mag, "r-z": r_mag - z_mag, "g-w1": g_mag - w1_mag, "r-w1" : r_mag - w1_mag, "i-w1" : i_mag - w1_mag, "z-w1": z_mag - w1_mag,}

# Function to perform the synthetic photometry analysis and save the results in cache files
def synthetic_photometry_analysis() -> None:
    """
    This function performs the synthetic photometry analysis. It computes synthetic colors for a grid of quasar emission redshifts and visual extinctions using a composite spectrum. The computed synthetic colors are saved in a cache file `{PHOTOMETRY_ANALYSIS_FOLDER}/synthetic_colors.pkl`.

    It then computes the synthetic magnitudes in the LSST-2016 g/r/i/z bands from the spectrum of each system in the parent sample and the corresponding WISE W1 magnitude from the catalogues. The synthetic colors (g-r) and (r-i) are then compared to the computed synthetic colors to fit the visual extinction and predict the optical colors (r-z) and infrared colors (r-W1).

    The results are saved in a pd.DataFrame containing all the colors, but also the fitted Av and the residuals of the optical and infrared colors. The DataFrame is saved in a cache file `{PHOTOMETRY_ANALYSIS_FOLDER}/synthetic_photometry_results.pk1`.
    """

    # Updating the matplotlib settings
    settings["xtick.top"] = True
    plt.rcParams.update(**settings)
    # Switching off the interactive mode to avoid displaying the plots during the execution of the program
    plt.ioff()

    # Load the composite spectrum
    wave_rest, flux_rest = load_composite_spectrum()

    # Define a grid of redshifts and visual extinctions
    redshifts = np.arange(2.6, 3.725, .025)
    extinctions = np.arange(.0, .375, .025)

    # List of available colors
    col_list = ["g-r", "g-i", "g-z", "g-w1", "r-i", "r-z", "r-w1"]

    # Defining the cache files for the synthetic photometry analysis results
    cache_file_pho = os.path.join(PHOTOMETRY_ANALYSIS_FOLDER, "synthetic_photometry_results.pk1")
    cache_file_col = os.path.join(PHOTOMETRY_ANALYSIS_FOLDER, "synthetic_colors.pkl")
    os.makedirs(PHOTOMETRY_ANALYSIS_FOLDER, exist_ok=True)
    os.makedirs(PHOTOMETRY_FIGURES_FOLDER, exist_ok=True)
    # If the cache files exist, load the cached results
    if os.path.exists(cache_file_pho) and os.path.exists(cache_file_col):
        print("\n[INFO] Loading existing synthetic photometry analysis results from cache...\n")
        data = pd.read_pickle(cache_file_pho)
        with open(cache_file_col, "rb") as file:
            colors = pickle.load(file)
    # Else, perform the synthetic photometry analysis and save the results to the cache files
    else:
        print("\n[INFO] Computing synthetic photometry...\n")

        # Initialize dictionaries to store the results
        colors = {col:np.full((len(redshifts), len(extinctions)), np.nan) for col in col_list}

        # Loop over the grid of redshifts and visual extinctions
        for i, zem in tqdm(enumerate(redshifts), desc="Looping over redshift values", unit=" redshifts", total=len(redshifts)):
            for j, Av in enumerate(extinctions):
                # Compute synthetic photometry
                results = quasar_synthetic_photometry(zem, Av, wave_rest, flux_rest)
                # Store the results
                for col in col_list:
                    colors[col][i,j] = results[col]

        # Save the synthetic colors to a cache file
        with open(cache_file_col, "wb") as f:
            pickle.dump(colors, f)
        print("[INFO] Synthetic colors saved to cache.")

        # Loop over the colors and plot the results
        for col in col_list:
            fig, ax = plt.subplots(figsize=(10, 6))
            for i, Av in enumerate(extinctions):
                ax.plot(redshifts, colors[col][:,i], label=rf"$\mathrm{{A_V}}={Av:.2f}$")
            ax.set_xlabel(r"Quasar emission redshift $z_{\mathrm{em}}$")
            ax.set_ylabel(rf"Synthetic color ${col}$")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper left", fontsize=6, title="Visual extinction")
            path = os.path.join(PHOTOMETRY_FIGURES_FOLDER, "composite_colors_vs_redshift")
            os.makedirs(path, exist_ok=True)
            plt.savefig(f"{path}/{col}.png", dpi=300, bbox_inches="tight")
            plt.close(fig)

        # Loading the analysis results and magnitudes tables
        AnalysisResults.load_results(verbose=False)
        mag_table = AnalysisResults._magnitudes.copy()
        results_table = AnalysisResults._results.copy()
        # Selecting the parent sample table for the synthetic photometry analysis based on the quasar redshift and SNR thresholds
        max_qsoz = results_table.loc[results_table[ColNames.CATEGORY].isin([Categories.CONFIRMED, Categories.UNSURE]), ColNames.QSO_Z].max() + .2
        parent_table = AnalysisResults.results_survey(mode=Modes.ALL, profile_name="best", thresholds_dict={ColNames.SNR : (3.0, None), ColNames.QSO_Z : (2.6, max_qsoz)})
        # Merging the parent sample table with the magnitudes table to create a new table containing the relevant information for the synthetic photometry analysis
        merged_table = parent_table[[ColNames.FILENAME, ColNames.NAME, ColNames.CATEGORY, ColNames.QSO_Z]].merge(mag_table[[MagColNames.NAME, MagColNames.W1_FLUX, MagColNames.MW_TRANS_W1]], on=MagColNames.NAME, how="left")
        # Clipping out spectra that don't have infrared photometry
        data = merged_table[merged_table[MagColNames.W1_FLUX] > 0.001].copy()

        # Initializing columns containing the photometric measurements
        new_cols = ["g-r", "g-i", "g-z", "g-w1", "r-i", "r-z", "r-w1"]
        data[new_cols] = np.nan
        photometry_results = []

        # Load the LSST-2016 g/r/i/z and WISE W1 filters
        filters = load_filters("lsst2016-g", "lsst2016-r", "lsst2016-i", "lsst2016-z")

        # Iterating over the data
        for filename, w1_flux, mw_trans in tqdm(zip(data[ColNames.FILENAME], data[MagColNames.W1_FLUX], data[MagColNames.MW_TRANS_W1]), total=len(data), desc="[INFO] Computing photometry...", unit="spectra"):

            result = {}
            # Load the spectrum from the FITS file and compute the synthetic magnitudes using the speclite filters
            spectrum = load_spectrum_from_filename(filename)
            wave = spectrum.wavelength * (u.AA)
            flux = spectrum.flux * 1e-17 * (u.erg / (u.s * u.cm**2 * u.AA))
            mags = filters.get_ab_magnitudes(flux, wave)

            # Compute the WISE-W1 magnitude using the flux and the Milky Way transmission obtained in catalogues
            w1_mag = compute_legacy_magnitude(w1_flux, mw_trans)

            # Saving the results
            result["g-r"]  = float(mags["lsst-g"][0]) - float(mags["lsst-r"][0])
            result["g-i"]  = float(mags["lsst-g"][0]) - float(mags["lsst-i"][0])
            result["g-z"]  = float(mags["lsst-g"][0]) - float(mags["lsst-z"][0])
            result["g-w1"] = float(mags["lsst-g"][0]) - w1_mag
            result["r-i"]  = float(mags["lsst-r"][0]) - float(mags["lsst-i"][0])
            result["r-z"]  = float(mags["lsst-r"][0]) - float(mags["lsst-z"][0])
            result["r-w1"] = float(mags["lsst-r"][0]) - w1_mag
            photometry_results.append(result)

        # Adding the synthetic photometry results to the data table
        photometry_table = pd.DataFrame(photometry_results, index=data.index)
        data[new_cols] = photometry_table[new_cols]

        # Retrieve basic information from the data
        z = data[ColNames.QSO_Z].to_numpy()
        g_r = data["g-r"].to_numpy()
        synthetic_g_r = colors["g-r"]
        r_i = data["r-i"].to_numpy()
        synthetic_r_i = colors["r-i"]
        r_z = data["r-z"].to_numpy()
        synthetic_r_z = colors["r-z"]
        r_w1 = data["r-w1"].to_numpy()
        synthetic_r_w1 = colors["r-w1"]
        
        # Computing extinction-induced color variation
        delta_g_r = synthetic_g_r - synthetic_g_r[:, [0]]
        delta_r_i = synthetic_r_i - synthetic_r_i[:, [0]]
        delta_r_z = synthetic_r_z - synthetic_r_z[:, [0]]
        delta_r_w1 = synthetic_r_w1 - synthetic_r_w1[:, [0]]

        # Initializing the arrays containing the results
        Av_fit_g_r = np.full(len(data), np.nan)
        r_z_pred_g_r = np.full(len(data), np.nan)
        r_w1_pred_g_r = np.full(len(data), np.nan)
        Av_fit_r_i = np.full(len(data), np.nan)
        r_z_pred_r_i = np.full(len(data), np.nan)
        r_w1_pred_r_i = np.full(len(data), np.nan)

        # Looping over the data, fitting the extinction for each spectrum and computing the residual infrared color
        for i in tqdm(range(len(data)), desc="[INFO] Fitting extinction...", unit="spectra"):
            if not np.isfinite(z[i]):
                continue

            # Interpolating the synthetic colors at the quasar redshift
            optical_relation_g_r = interp1d(redshifts, delta_g_r, axis=0, bounds_error=False, fill_value=np.nan)(z[i])
            optical_relation_r_i = interp1d(redshifts, delta_r_i, axis=0, bounds_error=False, fill_value=np.nan)(z[i])
            optical_relation = interp1d(redshifts, delta_r_z, axis=0, bounds_error=False, fill_value=np.nan)(z[i])
            infrared_relation = interp1d(redshifts, delta_r_w1, axis=0, bounds_error=False, fill_value=np.nan)(z[i])

            # Fitting and predicting from (g-r)
            if np.isfinite(g_r[i]) and np.isfinite(optical_relation_g_r).all():
                if np.all(np.diff(optical_relation_g_r) > 0):
                    # Invert optical color relation to infer Av
                    Av_fit_g_r[i] = np.interp(g_r[i], optical_relation_g_r, extinctions, left=np.nan, right=np.nan)
                    if np.isfinite(Av_fit_g_r[i]):
                        # Predict (r-z) and (r-W1) colors
                        r_z_pred_g_r[i] = np.interp(Av_fit_g_r[i], extinctions, optical_relation)
                        r_w1_pred_g_r[i] = np.interp(Av_fit_g_r[i], extinctions, infrared_relation)
            # Fitting and predicting from (r-i)
            if np.isfinite(r_i[i]) and np.isfinite(optical_relation_r_i).all():
                if np.all(np.diff(optical_relation_r_i) > 0):
                    # Invert optical color relation to infer Av
                    Av_fit_r_i[i] = np.interp(r_i[i], optical_relation_r_i, extinctions, left=np.nan, right=np.nan)
                    if np.isfinite(Av_fit_r_i[i]):
                        # Predict (r-z) and (r-W1) colors
                        r_z_pred_r_i[i] = np.interp(Av_fit_r_i[i], extinctions, optical_relation)
                        r_w1_pred_r_i[i] = np.interp(Av_fit_r_i[i], extinctions, infrared_relation)

        # Compute optical residual
        R_r_z_g_r = r_z - r_z_pred_g_r
        R_r_z_r_i = r_z - r_z_pred_r_i

        # Compute infrared residual
        R_r_W1_g_r = r_w1 - r_w1_pred_g_r
        R_r_W1_r_i = r_w1 - r_w1_pred_r_i

        # Storing results
        data["Av_fit (g-r)"] = Av_fit_g_r
        data["R_r-z (g-r)"] = R_r_z_g_r
        data["R_r-W1 (g-r)"] = R_r_W1_g_r
        data["Av_fit (r-i)"] = Av_fit_r_i
        data["R_r-z (r-i)"] = R_r_z_r_i
        data["R_r-W1 (r-i)"] = R_r_W1_r_i

        # Saving the synthetic photometry analysis results to the cache file
        os.makedirs(os.path.dirname(cache_file_pho), exist_ok=True)
        data.to_pickle(cache_file_pho)
        print(f"\n[INFO] Synthetic photometry saved to {cache_file_pho}\n")

    # Return to the main program
    return

# Function to plot a lot of figures from the synthetic photometry analysis to present its results
def plot_photometry_analysis_figures() -> None:
    """
    This function plots four series of figures to present the results from the synthetic photometry analysis. First, it plots the optical and infrared color-model residuals distribution histograms. It then plots the intrinsic color offset distribution histograms for the colors (g-r), (g-W1), (r-i), (r-z), and (r-W1). It then plots the color-color 2D distributions of the systems from different subsamples. Finally, it plots the optical-infrared color-model residuals 2D distribution.
    """

    # Loading the search sample results table
    data = load_search_sample_table()

    # Creating the masks to select the systems
    mask_conf = (data[Col.CATEGORY] == Categories.CONFIRMED)
    mask_sear = ~mask_conf
    mask_leak = data[Col.F_LEAK] > .03

    # Updating the matplotlib settings for the plots
    settings["xtick.top"] = True
    plt.rcParams.update(**settings)
    # Switching off the interactive mode to avoid displaying the plots during the execution of the program
    plt.ioff()

    # Creating a list of colors and color couples for plotting their distribution
    colors = [Col.G_R_COLOR, Col.G_W1_COLOR, Col.R_Z_COLOR, Col.R_I_COLOR, Col.R_W1_COLOR,]
    color_couples = [(col1, col2) for i, col1 in enumerate(colors) for j, col2 in enumerate(colors) if j > i]

    # Looping over the residuals to plot their distribution
    for res in tqdm([Col.OPT_RESIDUALS, Col.IFR_RESIDUALS], desc="Plotting color-model residuals distribution", unit="residual"):

        # Creating the figure
        fig, ax = plt.subplots(figsize=(10,8))

        # Masks to select the valid data
        valid_mask = data[res].notna() & np.isfinite(data[res])
        mask_sear_valid = mask_sear & valid_mask
        mask_conf_valid = mask_conf & valid_mask & ~mask_leak
        mask_leak_valid = mask_conf & valid_mask & mask_leak

        # Defining the bins
        xlim = np.percentile(data.loc[valid_mask, res], [0.5, 99.5])
        step = .02 if res == Col.OPT_RESIDUALS else .1
        bins = np.arange(xlim[0], xlim[1], step=step)

        # Plotting the distribution with their median values
        ax.hist(data.loc[mask_sear_valid, res], bins=bins, density=True, histtype="step", color="tab:blue", alpha=.5, lw=1., label=rf"Search sample ($N={np.sum(mask_sear_valid)}$)")
        ax.axvline(data.loc[mask_sear_valid, res].median(), lw=2., ls="--", color="tab:blue", label=rf"Search sample median ({data.loc[mask_sear_valid, res].median():.2f})")

        ax.hist(data.loc[mask_conf_valid, res], bins=bins, density=True, histtype="step", color="green", alpha=1., lw=4., label=rf"Confirmed with $f_\mathrm{{leak}} < 0.03$ ($N={np.sum(mask_conf_valid)}$)")
        ax.axvline(data.loc[mask_conf_valid, res].median(), lw=2., ls="--", color="green", label=rf"Confirmed with $f_\mathrm{{leak}} < 0.03$ median ({data.loc[mask_conf_valid, res].median():.2f})")

        ax.hist(data.loc[mask_leak_valid, res], bins=bins, density=True, histtype="step", color="red", alpha=.8, lw=2., label=rf"Confirmed with $f_\mathrm{{leak}} > 0.03$ ($N={np.sum(mask_leak_valid)}$)")
        ax.axvline(data.loc[mask_leak_valid, res].median(), lw=2., ls="--", color="red", label=rf"Confirmed with $f_\mathrm{{leak}} > 0.03$  median ({data.loc[mask_leak_valid, res].median():.2f})")

        # Setting the labels
        ax.set_xlim(xlim)
        xlabel = rf"Color-model residuals $R_{{(r-z)}}=(r-z)_{{obs}}-(r-z)_{{pred}}(A_v,z)$" if res == Col.OPT_RESIDUALS else rf"Color-model residuals $R_{{r-W1}}=(r-W1)_{{obs}}-(r-W1)_{{pred}}(A_v,z)$"
        ax.set_xlabel(xlabel, fontsize=14)
        ax.set_ylabel("Density")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=.3)

        # Saving the figure to the specified folder
        filename = Path(PHOTOMETRY_FIGURES_FOLDER) / f"residuals_distribution/{res.split(" ")[0]}.png"
        filename.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(filename, dpi=300, bbox_inches="tight")
        plt.close(fig)
    
    # Looping over the colors to plot the color excess distribution
    for color in tqdm(colors, desc="Plotting intrinsic color offset distributions", unit="color"):

        # Assigning each system to a redshift bin
        col_data = data[[color, Col.QSO_Z, Col.F_LEAK]].copy()
        col_data["z_bin"] = pd.cut(col_data[Col.QSO_Z], bins=np.arange(2.6, 6.1, 0.1))
        # Creating a mask to select only the systems with valid color values
        mask_valid = col_data[color].notna() & np.isfinite(col_data[color]) & col_data["z_bin"].notna()
        mask_sear_valid = mask_sear & mask_valid
        mask_conf_valid = mask_conf & mask_valid
        # Computing the median color of the search sample in the redshift bin
        median_color = col_data.loc[mask_sear_valid].groupby("z_bin", observed=True)[color].median()
        # Assigning the reference color to each system based on its redshift bin
        reference_color = col_data["z_bin"].map(median_color)
        # Computing the excess color
        col_data[f"{color}_offset"] = reference_color - col_data[color]

        # Creating the figure and axes
        fig, ax = plt.subplots(figsize=(10, 8))
        # Extracting the excess color values
        excess_sear = col_data.loc[mask_sear_valid, f"{color}_offset"].dropna()
        excess_conf = col_data.loc[mask_conf_valid, f"{color}_offset"].dropna()
        # Defining common histogram bins
        bins = np.linspace(np.percentile(col_data.loc[mask_valid, f"{color}_offset"], 1.), np.percentile(col_data.loc[mask_valid, f"{color}_offset"], 99), 30)
        # Plotting the histograms
        ax.hist(excess_sear, bins=bins, density=True, histtype="step", color="tab:blue", alpha=.5, label=rf"Search sample ($N={len(excess_sear)}$)", lw=1.)
        ax.hist(excess_conf, bins=bins, density=True, histtype="step", color="green", alpha=.8, label=rf"Confirmed ($N={len(excess_conf)}$)", lw=2.)
        ax.axvline(excess_sear.median(), color="blue", ls="--", lw=2.5, label=rf"Search sample median $E({color}) = {excess_sear.median():.2f}$")
        ax.axvline(excess_conf.median(), color="tab:green", ls="--", lw=2.5, label=rf"Confirmed median $E({color}) = {excess_conf.median():.2f}$")

        # Setting the labels and legend for the plot
        ax.set_xlabel(rf"Intrinsic color offset $\Delta({color})_{{int}}$")
        ax.set_ylabel(rf"Density")
        plt.legend(fontsize=10, loc="upper left")
        plt.grid(True, alpha=.3)
        plt.tight_layout()
        filename = Path(PHOTOMETRY_FIGURES_FOLDER) / f"intrinsic_color_offset/{color}_distribution.png"
        filename.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(filename, dpi=300, bbox_inches="tight")
        plt.close(fig)

    # Defining the cache files for the synthetic photometry analysis results
    cache_file_pho = os.path.join(PHOTOMETRY_ANALYSIS_FOLDER, "synthetic_photometry_results.pk1")
    cache_file_col = os.path.join(PHOTOMETRY_ANALYSIS_FOLDER, "synthetic_colors.pkl")
    # If the cache files exist, load the cached results
    if os.path.exists(cache_file_pho) and os.path.exists(cache_file_col):
        with open(cache_file_col, "rb") as file:
            colors = pickle.load(file)

    # Looping over the color couples to plot their distribution
    for col1, col2 in tqdm(color_couples, desc="Plotting color distributions", unit="couple"):

        # Creating a mask to select only the systems with valid color values
        mask_valid = data[col1].notna() & data[col2].notna() & np.isfinite(data[col1]) & np.isfinite(data[col2])

        # Creating the figure and axe for the plot
        fig, ax = plt.subplots(figsize=(10, 8))

        # Plotting the color distribution for the search sample systems
        mask_sear_valid = mask_sear & mask_valid
        xlim, ylim = np.percentile(data.loc[mask_valid, col1], [0.5, 99.5]), np.percentile(data.loc[mask_valid, col2], [0.5, 99.5])
        x_bins = np.linspace(xlim[0], xlim[1], 101)
        y_bins = np.linspace(ylim[0], ylim[1], 101)
        h = ax.hist2d(data.loc[mask_sear_valid, col1], data.loc[mask_sear_valid, col2], bins=(x_bins, y_bins), cmap="viridis", norm=LogNorm())
        fig.colorbar(h[3], ax=ax, label="Number of objects")

        # Plotting the color distribution for the confirmed systems
        mask_conf_valid = mask_conf & mask_valid
        mask_leak_valid = mask_conf_valid & mask_leak
        ax.scatter(data.loc[mask_conf_valid, col1], data.loc[mask_conf_valid, col2], color="green", alpha=.8, marker="o", s=50, label=rf"Confirmed ($N={np.sum(mask_conf_valid)}$)")
        ax.scatter(data.loc[mask_leak_valid, col1], data.loc[mask_leak_valid, col2], color="red", marker="o", s=50, label=rf"Confirmed with $f_\mathrm{{leak}} > 0.03$ ($N={np.sum(mask_leak_valid)}$)")

        # Plotting the predicted color tracks for different extinctions
        Av_values = [.0, .1, .2, .3]
        plt_colors = ["tab:orange", "tab:purple", "tab:brown", "tab:pink"] 
        for Av, plt_col in zip(Av_values, plt_colors):
            i_Av = np.argmin(np.abs(np.arange(.0, .375, .025) - Av))
            x = colors[col1][:, i_Av]
            y = colors[col2][:, i_Av]
            ax.plot(x, y, lw=2, color=plt_col, label=rf"$A_V={Av:.1f}$")

        # Setting the labels and legend for the plot
        ax.set_xlabel(rf"$({col1})$")
        ax.set_ylabel(rf"$({col2})$")
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.text(0.8, 0.022, rf"Search sample ($N={np.sum(mask_sear_valid)}$)", fontsize=7, transform=ax.transAxes)
        plt.legend(fontsize=8, loc="upper left")
        plt.grid(True, alpha=.3)
        plt.tight_layout()
        filename = Path(PHOTOMETRY_FIGURES_FOLDER) / f"color_distributions/{col1}_vs_{col2}.png"
        filename.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(filename, dpi=300, bbox_inches="tight")
        plt.close(fig)

    # ======================================
    # Plotting the residuals 2D distribution
    # ======================================
    fig = plt.figure(figsize=(11,11))
    gs  = fig.add_gridspec(2, 2, width_ratios=(4,1.5), height_ratios=(1.5,4), hspace=.05, wspace=.05)
    # Creating the three axes
    ax       = fig.add_subplot(gs[1,0])
    ax_top   = fig.add_subplot(gs[0,0], sharex=ax)
    ax_right = fig.add_subplot(gs[1,1], sharey=ax)

    # Masks to select the valid data
    valid_mask = data[Col.OPT_RESIDUALS].notna() & data[Col.IFR_RESIDUALS].notna() & np.isfinite(data[Col.OPT_RESIDUALS]) & np.isfinite(data[Col.IFR_RESIDUALS])
    mask_sear_valid = mask_sear & valid_mask
    mask_conf_valid = mask_conf & valid_mask
    mask_leak_valid = mask_conf_valid & mask_leak
    # Extracting the residuals from the data
    x_sear, x_conf, x_leak = data.loc[mask_sear_valid, Col.OPT_RESIDUALS], data.loc[mask_conf_valid, Col.OPT_RESIDUALS], data.loc[mask_leak_valid, Col.OPT_RESIDUALS]
    y_sear, y_conf, y_leak = data.loc[mask_sear_valid, Col.IFR_RESIDUALS], data.loc[mask_conf_valid, Col.IFR_RESIDUALS], data.loc[mask_leak_valid, Col.IFR_RESIDUALS]

    # Main scatter plot
    xlim, ylim = np.percentile(data.loc[valid_mask, Col.OPT_RESIDUALS], [0.5, 99.5]), (-1., 1.1)
    x_bins = np.linspace(xlim[0], xlim[1], 101)
    y_bins = np.linspace(ylim[0], ylim[1], 101)
    h = ax.hist2d(x_sear, y_sear, bins=(x_bins, y_bins), cmap="viridis", norm=LogNorm())
    fig.colorbar(h[3], ax=ax, label="Number of objects")
    ax.scatter(x_conf, y_conf, color="green", marker="o", s=50, label=rf"Confirmed ($N={np.sum(mask_conf_valid)}$)")
    ax.scatter(x_leak, y_leak, color="red", marker="o", s=50, label=rf"Confirmed with $f_\mathrm{{leak}} > 0.03$ ($N={np.sum(mask_leak_valid)}$)")
    # Additional lines
    ax.axhline(0., color="k", ls="--", lw=1., alpha=.4)
    ax.axvline(0., color="k", ls="--", lw=1., alpha=.4)

    # Setting the limits, grid, legend and labels of the main scatter
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.grid(True, alpha=.3)
    ax.legend(fontsize=10, loc="lower right")
    ax.set_xlabel(rf"Color-model residuals $R_{{(r-z)}}=(r-z)_{{obs}}-(r-z)_{{pred}}(A_v,z)$", fontsize=14)
    ax.set_ylabel(rf"Color-model residuals $R_{{(r-W1)}}=(r-W1)_{{obs}}-(r-W1)_{{pred}}(A_v,z)$", fontsize=14)

    # Plotting the histograms on the top and right axes
    bins_x = np.linspace(*xlim, 15)
    bins_y = np.linspace(*ylim, 15)
    # Top: optical residuals
    ax_top.hist(x_sear, bins=bins_x, density=True, histtype="step", color="tab:blue", alpha=.3)
    ax_top.hist(x_conf, bins=bins_x, density=True, histtype="step", color="green", alpha=.8, lw=1.5)
    ax_top.hist(x_leak, bins=bins_x, density=True, histtype="step", color="red", alpha=.8)
    ax_top.axvline(0., color="k", ls="--", lw=1., alpha=.4)
    # Right: infrared residuals
    ax_right.hist(y_sear, bins=bins_y, density=True, histtype="step", color="tab:blue", alpha=.3, orientation="horizontal")
    ax_right.hist(y_conf, bins=bins_y, density=True, histtype="step", color="green", alpha=.8, lw=1.5, orientation="horizontal")
    ax_right.hist(y_leak, bins=bins_y, density=True, histtype="step", color="red", alpha=.8, orientation="horizontal")
    ax_right.axhline(0., color="k", ls="--", lw=1., alpha=.4)
    # Setting the axes names and grids
    ax_top.set_ylabel(rf"Density")
    ax_right.set_xlabel(rf"Density")
    ax_top.grid(True, alpha=.3)
    ax_right.grid(True, alpha=.3)
    # Hiding the tick labels for the top and right axes
    ax_top.tick_params(axis="x", labelbottom=False)
    ax_right.tick_params(axis="y", labelleft=False)

    # Saving the figure to the specified folder
    filename = Path(PHOTOMETRY_FIGURES_FOLDER) / f"res-dist/residuals_distribution.png"
    filename.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Return to the main programme
    return
