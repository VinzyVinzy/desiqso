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

# Global variables to store the range of extinctions and redshifts
extinctions = np.arange(-1., 1.01, .01)
redshifts = np.arange(2.6, 3.71, .01)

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
    if not np.isfinite(Av):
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

    # Load the LSST-2016 g/r/i/z and WISE W1 filters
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

    # List of available colors
    col_list = ["g-r", "r-i", "r-z", "r-w1"]

    # Defining the cache files for the synthetic photometry analysis results
    cache_file_pho = os.path.join(PHOTOMETRY_ANALYSIS_FOLDER, "synthetic_photometry_results.pk1")
    cache_file_col = os.path.join(PHOTOMETRY_ANALYSIS_FOLDER, "synthetic_colors.pkl")
    os.makedirs(PHOTOMETRY_ANALYSIS_FOLDER, exist_ok=True)
    os.makedirs(PHOTOMETRY_FIGURES_FOLDER, exist_ok=True)
    # If the cache files exist, load the cached results
    if os.path.exists(cache_file_pho) and os.path.exists(cache_file_col):
        print("\n[INFO] Analysis already performed.\n")
    # Else, perform the synthetic photometry analysis and save the results to the cache files
    else:
        print("\n[INFO] Computing synthetic photometry...\n")

        # Load the synthetic photometry results from the cache file
        if os.path.exists(cache_file_col):
            with open(cache_file_col, "rb") as file:
                print("[INFO] Loading synthetic colors for composite spectrum from cache...\n")
                colors = pickle.load(file)
        # Else, perform the synthetic photometry analysis and save the results to the cache file
        else:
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
        mag_table_unique = mag_table.drop_duplicates(subset=MagColNames.NAME, keep="first")
        # Selecting the parent sample table for the synthetic photometry analysis based on the quasar redshift and SNR thresholds
        parent_table = AnalysisResults.results_survey(mode=Modes.ALL, profile_name="best", thresholds_dict={ColNames.SNR : (3.0, None), ColNames.QSO_Z : (2.6, None)})
        parent_table_unique = parent_table[parent_table[ColNames.QSO_Z] <= redshifts[-1]].drop_duplicates(subset=ColNames.NAME, keep="first")
        # Merging the parent sample table with the magnitudes table to create a new table containing the relevant information for the synthetic photometry analysis
        merged_table = parent_table_unique[[ColNames.FILENAME, ColNames.NAME, ColNames.CATEGORY, ColNames.QSO_Z]].merge(mag_table_unique[[MagColNames.NAME, MagColNames.W1_FLUX, MagColNames.MW_TRANS_W1]], on=MagColNames.NAME, how="left", validate="many_to_one",)
        # Clipping out spectra that don't have infrared photometry
        data : pd.DataFrame = merged_table[(merged_table[MagColNames.W1_FLUX] > 0.00001)].copy()

        # Initializing columns containing the photometric measurements
        new_cols = ["g-r", "r-i", "r-z", "r-w1"]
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
            result[Col.G_R_COLOR]  = float(mags["lsst-g"][0]) - float(mags["lsst-r"][0])
            result[Col.R_I_COLOR]  = float(mags["lsst-r"][0]) - float(mags["lsst-i"][0])
            result[Col.R_Z_COLOR]  = float(mags["lsst-r"][0]) - float(mags["lsst-z"][0])
            result[Col.R_W1_COLOR] = float(mags["lsst-r"][0]) - w1_mag
            photometry_results.append(result)

        # Adding the synthetic photometry results to the data table
        photometry_table = pd.DataFrame(photometry_results, index=data.index)
        data[new_cols] = photometry_table[new_cols]

        # Retrieve basic information from the data
        z_em = np.asarray(data[Col.QSO_Z])
        r_i = np.asarray(data[Col.R_I_COLOR])
        r_z = np.asarray(data[Col.R_Z_COLOR])
        r_w1 = np.asarray(data[Col.R_W1_COLOR])

        # Initializing the arrays containing the results
        Av_fit = np.full(len(data), np.nan)
        r_z_pred = np.full(len(data), np.nan)
        r_w1_pred = np.full(len(data), np.nan)

        # Looping over the data, fitting the extinction for each spectrum and computing the residual infrared color
        for i in tqdm(range(len(z_em)), desc="[INFO] Fitting extinction...", unit="spectra"):

            # Nearest available redshift grid point index
            z_idx = np.argmin(np.abs(redshifts - z_em[i]))

            # Retrieving the predicted colors across the extinction grid at this redshift
            r_i_pred = colors[Col.R_I_COLOR][z_idx, :]

            # Checking if an Av can be accurately fitted for this spectrum, otherwise skipping it
            if not np.isfinite(r_i[i]) or not np.isfinite(r_z[i]) or not np.isfinite(r_w1[i]) or (np.nanmin(r_i_pred) > r_i[i]) or (np.nanmax(r_i_pred) < r_i[i]):
                tqdm.write(f"[WARNING] Cannot fit Av for spectrum  at z={z_em[i]:.3f} with r-i={r_i[i]:.3f}, r-z={r_z[i]:.3f}, r-w1={r_w1[i]:.3f}. (r-i) range for this redshift is [{np.nanmin(r_i_pred):.3f}, {np.nanmax(r_i_pred):.3f}]. Skipping it.")
                continue

            # Fitting the extinction by minimizing the difference between the observed and predicted (r-i) color
            Av_idx = np.argmin(np.abs(r_i_pred - r_i[i]))
            Av_fit[i] = extinctions[Av_idx]

            # Retrieving the predicted (r-z) and (r-w1) colors at the fitted extinction and redshift
            r_z_pred[i] = colors[Col.R_Z_COLOR][z_idx, Av_idx]
            r_w1_pred[i] = colors[Col.R_W1_COLOR][z_idx, Av_idx]

        # Storing the fitted Av and the color-model residuals
        data[Col.AV_FIT] = Av_fit
        data[Col.OPT_RESIDUALS] = r_z - r_z_pred
        data[Col.IFR_RESIDUALS] = r_w1 - r_w1_pred

        # Saving the synthetic photometry analysis results to the cache file
        os.makedirs(os.path.dirname(cache_file_pho), exist_ok=True)
        data.to_pickle(cache_file_pho)
        print(f"\n[INFO] Synthetic photometry saved to {cache_file_pho}\n")
        # Printing a summary of the fitting results, for debbugging purposes
        print(f"[INFO] Synthetic photometry analysis completed. Summary of the fitting results:\n")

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
    mask_z = (data[Col.QSO_Z] >= min(redshifts)) & (data[Col.QSO_Z] <= max(redshifts))
    mask_conf = (data[Col.CATEGORY] == Categories.CONFIRMED) & mask_z
    mask_sear = (data[Col.CATEGORY] != Categories.CONFIRMED) & mask_z
    mask_unsu = (data[Col.CATEGORY] == Categories.UNSURE) & mask_z
    mask_leak = data[Col.F_LEAK] > .03

    # Updating the matplotlib settings for the plots
    settings["xtick.top"] = True
    plt.rcParams.update(**settings)
    # Switching off the interactive mode to avoid displaying the plots during the execution of the program
    plt.ioff()

    # Creating a list of colors and color couples for plotting their distribution
    colors_list = [Col.G_R_COLOR, Col.R_Z_COLOR, Col.R_I_COLOR, Col.R_W1_COLOR,]
    color_couples = [(col1, col2) for i, col1 in enumerate(colors_list) for j, col2 in enumerate(colors_list) if j > i]

    # =========================================================================================
    # Plotting color-model residuals as a function of the leaking Lyman-alpha emission fraction
    # =========================================================================================

    for res in tqdm([Col.OPT_RESIDUALS, Col.IFR_RESIDUALS], desc="Plotting color-model residuals vs leaking Lyman-alpha emission fraction", unit="residual"):
        
        # Creating the figure
        fig, ax = plt.subplots(figsize=(10,8))

        # Masks to select the valid data
        valid_mask = np.isfinite(data[Col.F_LEAK]) & np.isfinite(data[res])
        mask_unsu_valid = mask_unsu & valid_mask
        mask_conf_valid = mask_conf & valid_mask

        # Plotting the search sample and confirmed sample residuals as a function of the leaking Lyman-alpha emission fraction
        ax.scatter(data.loc[mask_unsu_valid, Col.F_LEAK], data.loc[mask_unsu_valid, res], color="orange", alpha=.5, s=30, label="Unsure")
        ax.scatter(data.loc[mask_conf_valid, Col.F_LEAK], data.loc[mask_conf_valid, res], color="green", alpha=.5, s=30, label="Confirmed")

        # Setting the labels and limits
        ax.set_xlabel(r"Leaking Lyman-$\alpha$ emission fraction $f_\mathrm{leak}$", fontsize=14)
        ylabel = rf"Color-model residuals $R_{{(r-z)}}=(r-z)_{{obs}}-(r-z)_{{pred}}(A_v,z)$" if res == Col.OPT_RESIDUALS else rf"Color-model residuals $R_{{r-W1}}=(r-W1)_{{obs}}-(r-W1)_{{pred}}(A_v,z)$"
        ax.set_ylabel(ylabel, fontsize=14)
        ax.set_xlim(-.01, max(data.loc[valid_mask, Col.F_LEAK]) + .01)
        ax.set_ylim(min(data.loc[valid_mask, res]) - .1, max(data.loc[valid_mask, res]) + .1)
        ax.axhline(0., lw=2., ls="--", color="black", alpha=.5)
        if res == Col.IFR_RESIDUALS:
            ax.axvline(.03, lw=2., ls="--", color="red", alpha=.5)
        ax.legend(loc="upper right", fontsize=12, frameon=False)

        # Saving the figure to the specified folder
        filename = Path(PHOTOMETRY_FIGURES_FOLDER) / f"residuals_vs_fleak/{res}"
        filename.parent.mkdir(parents=True, exist_ok=True)
        # Saving the figure
        fig.savefig(filename, dpi=300, bbox_inches="tight")
        plt.close(fig)

    # ============================================
    # Plotting color-model residuals distributions
    # ============================================

    # Looping over the residuals to plot their distribution
    for res in tqdm([Col.OPT_RESIDUALS, Col.IFR_RESIDUALS], desc="Plotting color-model residuals distribution", unit="residual"):

        # Creating the figure
        fig, ax = plt.subplots(figsize=(10,8))
        ax_conf = ax.twinx()

        # Masks to select the valid data
        valid_mask = data[res].notna() & np.isfinite(data[res])
        mask_sear_valid = mask_sear & valid_mask
        mask_conf_valid = mask_conf & valid_mask & ~mask_leak
        mask_leak_valid = mask_conf & valid_mask & mask_leak

        # Defining the bins
        xlim = np.percentile(data.loc[valid_mask, res], [0.5, 99.5])
        step = .02 if res == Col.OPT_RESIDUALS else .12
        sear_bins = np.arange(xlim[0], xlim[1], step=step/6)
        conf_bins = np.arange(xlim[0], xlim[1], step=step*1.5)

        # Plotting the search sample histogram and its median
        sear_data = data.loc[mask_sear_valid, res].dropna()
        ax.hist(sear_data, bins=sear_bins, histtype="stepfilled", color="tab:blue", alpha=.3, lw=1., label=rf"Search sample ($N={len(sear_data)}$)")
        ax.axvline(sear_data.median(), lw=2., ls="--", color="tab:blue",)
        ax.annotate(rf"{sear_data.median():.2f}", xy=(sear_data.median(), ax.get_ylim()[1]), xytext=(8, -18), rotation=90, textcoords="offset points", fontsize=12, color="tab:blue", ha="center", va="center")

        # Plotting the confirmed sample histograms and their medians
        conf_data, leak_data = data.loc[mask_conf_valid, res].dropna(), data.loc[mask_leak_valid, res].dropna()
        ax_conf.hist([leak_data, conf_data], bins=conf_bins, stacked=True, histtype="step", hatch="///", color=["tab:purple", "green"], label=[rf"High-$f_\mathrm{{leak}}$ ($N={len(leak_data)}$)",f"Low-$f_\mathrm{{leak}}$ ($N={len(conf_data)}$)"], lw=1.)
        ax.axvline(conf_data.median(), lw=2., ls="--", color="green",)
        ax.annotate(rf"{conf_data.median():.2f}", xy=(conf_data.median(), ax.get_ylim()[1]), xytext=(-8, -18), rotation=90, textcoords="offset points", fontsize=12, color="green", ha="center", va="center")
        ax.axvline(leak_data.median(), lw=2., ls="--", color="tab:purple",)
        ax.annotate(rf"{leak_data.median():.2f}", xy=(leak_data.median(), ax.get_ylim()[1]), xytext=(8, -18), rotation=90, textcoords="offset points", fontsize=12, color="tab:purple", ha="center", va="center")

        # Setting the labels
        ax.set_xlim(sear_bins[0], sear_bins[-1])
        xlabel = rf"Color-model residuals $R_{{(r-z)}}=(r-z)_{{obs}}-(r-z)_{{pred}}(A_v,z)$" if res == Col.OPT_RESIDUALS else rf"Color-model residuals $R_{{r-W1}}=(r-W1)_{{obs}}-(r-W1)_{{pred}}(A_v,z)$"
        ax.set_xlabel(xlabel, fontsize=14)
        ax.set_ylabel("Frequency (Search sample)")
        ax_conf.set_ylabel("Frequency (Confirmed sample)")
        handles1, labels1 = ax.get_legend_handles_labels()
        handles2, labels2 = ax_conf.get_legend_handles_labels()
        ax.legend(handles=handles1 + handles2, labels=labels1 + labels2, loc="upper right", fontsize=12, frameon=False)

        # Saving the figure to the specified folder
        filename = Path(PHOTOMETRY_FIGURES_FOLDER) / f"residuals_distribution/{res.split(" ")[0]}.png"
        filename.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(filename, dpi=300, bbox_inches="tight")
        plt.close(fig)
    
    # ==============================================
    # Plotting instrinsic color offset distributions
    # ==============================================
    
    # Looping over the colors to plot the color excess distribution
    for color in tqdm(colors_list, desc="Plotting intrinsic color offset distributions", unit="color"):

        # Assigning each system to a redshift bin
        col_data = data.loc[mask_z, [color, Col.QSO_Z, Col.F_LEAK]].copy()
        col_data["z_bin"] = pd.cut(col_data[Col.QSO_Z], bins=redshifts, include_lowest=True, labels=redshifts[:-1] + np.diff(redshifts)/2)
        # Creating a mask to select only the systems with valid color values
        mask_valid = col_data[color].notna() & np.isfinite(col_data[color]) & col_data["z_bin"].notna()
        mask_sear_valid = mask_sear & mask_valid
        mask_conf_valid = mask_conf & mask_valid
        # Computing the median color of the search sample in the redshift bin
        median_color = col_data.loc[mask_sear_valid].groupby("z_bin", observed=True)[color].median()
        # Assigning the reference color to each system based on its redshift bin
        col_data["ref_color"] = col_data["z_bin"].map(median_color).astype(float)
        # Computing the excess color
        col_data[f"{color}_offset"] = col_data[color] - col_data["ref_color"]

        # Creating the figure and axes
        fig, ax = plt.subplots(figsize=(10, 8))
        ax_conf = ax.twinx()
        # Extracting the excess color values
        excess_sear = col_data.loc[mask_sear_valid, f"{color}_offset"].dropna()
        excess_conf = col_data.loc[mask_conf_valid, f"{color}_offset"].dropna()
        # Defining different histogram bins
        sear_bins = np.linspace(np.percentile(col_data.loc[mask_valid, f"{color}_offset"], .5), np.percentile(col_data.loc[mask_valid, f"{color}_offset"], 99.5), 100)
        conf_bins = np.linspace(np.percentile(col_data.loc[mask_valid, f"{color}_offset"], .5), np.percentile(col_data.loc[mask_valid, f"{color}_offset"], 99.5), 20)
        # Plotting the search samplehistogram
        ax.hist(excess_sear, bins=sear_bins, histtype="stepfilled", color="tab:blue", alpha=.3, label=rf"Search sample ($N={len(excess_sear)}$)",)
        ax.axvline(excess_sear.median(), color="blue", ls="--", lw=2.5,)
        ax.annotate(rf"{excess_sear.median():.2f}", xy=(excess_sear.median(), ax.get_ylim()[1]), xytext=(7, -22), rotation=90, textcoords="offset points", fontsize=12, color="tab:blue", ha="center")
        # Plotting the confirmed sample stacked histogram
        ax_conf.hist(excess_conf, bins=conf_bins, histtype="step",  hatch="///", color="green", label=f"Confirmed ($N={len(excess_conf)}$)", lw=1.)
        ax.axvline(excess_conf.median(), color="green", ls="--", lw=2.5,)
        ax.annotate(rf"{excess_conf.median():.2f}", xy=(excess_conf.median(), ax.get_ylim()[1]), xytext=(7, -22), rotation=90, textcoords="offset points", fontsize=12, color="green", ha="center")

        # Setting the labels and legend for the plot
        ax.set_xlabel(rf"Intrinsic color offset $\Delta({color})_{{int}}$")
        ax.set_ylabel(rf"Frequency (Search sample)")
        ax_conf.set_ylabel(rf"Frequency (Confirmed sample)")
        ax.set_xlim(sear_bins[0], sear_bins[-1])
        handles1, labels1 = ax.get_legend_handles_labels()
        handles2, labels2 = ax_conf.get_legend_handles_labels()
        plt.legend(handles=handles1 + handles2, labels=labels1 + labels2, fontsize=11, loc="upper left", frameon=False)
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

    # ============================
    # Plotting color distributions
    # ============================
    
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
    # Plotting color evolution with redshift
    # ======================================

    for color in tqdm(colors_list, desc="Plotting color evolution with redshift", unit="color"):

        # Creating the figure and axes for the plot
        fig, ax = plt.subplots(figsize=(12, 8))

        # Creating a mask to select only the systems with valid color values
        mask_valid = data[color].notna() & data[Col.QSO_Z].notna() & np.isfinite(data[color]) & np.isfinite(data[Col.QSO_Z])
        mask_sear_valid = mask_sear & mask_valid
        mask_conf_valid = mask_conf & mask_valid

        # Plotting the color evolution with redshift for the search sample systems
        ax.scatter(data.loc[mask_sear_valid, Col.QSO_Z], data.loc[mask_sear_valid, color], color="tab:blue", alpha=.1, marker="o", s=20, label=rf"Search sample ($N={np.sum(mask_sear_valid)}$)", zorder=1)

        # Plotting the color evolution with redshift for the confirmed systems
        ax.scatter(data.loc[mask_conf_valid, Col.QSO_Z], data.loc[mask_conf_valid, color], color="green",  edgecolor="black", marker="o", s=50, label=rf"Confirmed ($N={np.sum(mask_conf_valid)}$)", zorder=4)

        # Median search sample color as a function of redshift
        z, c = data.loc[mask_sear_valid, Col.QSO_Z], data.loc[mask_sear_valid, color]
        bin_edges = np.arange(min(z), max(z) + 0.025, 0.025)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.
        bin_ids = np.digitize(z, bin_edges) - 1
        medians = np.array([c.iloc[np.flatnonzero(bin_ids == i)].median() if np.any(bin_ids == i) else np.nan for i in range(len(bin_centers))])
        ax.plot(bin_centers, medians, color="darkblue", lw=2., label=rf"Search sample median", zorder=3)

        # Synthetic photometry curves, one for each A_V
        for Av in (0., .1, .2, .3):
            i_Av = np.argmin(np.abs(extinctions - Av))
            curve = colors[color][:, i_Av]
            valid = np.isfinite(redshifts) & np.isfinite(curve)
            ax.plot(redshifts[valid], curve[valid], lw=2., ls="--", color="dimgray", zorder=2)
            ax.annotate(rf"$A_V={Av:.1f}$", xy=(redshifts[valid][-1], curve[valid][-1]), xytext=(-7, -9), textcoords="offset points", fontsize=10, color="dimgray", va="center", ha="right")

        # Setting the labels and legend for the plot
        ax.set_xlim(min(redshifts), max(redshifts))
        ax.set_ylim(np.percentile(data.loc[mask_valid, color], [0.3, 99.7]))
        ax.set_xlabel(rf"$z_{{em}}$")
        ax.set_ylabel(rf"$({color})$ [mag]")
        plt.legend(fontsize=12, loc="lower right",)
        plt.tight_layout()
        filename = Path(PHOTOMETRY_FIGURES_FOLDER) / f"real_colors_vs_redshift/{color}_vs_redshift.png"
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
