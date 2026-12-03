"""
Module containing multiple function to plot precise results, mainly for use in the paper.
"""

# Importing necessary libraries
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
from tqdm import tqdm

# Local imports
from src.desiqso.analysis.absorption import (compute_h2_absorption_masks, build_absorption_template,)
from src.desiqso.config import (settings,)
from src.desiqso.constants import (Categories, Col, ColNames,)
from src.desiqso.data.loader import (load_spectrum_from_filename,)
from src.desiqso.data.sample import (load_search_sample_table,)
from src.desiqso.models.dataset import AnalysisResults
from src.desiqso.models.profile import ProfileManager

# Short function to plot the evolution of the completness and purity with the total H₂ column density
def TotColDensity_CompletPurity() -> None:
    """
    This function plots from manually inputed values the evolution of the purity and completeness of our detected systems from the mock spectra analysis.
    """

    # Updating the plot settings
    plt.rcParams.update(**settings)

    # Lists of data to plot
    densities=[18,18.5,19,19.5,20,20.5]
    purities=[27.27,41.67,75.00,98.34,99.08,99.01]
    completenesses=[0.30,0.50,2.70,47.50,97.20,99.90]

    # Basic plot of the data
    _, ax = plt.subplots(figsize=(10, 8))
    ax.plot(densities, completenesses, color="blue", label=r"Completeness $\mathcal{C}$", marker="o", linestyle="-")
    ax.plot(densities, purities, color="green", label=r"Purity $\mathcal{P}$", marker="o", linestyle="-")
    ax.set_xlabel(r"$\log_{10}\left(\frac{N(H_2)}{\mathrm{cm}^{-2}}\right)$")
    ax.set_ylabel("Percentage (%)")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)

    # Freezing the window to allow screenshots
    plt.show(block=True)

# Function to plot the distribution of the SNR and emission redshift of all the spectra of the parent sample
def SNR_QSOZ_dist() -> None:
    """
    This function plots the 2D distribution of all the quasar spectra of the parent sample in the plane defined by their emission redshift and their SNR, with the respective distribution histogram. For the SNR histogram, the distribution is shown for two subsamples as well (SNR > 3.0 and SNR > 15.0).
    """

    # Update plot settings
    plt.rcParams.update(**settings)

    # Loading cross-correlation analysis results
    AnalysisResults.load_results()
    results = AnalysisResults._results.copy()

    # Defining the table of all the spectra of the parent sample, as well as the masks to use
    tables = [AnalysisResults._results.copy(), AnalysisResults._failed.copy(), AnalysisResults._low_snr.copy()]
    complete_table = pd.concat([df[[ColNames.FILENAME, ColNames.QSO_Z, ColNames.SNR, ColNames.CNR]] for df in tables], ignore_index=True)
    complete_table = complete_table.drop_duplicates(subset=ColNames.FILENAME)
    table = complete_table.copy()[complete_table[ColNames.QSO_Z] >= 2.6]
    mask_snr3 = (table[ColNames.SNR] >= 3.) & (table[ColNames.FILENAME].isin(results[ColNames.FILENAME]))
    mask_snr15 = (table[ColNames.SNR] >= 15.) & (table[ColNames.FILENAME].isin(results[ColNames.FILENAME]))

    # Replacing the SNR values of 0 by the CNR values for the spectra that have a CNR value, and removing the spectra with SNR = 0 and no CNR value
    replacement = table[ColNames.FILENAME].map(complete_table.set_index(ColNames.FILENAME)[ColNames.CNR])
    mask = (table[ColNames.SNR] == 0) & replacement.notna()
    table.loc[mask, ColNames.SNR] = replacement[mask]
    table = table[table[ColNames.SNR] > 0]

    # Retrieving the redshift and SNR values of the spectra
    z = table[ColNames.QSO_Z]
    snr = table[ColNames.SNR]

    # Initializing the plot and the axes
    fig = plt.figure(figsize=(10,8))
    gs = GridSpec(2, 2, width_ratios=(4,1.7), height_ratios=(1.7,4), hspace=0.04, wspace=0.04)
    ax_hist_z = fig.add_subplot(gs[0,0])
    ax_scatter = fig.add_subplot(gs[1,0])
    ax_hist_snr = fig.add_subplot(gs[1,1], sharey=ax_scatter)

    # Main scatter
    ax_scatter.hexbin(z, snr, gridsize=80, mincnt=1, cmap="rainbow", bins="log", rasterized=True)
    ax_scatter.set_xlabel(r"$z_{\mathrm{quasar}}$")
    ax_scatter.set_ylabel(r"$S/N$")
    ax_scatter.grid(True, alpha=0.3)
    ax_scatter.tick_params(axis="x", which="both", top=True)

    # Emission redshift distribution histogram
    bin_z = int((max(z) - min(z))/.2)
    bins_z = np.histogram_bin_edges(z, bins=bin_z)
    ax_hist_z.hist(z, bins=bins_z, histtype="step", linewidth=1.5, label=rf"Parent sample ($N={len(z)}$)")
    ax_hist_z.hist(z[mask_snr3], bins=bins_z, histtype="step", linewidth=1.5, label=rf"Search sample ($N={np.sum(mask_snr3)}$)")
    ax_hist_z.hist(z[mask_snr15], bins=bins_z, histtype="step", linewidth=1.5, label=rf"$S/N \geq 15$ ($N={np.sum(mask_snr15)}$)")
    ax_hist_z.set_ylabel(r"Number of spectra (log-scale)", fontsize=9)
    ax_hist_z.legend(frameon=False, fontsize=8)
    ax_hist_z.tick_params(axis="x", labelbottom=False)
    ax_hist_z.tick_params(axis="y", which="both", right=False, labelsize=8)
    ax_hist_z.set_yscale("log")
    ax_hist_z.grid(True, alpha=0.3)

    # SNR distribution histogram
    bin_snr = int((max(snr) - min(snr))/3.)
    bins_snr = np.histogram_bin_edges(snr, bins=bin_snr)
    ax_hist_snr.hist(snr, bins=bins_snr, orientation="horizontal", histtype="step", linewidth=1.5)
    ax_hist_snr.set_xlabel(r"Number of spectra (log-scale)", fontsize=9)
    ax_hist_snr.tick_params(axis="y", labelleft=False, which="both", right=False)
    ax_hist_snr.tick_params(axis="x", which="both", labelsize=8)
    ax_hist_snr.set_xscale("log")
    ax_hist_snr.grid(True, alpha=0.3)

    # Setting the limits and removing the top and right spines of the histograms
    ax_scatter.set_xlim(2.5, 6.1)
    ax_scatter.set_ylim(-2, 80)
    ax_hist_z.set_xlim(ax_scatter.get_xlim())
    ax_hist_snr.set_ylim(ax_scatter.get_ylim())
    ax_hist_z.spines["right"].set_visible(False)
    ax_hist_snr.spines["right"].set_visible(False)
    ax_hist_z.spines["top"].set_visible(False)
    ax_hist_snr.spines["top"].set_visible(False)

    # Showing and closing the plot
    plt.show(block=True)
    plt.close(fig)

# Function to quickly plot the distribution histogram of the velocity offsets for different subsamples of our candidates systems
def plot_velocity_offset_dist() -> None:
    """
    This function plots the velocity offset between the emission and absorption redshifts for all the spectra in our confirmed, unsure and rejected subsamples. Also plots the distribution histogram presented in Noterdaeme+19 for comparaison.
    """

    # Loading the data
    AnalysisResults.load_results()
    # Retrieving the data relevent to each category
    candidates = AnalysisResults.results_survey(thresholds_dict={ColNames.SNR:(3.0, None), ColNames.QSO_Z:(2.6, None), ColNames.CORR_PARAM:(0.43, None)})
    rejected = candidates[candidates[ColNames.CATEGORY] == Categories.REJECTED].copy()
    confirmed = candidates[candidates[ColNames.CATEGORY] == Categories.CONFIRMED].copy()
    unsure = candidates[candidates[ColNames.CATEGORY] == Categories.UNSURE].copy()
    # Data from Noterdaeme+19
    Not19 = [-2250, -2250,
             -1750, -1750, -1750, -1750, 
             -1250, 
             -750, -750, -750, -750, -750,
             -250, -250, -250, -250, -250, -250, -250, -250, -250, -250, -250,
             250, 250, 250, 250, 250, 250, 250, 250, 250, 250, 250, 250, 250, 250, 250, 250, 250,
             750,
             1250, 1250,
             ]

    # Updating the plotting settings
    plt.rcParams.update(**settings)
    fig, ax = plt.subplots(figsize=(10,8))

    # Plotting the distribution histogram
    bins_v = np.histogram_bin_edges(candidates[ColNames.REL_SPEED], bins=10)
    ax.hist(confirmed[ColNames.REL_SPEED], bins=bins_v, histtype="step", linewidth=3., label=rf"Confirmed ($N={len(confirmed)}$)", color="green")
    ax.hist(unsure[ColNames.REL_SPEED], bins=bins_v, histtype="step", linewidth=2., label=rf"Unsure ($N={len(unsure)}$)", color="orange")
    ax.hist(rejected[ColNames.REL_SPEED], bins=bins_v, histtype="step", linewidth=1., label=rf"Rejected ($N={len(rejected)}$)", color="red")
    ax.hist(Not19, bins=bins_v, histtype="step", linewidth=1., label=rf"Noterdaeme+19 ($N={len(Not19)}$)", color="black")
    # Formatting and displaying the plot
    ax.legend(fontsize=10)
    ax.set_yscale("log")
    ax.set_xlabel(r"Velocity offset $\Delta v$ (km/s)")
    ax.set_ylabel(r"Number of spectra (log-scale)")
    ax.grid(True, alpha=0.3)
    plt.show(block=True)
    plt.close(fig)
    # Returning to the calling function
    return

# Function to plot a figure aiming to descrobe the process of building our mock spectra sample
def didactic_mock_spectra() -> None:
    """
    This function plots a figure describing the process of creating our mock spectra sample. The first step is to plot the base spectrum with a high SNR. The second step is to inject a synthetic H₂ profile into the base spectrum. The third step is to add noise to the spectrum injected with the synthetic H₂ profile.
    """

    # Choosing a random high SNR spectrum from the parent sample, with a fixed seed
    data = load_search_sample_table()
    table = data[(data[Col.SNR] > 15) & (data[Col.CATEGORY] == Categories.OTHER)].copy()
    row = table.sample(n=1, random_state=0)
    filename = row[ColNames.FILENAME].values[0]
    # Loading the spectrum and the synthetic H₂ profile
    spectrum = load_spectrum_from_filename(filename)
    ProfileManager.load_all()
    profile = ProfileManager.all_profiles()[0]
    continuum_level = spectrum.continuum
    mask_data, _, flux_rebinned = compute_h2_absorption_masks(spectrum.wavelength, row[ColNames.QSO_Z].values[0], profile, spectrum.mask)

    # Initializing the figure and the axes
    fig, ax = plt.subplots(figsize=(24,12), nrows=3, ncols=1, sharex=True)
    ax0:plt.Axes = ax[0]
    ax1:plt.Axes = ax[1]
    ax2:plt.Axes = ax[2]
    # Plotting the base high SNR spectrum
    ax0.plot(spectrum.wavelength/(1+spectrum.redshift), spectrum.flux, color="k", alpha=0.8, label=rf"Base spectrum ($S/N={spectrum.snr:.2f}$)")
    ax0.plot(spectrum.wavelength/(1+spectrum.redshift), spectrum.model, color="r", alpha=0.5, label=rf"Continuum model from DESI")
    ax0.set_ylim(min(spectrum.flux[mask_data])-1, max(spectrum.flux[mask_data])+5)
    ax1.set_ylim(min(spectrum.flux[mask_data])-1, max(spectrum.flux[mask_data])+5)
    ax2.set_ylim(min(spectrum.flux[mask_data])-1, max(spectrum.flux[mask_data])+5)
    ax0.set_ylabel(r"$f_{\lambda_{\mathrm{obs}}}\ [10^{-17}\ erg\ s^{-1}\ cm^{-2}\ \AA^{-1}]$")
    # Plotting the spectrum injected with the synthetic H₂ profile
    spectrum.flux = spectrum.flux/continuum_level
    indices = np.where(mask_data)[0]
    indices_slice = slice(indices[0]-10, indices[-1]+10)
    spectrum.flux[indices_slice] *= flux_rebinned[indices_slice]
    spectrum.flux *= continuum_level
    ax1.plot(spectrum.wavelength/(1+spectrum.redshift), spectrum.flux, color="k", alpha=0.8, label=rf"High $S/N$ spectrum injected with synthetic $\mathrm{{H}}_2$ profile ($S/N={spectrum.snr:.2f}$)")
    ax1.plot(spectrum.wavelength/(1+spectrum.redshift), flux_rebinned*continuum_level, color="b", alpha=0.5, label=rf"Injected synthetic $\mathrm{{H}}_2$ profile ($\log_{{10}}(N(H_2)/\mathrm{{cm}}^{{-2}})=20.0$)")
    ax1.set_ylabel(r"$f_{\lambda_{\mathrm{obs}}}\ [10^{-17}\ erg\ s^{-1}\ cm^{-2}\ \AA^{-1}]$")
    # Adding a target noise to the spectrum
    snr = 5.
    sigma = np.abs(spectrum.flux)/snr
    noise = np.random.normal(0, sigma)
    spectrum.flux += noise
    spectrum.err = sigma
    # Plotting the noisy spectrum with H₂ absorption features
    ax2.plot(spectrum.wavelength/(1+spectrum.redshift), spectrum.flux, color="k", alpha=0.8, label=rf"Noisy spectrum injected with synthetic $\mathrm{{H}}_2$ profile ($S/N={spectrum.snr:.2f}$)")
    ax2.plot(spectrum.wavelength/(1+spectrum.redshift), flux_rebinned*continuum_level, color="b", alpha=0.5, label=rf"Injected synthetic $\mathrm{{H}}_2$ profile ($\log_{{10}}(N(H_2)/\mathrm{{cm}}^{{-2}})=20.0$)")
    ax2.set_ylabel(r"$f_{\lambda_{\mathrm{obs}}}\ [10^{-17}\ erg\ s^{-1}\ cm^{-2}\ \AA^{-1}]$")
    ax2.set_xlabel(r"Restframe wavelength $\lambda_{\mathrm{rest}}$ ($\AA$)")

    # Plotting the regions of the spectrum that are used for the cross-correlation analysis on every axis
    wave_rest = spectrum.wavelength / (1 + spectrum.redshift)
    for ax in [ax0, ax1, ax2]:
        ax.fill_between(wave_rest, -100, 100, where=mask_data, color="red", alpha=.15, label="Pixels used for the cross-correlation analysis", step="mid")
        ax.set_xlim(1030, 1120)
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, alpha=.3)

    # Formatting and diplaying the plot
    fig.text(.5, .63, rf"$\Downarrow$ H$_2$ injection $\Downarrow$", ha="center", va="center", fontsize=14, fontweight="bold")
    fig.text(.5, .355, rf"$\Downarrow$ Noise addition $\Downarrow$", ha="center", va="center", fontsize=14, fontweight="bold") 
    fig.subplots_adjust(left=0.15)
    plt.show(block=True)
    plt.close(fig)

    # Returning to the calling function
    return

# Function to stack the absorption templates of all the confirmed systems and plot it
def plot_absorption_template_stack() -> None:
    """
    This function computes the median stack of all the absorption templates of the confirmed systems of the search sample and plots it. The absorption templates are rebinned to a common wavelength grid before stacking.
    """

    # Loading the data
    all_data = load_search_sample_table()
    data = all_data[all_data[Col.CATEGORY].isin([Categories.CONFIRMED])].copy()

    # Initializing the list of absorption templates and the common wavelength grid
    abs_templates = []
    wave_grid = np.arange(1000., 1300., .1)

    # Looping over all the confirmed systems and building their absorption template
    for _, row in tqdm(data.iterrows(), desc="Retrieving absorption template", total=len(data)):

        # Building the absorption template for the current system
        zabs, lognhi = row[Col.Z], row[Col.LOG_N_HI]
        spectrum = load_spectrum_from_filename(row[Col.FILENAME])
        abs_template, _ = build_absorption_template(spectrum, zabs, lognhi)

        # Rebinning and storing the absorption template
        wave_rest = spectrum.wavelength / (1. + spectrum.redshift)
        rebinned_abs_template = np.interp(wave_grid, wave_rest, abs_template, left=np.nan, right=np.nan)
        abs_templates.append(rebinned_abs_template)

    # Stacking the absorption templates
    abs_templates = np.stack(abs_templates, axis=0)
    #mean_template = np.mean(abs_templates, axis=0)
    median_template = np.median(abs_templates, axis=0)
    #std_template = np.std(abs_templates, axis=0)

    # Plotting the resulting stack
    fig, ax = plt.subplots(figsize=(12,6))
    ax.plot(wave_grid, median_template, color="k", label=rf"Median absorption template ($N={len(abs_templates)}$)")
    ax.set_xlabel(r"Rest-frame wavelength ($\AA$)")
    ax.set_ylabel(r"Median flux ($[10^{-17}\ erg\ s^{-1}\ cm^{-2}\ \AA^{-1}]$)")
    ax.set_xlim(1040, 1260)
    ax.set_ylim(0.)
    plt.grid(True, alpha=.3)
    plt.legend(loc="upper left", fontsize=10)
    plt.show()
    plt.close(fig)

    # Returning to the calling function
    return
