"""
This module contains functions to plot statistics of the cross-correlation analysis, in order to make accurate diagnostics of the program.
It currently contains the following functions:
- plot_correlation_vs_redshift: plots the correlation coefficients as a function of redshift for a given spectrum, through the cross-correlation analysis.
- plot_corrcoeff_vs_coretrans_2d: plots the 2D distribution of the correlation coefficient and core transmissions for a given spectrum at multiple redshift through the cross-correlation analysis.
- plot_distribution: plots the distribution of diverse parameters for a given list of processed spectra.
- select_spectra_for_statistics: selects a subset of spectra for statistics analysis in the `plot_distribution` function.
- plot_statistics: manages the behavior of the `plot-statistics` command, organizing the execution of the `plot_distribution` function.
"""

# Importing necessary libraries
from astropy.convolution import (convolve, Box1DKernel,)
from collections.abc import Sequence
from matplotlib.axes import Axes
from matplotlib.colors import is_color_like
import matplotlib.colors as mcolors
import matplotlib.cm as cm
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from matplotlib.typing import ColorType
import numpy as np
import os
import pandas as pd
from scipy.stats import (binned_statistic, gaussian_kde,)
from tqdm import tqdm

# Local imports
from src.desiqso.config import (settings, CROSS_CORRELATION_FIGURES_FOLDER, CORRELATION_PARAM_THRESHOLD, STATISTICS_PLOTS_FOLDER,)
from src.desiqso.constants import (C_KMS, Categories, ColNames, COLUMN_FILE_LABELS, Modes,)
from src.desiqso.models.dataset import AnalysisResults
from src.desiqso.models.profile import (Profile, ProfileManager,)
from src.desiqso.utils.helpers import normalize


# ================================
# Global variables for the plots
# ================================

# Global variable to store the sizes of the plots
plot_sizes = {
    ColNames.CORR_PROB  : [0, 0], 
    ColNames.CORR_COEFF : [-0.05, 0.9], 
    ColNames.CORR_PARAM : [-0.05, 1.05], 
    ColNames.CORE_TRANS : [-0.40, 0.80],
    ColNames.Z          : [2.5, 6.0], 
    ColNames.QSO_Z      : [2.5, 6.0], 
    ColNames.SNR        : [0, 50],
    ColNames.CNR        : [0, 50], 
    ColNames.GRADE      : [-0.5, 6.5], 
    ColNames.REL_SPEED  : [-2600, 2600],
}
# Defining the alpha value for each group
alphas = {
    Categories.CONFIRMED : 1.0,
    Categories.UNSURE    : .90,
    Categories.REJECTED  : .75,
    Categories.OTHER     : .50,
}

# Defining the markers for each group
markers = {
    Categories.CONFIRMED : "o",
    Categories.UNSURE    : "v",
    Categories.REJECTED  : "X",
    Categories.OTHER     : "s"
}
# Defining the markers size for each group
sizes = {
    Categories.CONFIRMED : 80,
    Categories.UNSURE    : 50,
    Categories.REJECTED  : 50,
    Categories.OTHER     : 20
}
# Defining the edgecolors for each group
edgecolors = {
    Categories.CONFIRMED : "red",
    Categories.UNSURE    : "orange",
    Categories.REJECTED  : "none",
    Categories.OTHER     : "none"
}

# Function to plot the correlation coefficients as a function of redshift for a given spectrum
def plot_correlation_vs_redshift(z_values : np.ndarray, correlation_coefficients : np.ndarray, core_transmissions : np.ndarray, core_transmission_levels : list, filename : str, profile : Profile, redshift : float, delta_z : float, SNR : float, show : bool = False, save : bool = True) -> None:
    """
    Plot the correlation coefficients as a function of redshift for a given spectrum.

    :param z_values: The redshift values of the spectrum.
    :type z_values: `np.ndarray`
    :param correlation_coefficients: The correlation coefficients between the spectrum and the synthetic H2 profile.
    :type correlation_coefficients: `np.ndarray`
    :param core_transmissions: The core transmissions of the synthetic H2 profile.
    :type core_transmissions: `np.ndarray`
    :param core_transmission_levels: The levels of the core transmissions.
    :type core_transmission_levels: `list`
    :param filename: The filename of the spectrum.
    :type filename: `str`
    :param profile_name: The name of the synthetic H2 profile used for the analysis.
    :type profile_name: `str`
    :param redshift: The redshift of the spectrum.
    :type redshift: `float`
    :param delta_z: The delta redshift of the spectrum.
    :type delta_z: `float`
    :param SNR: The signal-to-noise ratio of the spectrum.
    :type SNR: `float`

    :return: None

    Notes
    -----
    This function defaults to NOT showing the plot and saving it as a PNG file 
    in the `results/plots/` folder. The filename of the saved plot is derived from 
    the input `filename` parameter.
    """
    
    # =========
    # Configuration parameters
    # =========

    # Load the preliminary analysis results to retrieve the redshift from the preliminary analysis, if available
    AnalysisResults.load_preliminary_results(verbose=False)

    # Updating matplotlib parameters
    settings["xtick.top"]   = False
    settings["ytick.right"] = False
    plt.rcParams.update(**settings)

    # Extracting the name of the spectrum from the filename
    name = filename[5:-5]

    # =========
    # Computing and plotting
    # =========

    # Computing the values to plot
    correlation_coefficients = convolve(correlation_coefficients, Box1DKernel(3))
    core_transmissions       = convolve(core_transmissions, Box1DKernel(3))
    diff                     = normalize(correlation_coefficients-core_transmissions)
    prod                     = normalize(correlation_coefficients*(1-core_transmissions))
    core_transmission_levels = np.array(core_transmission_levels)

    # Initialize figure
    fig, ax1 = plt.subplots(figsize=(14,14))
    # Plotting the correlation coefficients as a function of redshift
    ax1.plot(z_values, correlation_coefficients, color="black", alpha=0.7, linewidth=2, label="A: Correlation coefficient")
    # Plotting the core transmission as a function of redshift
    ax2 = ax1.twinx()
    ax2.plot(z_values, core_transmissions, color="blue", alpha=0.7, linewidth=2, label="B: Core transmission")
    ax2.plot(z_values, diff, color="orange", alpha=0.7, linewidth=2, label="C: Normalized difference (A-B)")
    ax2.plot(z_values, prod, color="green", alpha=0.7, linewidth=2, label="D: Normalized product(A*(1-B))")
    for i in range(len(core_transmission_levels[0])):
        ax2.plot(z_values, convolve(core_transmission_levels[:,i], Box1DKernel(3)), alpha=0.3, linestyle="dashed", label=f"Core transmission for level J={i}")
    
    # Plotting the redshift values kept as best redshift
    max_correlation_index = np.nanargmax(correlation_coefficients)
    #ax2.axvline(x=z_values[max_correlation_index],                                                          color="cyan",    alpha=0.5, label="A: Corr. coeff. max.")
    #ax2.axvline(x=z_values[np.nanargmin(core_transmissions)],                                               color="green",  alpha=0.5, label="B: Core trans. min.")
    #ax2.axvline(x=z_values[np.nanargmax(-core_transmissions+correlation_coefficients)],                     color="orange", alpha=0.5, label="C: Maximum difference")
    #ax2.axvline(x=np.mean([z_values[max_correlation_index], z_values[np.nanargmin(core_transmissions)]]),   color="purple", alpha=0.5, label="D: Mean of A and B")
    
    # =========
    # Formatting plot
    # =========

    # Plotting the redshift value from the preliminary analysis, if available
    if filename in AnalysisResults._preliminary_results["confirmed_candidates"]["File Name"].tolist():
        # Retrieving the best fit redshift value from the preliminary analysis
        row = AnalysisResults._preliminary_results["confirmed_candidates"][AnalysisResults._preliminary_results["confirmed_candidates"]["File Name"] == filename].iloc[0]
        # Add a vertical line at the redshift value from the preliminary analysis
        ax1.axvline(x=row["Best fit redshift"], color="red", linewidth=5, linestyle="dashed", label="Redshift from preliminary analysis")
    
    # Displaying the delta-z value on the plot, along with the redshift value from the preliminary analysis, the best fit redshift value and the SNR level of the spectrum
    ax1.text(0.02, 0.98, rf"$\Delta z = {delta_z:.6f}$"+"\n"+rf"$z_{{QSO}} = {redshift:.6f}$"+"\n"+rf"$z_{{best}} = {z_values[max_correlation_index]:.6f}$"+"\n"+rf"$\mathrm{{SNR}} = {SNR:.1f}$", transform=ax1.transAxes, fontsize=12, va="top")

    # Defining the conversion functions
    def z_to_v(z):
        return C_KMS * ((z - redshift) / (1 + redshift))
    def v_to_z(v):
        return (v * (1 + redshift) / C_KMS) + redshift
    # Adding a secondary x-axis for velocity
    secax = ax1.secondary_xaxis("top", functions=(z_to_v, v_to_z))
    secax.set_xlabel(r"Velocity (km/s)")

    # Setting the y-axis limits
    ax1.set_ylim(-1.05, 1.05)
    ax2.set_ylim(-0.05, 1.05)

    # Labelling the plot
    ax1.set_xlabel("Redshift")
    ax1.set_ylabel("Correlation coefficient")
    ax2.set_ylabel("Excess core transmission\nNormalized quantities")

    # Setting the title
    title = f"Correlation coefficient / Excess core transmission as a function of redshift for spectrum\n{name}"
    title = title + f"\n({profile.legend_label})\n\n"
    plt.title(title)
    # Adding a grid
    ax1.grid(True)

    # Combining the legends of both axes
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)

    # =========
    # Saving and showing the plot
    # =========
    
    # Saving the plot, if required
    if save:
        plot_filename = os.path.join(CROSS_CORRELATION_FIGURES_FOLDER, f"redshift_vs_correlation_values/{name}_{profile.name}_snr-{SNR:.3f}.png")
        os.makedirs(os.path.dirname(plot_filename), exist_ok=True)
        plt.savefig(plot_filename)
    # Showing the plot, if required
    if show:
        plt.show()

    # Closing the plot to free memory
    plt.close(fig)

    # Return to the main programm
    return

# Function to plot the 2D distribution of the correlation coefficient and core transmissions for a given spectrum at multiple redshift through the cross-correlation analysis
def plot_corrcoeff_vs_coretrans_2d(z_values : np.ndarray, correlation_coefficients : np.ndarray, core_transmissions : np.ndarray, filename : str, profile : Profile, redshift : float, delta_z : float, SNR : float, show : bool = False, save : bool = True) -> None:
    """
    This function will plot the 2D distribution of the correlation coefficient and core transmissions for a given 
    spectrum at multiple redshift through the cross-correlation analysis, with a color scale corresponding to the 
    redshift values. It aims to provide the user with a visual representation of the correlation between the 
    correlation coefficient and core transmissions for different redshift values in order to help them in 
    identifying the best fit redshift.

    :param z_values: Array of redshift values corresponding to the correlation coefficient and core transmissions.
    :type z_values: np.ndarray
    :param correlation_coefficients: Array of correlation coefficients corresponding to the redshift values.
    :type correlation_coefficients: np.ndarray
    :param core_transmissions: Array of core transmissions corresponding to the redshift values.
    :type core_transmissions: np.ndarray
    :param filename: File name of the spectrum.
    :type filename: str
    :param profile: `Profile` object corresponding to the spectrum.
    :type profile: Profile
    :param redshift: Redshift value of the spectrum.
    :type redshift: float
    :param delta_z: Delta-z value of the spectrum.
    :type delta_z: float
    :param SNR: Signal-to-noise ratio of the spectrum.
    :type SNR: float
    :param show: Flag indicating whether to show the plot.
    :type show: bool
    :param save: Flag indicating whether to save the plot.
    :type save: bool
    """

    # =========
    # Configuration parameters
    # =========

    # Load the preliminary analysis results to retrieve the redshift from the preliminary analysis, if available
    AnalysisResults.load_preliminary_results(verbose=False)

    # Updating matplotlib parameters
    settings["xtick.top"]   = True
    settings["ytick.right"] = True
    plt.rcParams.update(**settings)

    # Extracting the name of the spectrum from the filename
    name = filename[5:-5]

    # =========
    # Plotting
    # =========

    # Initialize figure
    fig, ax = plt.subplots(figsize=(14,14))
    # Plotting the 2D distribution of the correlation coefficient and core transmissions for a given spectrum at multiple redshift through the cross-correlation analysis, with a color scale corresponding to the redshift values
    sc = ax.scatter(correlation_coefficients, core_transmissions, c=z_values, cmap="viridis", s=75)
    # Displaying colorbar
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Redshift (z)")

    # =========
    # Formatting plot
    # =========

    # Plotting the redshift value from the preliminary analysis, if available
    if filename in AnalysisResults._preliminary_results["confirmed_candidates"]["File Name"].tolist():
        # Retrieve the redshift value from the preliminary analysis
        z = AnalysisResults._preliminary_results["confirmed_candidates"][AnalysisResults._preliminary_results["confirmed_candidates"]["File Name"] == filename].iloc[0]["Best fit redshift"]
        # Retrieve the index corresponding to the point whose redshift is closer to the redshift from the preliminary analysis
        idx = np.abs(z_values - z).argmin()
        # Plotting the redshift value from the preliminary analysis on the 2D distribution
        ax.scatter(correlation_coefficients[idx], core_transmissions[idx], color="red", marker="x", s=500, label="Redshift from preliminary analysis")
        # Displaying legend
        ax.legend(loc="upper right")

    # Retrieving the index of the point with the maximum correlation coefficient
    max_correlation_index = np.nanargmax(correlation_coefficients)

    # Displaying the delta-z value on the plot, along with the redshift value from the preliminary analysis, the best fit redshift value and the SNR level of the spectrum
    ax.text(0.02, 0.98, rf"$\Delta z = {delta_z:.6f}$"+"\n"+rf"$z_{{QSO}} = {redshift:.6f}$"+"\n"+rf"$z_{{best}} = {z_values[max_correlation_index]:.6f}$"+"\n"+rf"$\mathrm{{SNR}} = {SNR:.1f}$", transform=ax.transAxes, fontsize=12, va="top")

    # Setting x-axis and y-axis limits
    ax.set_xlim(correlation_coefficients.min() - 0.05, correlation_coefficients.max() + 0.05)
    ax.set_ylim(core_transmissions.min() - 0.05, core_transmissions.max() + 0.05)

    # Setting x-axis and y-axis labels
    ax.set_xlabel("Correlation coefficient")
    ax.set_ylabel("Excess core transmission")

    # Setting the title
    title = f"Correlation coefficient as a function of excess core transmission\n{name}"
    title = title + f"\n({profile.legend_label})\n\n"
    plt.title(title)
    # Adding a grid
    ax.grid(True, alpha=0.3)

    # =========
    # Saving and showing the plot
    # =========

    # Saving the plot, if required
    if save:
        plot_filename = os.path.join(CROSS_CORRELATION_FIGURES_FOLDER, f"correlation-coefficient_vs_core-transmission/{name}_{profile.name}_SNR-{SNR:.2f}.png")
        os.makedirs(os.path.dirname(plot_filename), exist_ok=True)
        plt.savefig(plot_filename)
    # Showing the plot, if required
    if show:
        plt.show()

    # Closing the plot to free memory
    plt.close(fig)

    # Return to main program
    return

# Function to plot statistics distribution as scatter (with contour levels) or bin plot using a list of tuples containing the names of the statistics to plot
def plot_distribution(plot_pairs : list[tuple[str,str]], thresholds : dict[str, tuple[float]], profile_name : str, category_col : str = ColNames.CATEGORY, color_col : str = ColNames.GRADE, mode : str = Modes.ALL, data : pd.DataFrame = None, savepath : str = None, add_label : str = None) -> None:
    """
    Main function to plot statistics distribution as scatter (with contour levels) 
    or bin plot using a list of tuples containing the names of the statistics to 
    plot. It also applies the given thresholds to the data as a mask before plotting.

    :param plot_pairs: List of tuples containing the names of the statistics to plot.
    :type plot_pairs: list[tuple[str,str]]
    :param thresholds: Dictionary containing the minimum and maximum values for each statistic.
    :type thresholds: dict[str, tuple[float]]
    :param profile_name: Name of the synthetic profile.
    :type profile_name: str
    :param category_col: Name of the column to use for categorizing the data. Defaults to ColNames.CATEGORY.
    :type category_col: str
    :param result_table: Table containing the results of the cross-correlation analysis.
    :type result_table: pd.DataFrame
    :param color_col: Name of the column to use for the colormapping in the scatter plots.
    :type color_col: str
    :param mode: Mode of the analysis. Can be "all" or "random".
    :type mode: str
    :param data: Data to plot. If None, the data is loaded from the results table.
    :type data: pd.DataFrame
    :param savepath: Path to save the plot. If None, the plot is saved in a default folder.
    :type savepath: str
    :param add_label: Label to add to the plot. If None, the label is not added.
    :type add_label: str
    """

    # =========
    # Configuration parameters
    # =========

    # Turn off interactive mode to prevent displaying bugs
    plt.ioff()
    # Update plot settings
    settings["ytick.right"] = True
    settings["xtick.top"]   = True
    plt.rcParams.update(**settings)

    # Initialize the data to plot using the thresholds
    if data is None:
        # Load data from the results table using the survey tool
        data = AnalysisResults.results_survey(mode, thresholds_dict=thresholds, profile_name=profile_name,)

    # Loop on the data and the associated mode
    for x_key, y_key in tqdm(plot_pairs, desc="Plotting statistics", unit="plot"):

        # Inform user
        tqdm.write(f"[INFO] Plotting {x_key} vs {y_key}...")

        # Setting plot type depending on the x-axis values
        PLOT_TYPE = "bin" if x_key in [ColNames.Z, ColNames.SNR, ColNames.GRADE] else "scatter"
        # Setting the plot type for the case of CNR
        if x_key == ColNames.CNR and y_key == ColNames.CORE_TRANS:
            PLOT_TYPE = "bin"
    
        # Creating the figure and axis
        _, ax = plt.subplots(figsize=(12,8))

        # Retrieving the x and y data from the filtered data
        x_data = data[x_key]
        y_data = data[y_key]

        # ==========
        # Contours
        # ==========

        # Plotting the contours only in "scatter" mode
        if PLOT_TYPE == "scatter" and category_col != "Mock Flag":
            # Calling the function plotting the contours
            plot_distribution_with_contours(x_data, y_data, ax=ax)
        
        # If the plot mode is set to "bin"
        if PLOT_TYPE == "bin":
            # If the x-key is "grade"
            if x_key == ColNames.GRADE:
                # Calling the function dealing with the "grade" case
                plot_grade_bin(x_data, y_data, ax=ax)

            # Else, for the regular cases
            else:
                # Calling the dedicated function
                plot_standard_bin(x_data, y_data, ax=ax)

        # If the plot mode is set to "scatter"
        else:
            # Calling the function to plot the scatter
            plot_scatter(data, x_key, y_key, ax=ax, category_col=category_col, color_col=color_col)
        
        # =========
        # Plot formatting
        # =========

        # Plotting the line corresponding to the threshold value of the correlation parameter
        if x_key == ColNames.CORR_PARAM:
            plt.axvline(x=CORRELATION_PARAM_THRESHOLD, color="black", linestyle="--", linewidth=2)
        if y_key == ColNames.CORR_PARAM:
            plt.axhline(y=CORRELATION_PARAM_THRESHOLD, color="black", linestyle="--", linewidth=2)

        # Displaying the number of spectra used
        #ax.text(0.05, 0.05,f"N = {len(data[x_key])}",transform=ax.transAxes,fontsize=12,va='top')
        
        # Generating plot title
        title = f"{x_key} vs. {y_key} distribution"
        # Adding the result table name to the title
        title += f"\nSynthetic profile used: {profile_name}"
        # Adding the mode to the title (if not all)
        if mode != Modes.ALL:
            title += f"\nMode: {mode}"
        # Adding the additional label to the title (if provided)
        if add_label is not None:
            title += f"\n{add_label}"
        # Adding the threshold values to the title
        for key, (min_val, max_val) in thresholds.items():
            if min_val is not None or max_val is not None:
                title += f"\n{key} threshold: {min_val if min_val is not None else 'None'} - {max_val if max_val is not None else 'None'}"

        # Plot title and axis legend
        #plt.title(title)
        if x_key == ColNames.CORR_COEFF and y_key == ColNames.CORE_TRANS:
            plt.xlabel(r"$\rho$", fontsize=14)
            plt.ylabel(r"$\Delta_{core}$", fontsize=14)
        else:
            plt.xlabel(x_key)
            plt.ylabel(y_key)
        # Adding a grid to the plot
        #plt.grid(True, alpha=.5)
        # Plotting the legend only in "scatter" mode
        if PLOT_TYPE == "scatter":
            # If the column for categorizing the data is ColNames.CATEGORY, we use the predefined colors and markers for each category
            if category_col == ColNames.CATEGORY:
                if len(data) != 59307:
                    # Defining the marker legend
                    marker_legend = [Line2D([0], [0], marker=marker, color="black", linestyle="None", markersize=8, label=f"{group}", markeredgecolor=edgecolors[group], linewidth=1.,) for group, marker in markers.items()]
                    # Adding the legend to the plot
                    plt.legend(handles=marker_legend, title=f"Categories", loc="upper right")
                else:
                    # Defining the marker legend
                    marker_legend = [Line2D([0], [0], marker=marker, color="black", linestyle="None", markersize=8, label=f"{group.capitalize()}", markeredgecolor=edgecolors[group], linewidth=1.,) for group, marker in {Categories.CONFIRMED:"o",Categories.UNSURE:"v", Categories.REJECTED:"X",}.items()]
                    # Adding the legend to the plot
                    plt.legend(handles=marker_legend, loc="upper right", frameon=False)
            
            # If the column for categorizing the data is "Mock Flag", we use a personnalized legend
            if category_col == "Mock Flag":
                # Defining the marker legend
                marker_legend = [Line2D([0], [0], marker="o", color="black", linestyle="None", markersize=8, label=r"with H$_2$", linewidth=1.,), Line2D([0], [0], marker="x", color="black", linestyle="None", markersize=8, label=r"no H$_2$", linewidth=1.,)]
                # Adding the legend to the plot
                plt.legend(handles=marker_legend, loc="upper right", frameon=False)

        # Setting the plot limits
        plt.xlim(plot_sizes[x_key][0], plot_sizes[x_key][1])
        plt.ylim(plot_sizes[y_key][0], plot_sizes[y_key][1])

        # ============
        # Saving plot
        # ============
            
        # Generating plot name
        plot_name = f"{COLUMN_FILE_LABELS[x_key]}_vs_{COLUMN_FILE_LABELS[y_key]}_distribution"
        # Adding thresholds to the plot name
        for key, (min_val, max_val) in thresholds.items():
            if min_val is not None or max_val is not None:
                plot_name += f"_{COLUMN_FILE_LABELS[key]}-{min_val if min_val is not None else 'None'}-{max_val if max_val is not None else 'None'}"
        # Generating plot path, adding the mode and profile name to the path
        if savepath is None:
            savepath = os.path.join((STATISTICS_PLOTS_FOLDER), f"{profile_name}_{mode}_color-{COLUMN_FILE_LABELS[color_col]}/")
        # If the directory does not exist, create it
        os.makedirs(savepath, exist_ok=True)
        plt.savefig(savepath + f"{plot_name}.png", dpi=600)

        # Closing the figure
        plt.close()

        # Inform the user
        tqdm.write(f"[INFO] Plot saved to {savepath}{plot_name}\n")

# Function to plot a 2D contours of the distribution in a scatter plot
def plot_distribution_with_contours(x_data : pd.DataFrame, y_data : pd.DataFrame, ax : plt.Axes) -> None:
    """
    This function plots on the provided axis the selected 2D distribution contours using a 2D Gaussian Kernel Density Estimate.

    :param x_data: The x-axis data to plot.
    :type x_data: pd.DataFrame
    :param y_data: The y-axis data to plot.
    :type y_data: pd.DataFrame
    :param ax: The axis to plot on.
    :type ax: plt.Axes
    """

    # Computing the minimum and maximum values of the data distribution
    xmin, xmax = min(x_data), max(x_data)
    ymin, ymax = min(y_data), max(y_data)
    
    # If there are no valid spectra
    if len(x_data) == 0:
        # Inform user
        print("[WARNING] No valid spectra found with the provided parameters.\n")
        # Exit program with an error
        os._exit(1)

    # Creating the kernel density estimate using a 2D Gaussian Kernel
    values = np.vstack([x_data, y_data])
    kde = gaussian_kde(values)

    # Creating the grid fro the contour levels
    X, Y = np.mgrid[xmin:xmax:200j, ymin:ymax:200j]
    # Evaluating the density on the grid and reshaping the resulting kernel density estimate
    positions = np.vstack([X.ravel(), Y.ravel()])
    Z = np.reshape(kde(positions), X.shape)    

    # Sorting the resulting kernel density estimate
    Z_sorted = np.sort(Z.ravel())[::-1]
    # Obtaining the cumulative distribution
    cdf = np.cumsum(Z_sorted)
    # Normalizing the cumulative distribution
    cdf /= cdf[-1]

    # Initializing the contour levels
    levels = []
    # Loop on levels corresponding to 1σ, 2σ, 3σ
    for sigma in [0.393, 0.865, 0.989]:
        # Obtaining the level corresponding to the sigma
        levels.append(Z_sorted[np.searchsorted(cdf, sigma)])

    # Sorting the levels
    levels = np.sort(levels)

    # Plotting the contours and adding labels
    contours = ax.contour(X, Y, Z, levels=levels, colors=["r","g","b"], linewidths=2.5)
    fmt = {levels[0]: r"3$\sigma$", levels[1]: r"2$\sigma$", levels[2]: r"1$\sigma$"}
    ax.clabel(contours, fmt=fmt, inline=True, fontsize=10)

# This function plots a binned scatter plot for each grade
def plot_grade_bin(x_data : pd.DataFrame, y_data : pd.DataFrame, ax : plt.Axes) -> None:
    """
    This function plots a binned scatter plot for each grade (x-axis values).

    :param x_data: The x-axis data to plot (the grades).
    :type x_data: pd.DataFrame
    :param y_data: The y-axis data to plot.
    :type y_data: pd.DataFrame
    :param ax: The axis to plot on.
    :type ax: plt.Axes
    """

    # Retrieving the unique grades and sorting them
    grades = sorted(set(x_data))

    # Initializing the lists containing the means and the standard deviations for each grade
    means = []
    stds = []
    # Loop on the grades
    for grade in grades:
        # Filtering the data for the current grade
        y_g = [y for x, y in zip(x_data, y_data) if x == grade]
        # Computing the mean and the standard deviation
        means.append(np.mean(y_g))
        stds.append(np.std(y_g))
    # Plotting the error bar plot
    ax.errorbar(grades, means, yerr=stds, xerr=[0.5]*len(grades), fmt="o", color="black", ecolor="black", capsize=4, capthick=1)

# This function plots a binned scatter plot for the provided data
def plot_standard_bin(x_data : pd.DataFrame, y_data : pd.DataFrame, ax : plt.Axes) -> None:
    """
    This function plots a binned scatter plot for the provided data. The x-axis values 
    are binned in 20 bins and the y-axis values are plotted as error bars.

    :param x_data: The x-axis data to plot.
    :type x_data: pd.DataFrame
    :param y_data: The y-axis data to plot.
    :type y_data: pd.DataFrame
    :param ax: The axis to plot on.
    :type ax: plt.Axes
    """

    # Creating the binned statistic
    bin_means, bin_edges, _ = binned_statistic(x_data, y_data, statistic="mean", bins=30)
    bin_std, _, _ = binned_statistic(x_data, y_data, statistic="std", bins=bin_edges)
    # Computing the bin centers and widths
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_widths = (bin_edges[1:] - bin_edges[:-1]) / 2
    # Plotting the error bar plot
    ax.errorbar(bin_centers, bin_means, xerr=bin_widths, yerr=bin_std, fmt="o", color="black", ecolor="black", capsize=4, capthick=1)

# This function plots a scatter plot for the provided data
def plot_scatter(data : pd.DataFrame, x_key : str, y_key : str, ax : plt.Axes, category_col : str =  ColNames.CATEGORY, color_col : str = ColNames.QSO_Z) -> None:
    """
    Plots a scatter plot representing the provided data distribution, with colormapping.

    :param data: The data to plot.
    :type data: pd.DataFrame
    :param x_key: The key corresponding to the x-axis values.
    :type x_key: str
    :param y_key: The key corresponding to the y-axis values.
    :type y_key: str
    :param category_col: The key corresponding to the column to use for the categories. Defaults to ColNames.CATEGORY.
    :type category_col: str
    :param color_col: The key corresponding to the column to use for the colormapping.
    :type color_col: str
    :param ax: The axis to plot on.
    :type ax: plt.Axes
    """

    # Ordering the categories for a better visualization
    categories = [Categories.OTHER, Categories.REJECTED, Categories.UNSURE, Categories.CONFIRMED]

    # Dictionnary for the colormap values
    colormap_values = {ColNames.GRADE : [0.0, 6.0], ColNames.QSO_Z : [2.6, 6.0], ColNames.SNR : [1.5, 15.0], ColNames.CNR : [0.5, 15.0]}
    colormap_palettes = {ColNames.GRADE : "viridis", ColNames.QSO_Z : "rainbow", ColNames.SNR : "rainbow", ColNames.CNR : "rainbow"}
    colormap_ticks = {ColNames.GRADE : [0, 1, 2, 3, 4, 5, 6], ColNames.QSO_Z : [2.6, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0], ColNames.SNR : [1.5, 3.0, 4.5, 6.0, 7.5, 9.0, 10.5, 12.0, 15.0], ColNames.CNR : [0.5, 1.5, 3.0, 4.5, 6.0, 7.5, 9.0, 10.5, 12.0, 15.0]}

    # Setting the normalization for the colorbar based on color column chosen
    if color_col == ColNames.QSO_Z:
        norm = mcolors.PowerNorm(gamma=0.4, vmin=colormap_values[color_col][0], vmax=colormap_values[color_col][1])
    elif color_col in [ColNames.SNR, ColNames.CNR]:
        norm = mcolors.PowerNorm(gamma=0.3, vmin=colormap_values[color_col][0], vmax=colormap_values[color_col][1])
    else:
        norm = mcolors.Normalize(vmin=colormap_values[color_col][0], vmax=colormap_values[color_col][1])

    # If the column to use for categorizing the data is the "Category" column, we use the predefined categories
    if category_col == ColNames.CATEGORY:
        # Loop on the data groups
        for category in categories:
            # Filtering the data for the current group
            group = data[data[ColNames.CATEGORY] == category]
            # Retrieving the x and y values related to the current data group
            x_values = group[x_key]
            y_values = group[y_key]
            color_vals = group[color_col]
            # Scatter plot of the current data group
            plt.scatter(x_values, y_values, c=color_vals, cmap=colormap_palettes[color_col], norm=norm, marker=markers[category], s=sizes[category], alpha=alphas[category], edgecolors=edgecolors[category], linewidths=1.,)
    
    # If the column to use for categorizing the data is the "Mock Flag" column, we use the "Mock" and "Real" categories
    elif category_col == "Mock Flag":
        # Retrieving the data table for the "Real" category
        real_group = data[~data["Mock Flag"]].copy()
        # Scatter plot for the "Real" category
        plt.scatter(real_group[x_key], real_group[y_key], c=real_group[color_col], cmap=colormap_palettes[color_col], norm=norm, marker="x", s=50, alpha=0.5, edgecolors="none", linewidths=1.,)
        # Plotting 2D contours for the "Real" category
        plot_kde_contour(plt.gca(), real_group[x_key].to_numpy(), real_group[y_key].to_numpy(), probabilities=[0.393, 0.865, 0.989], color=["blue", "green", "red"])
        # Retrieving the data table for the "Mock" category
        mock_group = data[data["Mock Flag"]].copy()
        # Scatter plot for the "Mock" category
        plt.scatter(mock_group[x_key], mock_group[y_key], c=mock_group[color_col], cmap=colormap_palettes[color_col], norm=norm, marker="o", s=80, alpha=0.8, edgecolors="black", linewidths=1.,)
        # Plotting 2D contours for the "Mock" category
        plot_kde_contour(plt.gca(), mock_group[x_key].to_numpy(), mock_group[y_key].to_numpy(), probabilities=[0.393, 0.865, 0.989], color=["blue", "green", "red"])

    # If the keys are the correlation coefficient and the core transmission
    if x_key == ColNames.CORR_COEFF and y_key == ColNames.CORE_TRANS:
        # Creating an array of correlation coefficients
        corr_coeffs = np.linspace(0.001, 1., 100)
        # Computing the corresponding core transmission representing the correlation parameter threshold
        core_trans = 1 - (CORRELATION_PARAM_THRESHOLD / corr_coeffs)
        # Plotting the correlation parameter threshold
        ax.plot(corr_coeffs, core_trans, color="black", linestyle="--", linewidth=2)
        # Position the label along the curve
        x_label = 0.32
        y_label = 1 - (CORRELATION_PARAM_THRESHOLD / x_label)
        # Calculate the local slope
        slope = CORRELATION_PARAM_THRESHOLD / x_label**2
        # Convert the slope to an angle in screen coordinates
        p1 = ax.transData.transform((x_label, y_label))
        p2 = ax.transData.transform((x_label + 0.01, y_label + slope * 0.01))
        angle = np.degrees(np.arctan2(p2[1] - p1[1], p2[0] - p1[0]))
        # Show the label
        ax.text(x_label, y_label, rf"$C={CORRELATION_PARAM_THRESHOLD:.2f}$", rotation=angle+5, rotation_mode="anchor", ha="center", va="bottom", fontsize=10, color="black")

    # Creating the colorbar and initializing it
    sm = cm.ScalarMappable(cmap=colormap_palettes[color_col], norm=norm)
    sm.set_array([])
    # Adding the colorbar to the plot
    cbar = plt.colorbar(sm, ax=ax)
    # Labeling the colorbar
    colorbar_label = color_col if color_col != ColNames.QSO_Z else r"$z_{\mathrm{em}}$"
    cbar.set_label(colorbar_label)
    # Setting the colorbar ticks
    cbar.set_ticks(colormap_ticks[color_col])
    cbar.set_ticklabels([str(t) for t in colormap_ticks[color_col]])

def plot_kde_contour(ax: Axes, x: np.ndarray, y: np.ndarray, probabilities: float | Sequence[float] = 0.9545, gridsize: int = 200, color: ColorType | Sequence[ColorType] = "black", linewidth: float = 1.5,) -> None:
    """
    Plot 2D KDE contours enclosing specified probability levels.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes on which to draw the contours.
    x, y : numpy.ndarray
        Coordinates of the data points.
    probabilities : float or sequence of float, default=0.9545
        Probability levels enclosed by the contours, between 0 and 1.
        For example, 0.6827 and 0.9545 correspond approximately to
        the 1-sigma and 2-sigma levels of a bivariate Gaussian.
    gridsize : int, default=200
        Number of grid points along each axis.
    color : matplotlib color or sequence of matplotlib colors, default="black"
        Color of each contour. If a sequence is provided, it must have
        the same length as `probabilities`.
    linewidth : float, default=1.5
        Contour line width.

    Returns
    -------
    None
    """

    # Convert probabilities and colors to lists
    if np.isscalar(probabilities):
        probabilities = [float(probabilities)]
    else:
        probabilities = list(probabilities)

    if isinstance(color, str) or is_color_like(color):
        colors = [color] * len(probabilities)
    else:
        colors = list(color)

    if len(colors) != len(probabilities):
        raise ValueError("`color` must be a single color or have the same length as `probabilities`.")

    if any(not 0 < p < 1 for p in probabilities):
        raise ValueError("All probabilities must be strictly between 0 and 1.")

    if gridsize < 2:
        raise ValueError("`gridsize` must be at least 2.")

    # Remove invalid values
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if x.shape != y.shape:
        raise ValueError("`x` and `y` must have the same shape.")

    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]

    if x.size < 3:
        raise ValueError("At least three valid data points are required.")

    # Estimate the 2D probability density
    kde = gaussian_kde(np.vstack([x, y]))

    # Evaluate the KDE on a regular grid
    x_grid = np.linspace(x.min(), x.max(), gridsize)
    y_grid = np.linspace(y.min(), y.max(), gridsize)
    X, Y = np.meshgrid(x_grid, y_grid)

    Z = kde(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)

    # Sort grid densities from highest to lowest
    z_sorted = np.sort(Z.ravel())[::-1]
    cumulative_probability = np.cumsum(z_sorted)
    cumulative_probability /= cumulative_probability[-1]

    # Find the density threshold for each probability level
    thresholds = []

    for probability in probabilities:
        threshold_index = np.searchsorted(cumulative_probability, probability)
        threshold_index = min(threshold_index, len(z_sorted) - 1)
        thresholds.append(z_sorted[threshold_index])

    # Matplotlib expects contour levels to be strictly increasing
    contour_data = sorted(zip(thresholds, colors),key=lambda item: item[0],)

    levels, contour_colors = zip(*contour_data)

    ax.contour(X, Y, Z, levels=levels, colors=contour_colors, linewidths=linewidth,)

    return

# Entry point for `plot-statistics` command
def plot_statistics(plot_pairs : list[tuple[str, str]], thresholds : dict[str, tuple[float]], color_col : str = ColNames.GRADE, mode : str = Modes.ALL) -> None:
    """
    This function manages the behavior of the `plot-statistics` command. It contains
    an option to plot the evolution of certain distribution with the SNR. It takes as 
    input a list of tuples containing the names of the statistics to plot.

    :param plot_pairs: List of tuples containing the names of the statistics to plot.
    :type plot_pairs: list[tuple[str, str]]
    :param thresholds: Dictionary containing the minimum and maximum values for each statistic.
    :type thresholds: dict[str, tuple[float]]
    :param color_col: Name of the column to use for the colormap. Defaults to ColNames.GRADE.
    :type color_col: str
    :param mode: Mode of the analysis. See the `Modes` enum. Defaults to Modes.ALL.
    :type mode: str
    """
    
    # Loading cross-correlation analysis results
    AnalysisResults.load_results()
    # Loading all the synthetic profiles
    ProfileManager.load_all()

    # Loop on the result tables
    for profile_name in ProfileManager._profiles.keys():

        # Calling function to plot the p-value and core transmission distribution of all the processed spectra
        plot_distribution(
            plot_pairs      =   plot_pairs,         # Pairs of analysis parameters to plot
            thresholds      =   thresholds,         # Dictionary containing the minimum and maximum values for each analysis parameter
            profile_name    =   profile_name,       # Name of the synthetic profile
            color_col       =   color_col,          # Name of the column to use for the colormap
            mode            =   mode,               # Mode of the analysis
        )
