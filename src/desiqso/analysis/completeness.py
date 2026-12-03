"""
This module contains functions to perform the completeness and purity analysis of the mock spectra sample.

This module contains the following functions:
- `create_mock_spectra_sample`: Function to create a sample of mock spectra with the same SNR and 
redshift distribution as the real sample.
- `completeness_analysis`: Function to perform the complete mock analysis for a given total column 
density.
- `snr_sample_completeness`: Function to compute the number of true positives, false positives, 
true negatives and false negatives in the mock spectra sample for different SNR thresholds.
- `qsoz_sample_completeness`: Function to compute the number of true positives, false positives, 
true negatives and false negatives in the mock spectra sample for different QSO-Z slices.
- `plot_completeness_purity_snr`: Function to plot the completeness and purity of the mock spectra 
sample and for different SNR thresholds as a function of the total column density.
- `completeness_analysis_qsoz`: Function to plot the completeness and purity of the mock spectra 
sample for different QSO-Z slices and for different total column density.
- `run_completeness_analysis`: Function to perform the completeness and purity analysis of the mock 
spectra sample.
"""

# Packages import
import matplotlib.pyplot as plt
from math import log10
import numpy as np
import os
import operator
import pandas as pd
import pickle
from tqdm import tqdm

# Local imports
from src.desiqso.analysis.absorption import compute_h2_absorption_masks
from src.desiqso.analysis.cross_correlation import run_cross_correlation_analysis
from src.desiqso.config import (CORRELATION_PARAM_THRESHOLD, RESULTS_FOLDER, settings, SNR_THRESHOLD, REDSHIFT_RANGE,)
from src.desiqso.constants import (COLUMN_FILE_LABELS, DESI_RESOLUTION_POWER, Categories, ColNames, Modes,)
from src.desiqso.data.loader import load_spectrum_from_filename
from src.desiqso.models.dataset import AnalysisResults
from src.desiqso.models.profile import  (ProfileManager, Profile,)
from src.desiqso.models.results import CrossCorrelationResult
from src.desiqso.models.spectrum import SpectrumRecord
from src.desiqso.utils.helpers import compute_column_weights
from src.desiqso.visualization.spectra import plot_spectrum_from_row
from src.desiqso.visualization.statistics import plot_distribution

# Function to create a sample of mock spectra with the same SNR and redshift distribution as the real sample
def create_mock_spectra_sample(profile_to_add : Profile, folder : str) -> tuple[np.ndarray[SpectrumRecord], dict[str, SpectrumRecord]]:
    """
    This function creates a sample of mock spectra using spectra from the DESI 
    survey with high-SNR and low-chance of H₂. It adds a synthetic H₂ profile to
    some of them, selected randomly. It also adds noise to all of the spectra to
    simulate the SNR distribution of the real sample.

    :param profile_to_add: The synthetic H₂ profile to add to the mock spectra.
    :type profile_to_add: Profile
    :param folder: The folder to save the mock spectra.
    :type folder: str
    :return tuple[np.ndarray[SpectrumRecord], dict[str, SpectrumRecord]]: A tuple 
    containing the array of mock spectra and the dictionnary of the mock spectra
    in which H₂ was added.
    """

    # ====================
    # Sample selection
    # ====================

    # Inform user
    print("[INFO] Selecting sample for mock spectra creation...")

    # Loading the cross-correlation analysis results
    AnalysisResults.reload(verbose=False)
    # Retrieving the table corresponding to the spectra with high-SNR
    table = AnalysisResults.results_survey(mode=Modes.ALL, profile_name="best", thresholds_dict={ColNames.SNR : (15.0, None), ColNames.QSO_Z : (REDSHIFT_RANGE[0], None)})
    # List of the filenames of the spectra selected
    filenames = table[ColNames.FILENAME].tolist()
    # List of 1000 randomly selected filenames to add the synthetic profile, using a fixed random seed for reproductibility
    mock_spectra_list = table[ColNames.FILENAME].sample(n=1000, replace=False, random_state=42).to_list()
    # Create complete synthetic profile to add to the mock spectra
    profile_to_add = profile_to_add.get_complete_profile()

    # ====================
    # Creating and saving the mock spectra
    # ====================

    # Initialize dictionary containing the filenames and corresponding records of the mock spectra
    mock_spectra = []
    # Initialize dictionary containing the filenames and corresponding records of the real spectra
    true_mock_spectra = {}

    # Retrieving the table corresponding to the parent sample
    copy = AnalysisResults.results_survey(thresholds_dict={ColNames.SNR : (3.0, None), ColNames.QSO_Z : (REDSHIFT_RANGE[0], None)})

    # Randomly choosing the target SNR from the real spectra population to reproduce its SNR distribution, using a fixed seed for reproductibility
    snr_values = copy[ColNames.SNR].sample(n=len(filenames), random_state=42).to_list()

    # Looping over the filenames
    for i, filename in enumerate(tqdm(filenames, desc="Creating mock spectra...", unit="spectra")):

        # Opening the `.fits` file corresponding as a `SpectrumRecord` instance
        record = load_spectrum_from_filename(filename)

        # If the spectrum is selected to become a true mock spectrum
        if filename in mock_spectra_list:
            # Rebinning the synthetic profile to match the record
            mask_data, _, flux_rebinned = compute_h2_absorption_masks(record.wavelength, record.redshift, profile_to_add, record.mask)
            # Find the indices of the data points that are not masked
            indices = np.where(mask_data)[0]
            # Creating the slice for the synthetic profile
            indices_slice = slice(max(0, indices[0]-100), indices[-1]+100)
            # Normalizing the spectrum
            continuum = record.continuum
            record.flux /= continuum
            # Adding the synthetic profile to the original spectrum
            record.flux[indices_slice] *= flux_rebinned[indices_slice]
            # Returning to the original units
            record.flux *= continuum
            
        # Selecting a random SNR
        snr = snr_values[i]
        # If the target SNR is greater than the current SNR, continue
        if snr > record.snr:
            mock_spectra.append(record)
            if filename in mock_spectra_list:
                true_mock_spectra[filename] = record
            continue
        # Computing the noise
        sigma = np.abs(record.flux)/snr
        noise = np.random.normal(0, sigma, len(record.wavelength))
        # Adding the noise to the flux
        record.flux += noise
        # Updating the error
        record.err = np.full_like(record.err, sigma)
        # If the SNR is below the threshold
        if record.snr < SNR_THRESHOLD:
            continue
        # Adding the record to the list
        mock_spectra.append(record)
        # If the spectrum is selected to become a true mock spectrum
        if filename in mock_spectra_list:
            # Adding it to the dictionary
            true_mock_spectra[filename] = record

    # Converting the list to an array for easier handling
    mock_spectra = np.asarray(mock_spectra)
    
    # ====================
    # Plotting the SNR and redshift distributions to ensure they are similar
    # ====================

    # Turn interactive mode off
    plt.ioff()

    # Updating the matplotlib settings
    settings["xtick.top"] = True
    plt.rcParams.update(**settings)
    # Creating the figure and axis
    _, ax = plt.subplots(figsize=(12,8))
    # Setting the labels and title of the plot
    plt.xlabel(ColNames.SNR)
    plt.ylabel("Percentage of total spectra")
    plt.title("Distribution of SNR for both samples")
    # Setting the limits of the plot
    plt.xlim(3, 20)
    # Converting the records properties to a DataFrame
    sample_data = pd.DataFrame({ColNames.SNR : [record.snr for record in mock_spectra], ColNames.Z : [record.redshift for record in mock_spectra]})
    # Selecting the part of the table with non-NaN values for the column to plot
    sample_data_to_plot = sample_data.dropna(subset=[ColNames.SNR, ColNames.Z])
    sample_data_to_plot[ColNames.SNR].hist(bins=np.arange(3, 20.25, 0.25), weights=compute_column_weights(sample_data_to_plot, ColNames.SNR), ax=ax, edgecolor='black', label=rf"Mock spectra sample ($N={len(sample_data_to_plot)}$)", histtype='step', linewidth=2)
    # Selecting the part of the table with non-NaN values for the column to plot
    data_to_plot = copy.dropna(subset=[ColNames.SNR, ColNames.QSO_Z])
    data_to_plot[ColNames.SNR].hist(bins=np.arange(3, 20.25, 0.25), weights=compute_column_weights(data_to_plot, ColNames.SNR), ax=ax, edgecolor='red', label=rf"Search sample ($N={len(data_to_plot)}$)", histtype='step', linewidth=2)
    # Setting the legend
    ax.legend(loc='upper right')
    # Saving the figure
    plt.savefig(f"{folder}SNR_distribution.png", dpi=300)
    # Closing figure
    plt.close()

    # Creating the figure and axis
    _, ax = plt.subplots(figsize=(12,8))
    # Setting the labels and title of the plot
    plt.xlabel(ColNames.Z)
    plt.ylabel("Percentage of total spectra")
    plt.title("Distribution of redshifts for both samples")
    # Setting the limits of the plot
    plt.xlim(2.6, 6)
    # Selecting the part of the table with non-NaN values for the column to plot
    sample_data_to_plot[ColNames.Z].hist(bins=np.arange(2.6, 6, 0.20), weights=compute_column_weights(sample_data_to_plot, ColNames.Z), ax=ax, edgecolor='black', label=rf"Mock spectra sample ($N={len(sample_data_to_plot)}$)", histtype='step', linewidth=2)
    # Selecting the part of the table with non-NaN values for the column to plot
    data_to_plot[ColNames.Z].hist(bins=np.arange(2.6, 6, 0.20), weights=compute_column_weights(data_to_plot, ColNames.Z), ax=ax, edgecolor='red', label=rf"Search sample ($N={len(data_to_plot)}$)", histtype='step', linewidth=2)
    # Setting the legend
    ax.legend(loc='upper right')
    # Saving the figure
    plt.savefig(f"{folder}redshift_distribution.png", dpi=300)
    # Closing figure
    plt.close()

    # Saving the dictionary of the mock spectra in a pickle file
    with open(f"{folder}true_mock_spectra.pkl", "wb") as file:
        pickle.dump(true_mock_spectra, file)
    # Saving the array of the mock spectra in a pickle file
    with open(f"{folder}mock_spectra.pkl", "wb") as file:
        pickle.dump(mock_spectra, file)

    # Returning the array containing the mock spectra and the dictionary containing the true mock spectra
    return mock_spectra, true_mock_spectra

# Function to perform the complete mock analysis for a given total column density
def completeness_analysis(mock_spectra : np.ndarray[SpectrumRecord], true_mock_spectra : dict[str, SpectrumRecord], folder : str, profile_added : Profile, profile_to_fit : Profile) -> tuple[tuple[dict[int, float], dict[int, float], dict[int, float], dict[int, float]], tuple[dict[int, float], dict[int, float], dict[int, float], dict[int, float]]]:
    """
    This function performs the cross-correlation analysis of the mock spectra 
    sample, plots the statistics of the mock spectra used for the analysis, 
    performs the sample completeness and purity analysis and finally computes
    the number of true positives, false positives, true negatives and false negatives
    in the mock spectra sample for different SNR thresholds. It also computes the number 
    of true positives, false positives, true negatives and false negatives in the mock 
    spectra sample for different QSO-Z slices.

    :param mock_spectra: Array containing the mock spectra sample
    :type mock_spectra: np.ndarray[SpectrumRecord]
    :param true_mock_spectra: Dictionnary containing the mock spectra
    in which H₂ was added
    :type true_mock_spectra: dict[str, SpectrumRecord]
    :param folder: Output folder
    :type folder: str
    :param profile_added: Profile added to the mock spectra
    :type profile_added: Profile
    :param profile_to_fit: Profile to fit
    :type profile_to_fit: Profile
    :return tuple[tuple[dict[int, float], dict[int, float], dict[int, float], dict[int, float]], tuple[dict[int, float], dict[int, float], dict[int, float], dict[int, float]]]: 
    Tuple containing the number of true positives, false positives, true negatives and false negatives in the mock spectra sample for different SNR thresholds and different QSO-Z slices
    """

    # If the cross-correlation analysis was not performed yet
    if len(os.listdir(folder)) < 5:
        # Reset the results files of the cross-correlation analysis
        CrossCorrelationResult._results = None
        # Perform the cross-correlation analysis on the mock spectra sample
        run_cross_correlation_analysis(spectra_files=mock_spectra, profiles_to_fit=[profile_to_fit], output_folder=folder)

    # Load the results of the cross-correlation analysis
    AnalysisResults.reload(folder, verbose=False)

    # Calling the function to plot the statistics of the mock spectra used for the analysis
    mock_spectra_statistics(mock_spectra=true_mock_spectra, profile_to_fit=profile_to_fit, output_folder=f"{folder}threshold_analysis/")
    
    # Calling the function to perform the sample completeness and purity analysis
    sample_completeness_analysis(true_mock_spectra, f"{folder}threshold_analysis/", profile_added, profile_to_fit)

    # Retrieving the number of true positives, false positives, true negatives and false negatives for different SNR
    true_positives, false_positives, true_negatives, false_negatives = snr_sample_completeness(true_mock_spectra)

    # Retrieving the number of true positives, false positives, true negatives and false negatives for different QSO-Z slices
    true_positives_qsoz, false_positives_qsoz, true_negatives_qsoz, false_negatives_qsoz = qsoz_sample_completeness(true_mock_spectra) 

    # Returning the dictionnaries containing the true positives, false positives, true negatives and false negatives for different SNR thresholds
    return (true_positives, false_positives, true_negatives, false_negatives), (true_positives_qsoz, false_positives_qsoz, true_negatives_qsoz, false_negatives_qsoz)

# This function computes the number of true positives, false positives, true negatives and false negatives in the mock spectra sample for different SNR thresholds
def snr_sample_completeness(mock_spectra : dict[str, SpectrumRecord]) -> tuple[dict[int, float], dict[int, float], dict[int, float], dict[int, float]]:
    """
    This function computes the number of true positives, false positives, true negatives 
    and false negatives in the mock spectra sample for different SNR thresholds. These 
    values are later used for computing the completeness and purity of the analysis.

    :param mock_spectra: Dictionnary containing the mock spectra
    in which H₂ was added
    :type mock_spectra: dict[str, SpectrumRecord]
    :return tuple[dict[int, float], dict[int, float], dict[int, float], dict[int, float]]: 
    Tuple containing the number of true positives, false positives, true negatives and false negatives in the mock spectra sample for different SNR thresholds
    """

    # Retrieve the mock spectra analysis results
    results = AnalysisResults._results.copy()
    # Mask to select only the spectra in which there is H₂ to find
    mask_true = (results[ColNames.FILENAME].isin(mock_spectra.keys()))
    # Mask to select only the spectra in which H₂ was detected by the algorithm
    mask_valid = (results[ColNames.IS_VALID] == 1)

    # Initializing the dictionnaries containing the number of true positives, false positives, true negatives and false negatives for different SNR
    true_positives = {}
    true_negatives = {}
    false_positives = {}
    false_negatives = {}

    # Looping over some SNR values
    for snr in [SNR_THRESHOLD, 2, 3, 5, 7] :
        # Mask to select only the spectra with a SNR greater than the current SNR value
        mask_snr = (results[ColNames.SNR] >= snr)
        # Computing the number of true positive
        true_positives[snr] = np.sum(mask_true & mask_snr & mask_valid)
        # Computing the number of false positive
        false_positives[snr] = np.sum(~mask_true & mask_snr & mask_valid)
        # Computing the number of true negative
        true_negatives[snr] = np.sum(mask_true & mask_snr & ~mask_valid)
        # Computing the number of false negative
        false_negatives[snr] = np.sum(~mask_true & mask_snr & ~mask_valid)

    # Returning the dictionnaries containing the number of true positives, false positives, true negatives and false negatives for different SNR thresholds
    return true_positives, false_positives, true_negatives, false_negatives

# This function computes the number of true positives, false positives, true negatives and false negatives in the mock spectra sample for different QSO-Z slices
def qsoz_sample_completeness(mock_spectra : dict[str, SpectrumRecord]) -> tuple[dict[int, float], dict[int, float], dict[int, float], dict[int, float]]:
    """
    This function computes the number of true positives, false positives, true negatives 
    and false negatives in the mock spectra sample for different QSO-Z slices. These 
    values are later used for computing the completeness and purity of the sample after
    being processed by the algorithm.

    :param mock_spectra: Dictionnary containing the mock spectra
    in which H₂ was added.
    :type mock_spectra: dict[str, SpectrumRecord]
    :return tuple[dict[int, float], dict[int, float], dict[int, float], dict[int, float]]:
    Tuple containing the number of true positives, false positives, true negatives and false negatives in the mock spectra sample for different QSO-Z slices
    """

    # Retrieve the mock spectra analysis results
    results = AnalysisResults._results.copy()
    # Mask to select only the spectra in which there is H₂ to find
    mask_true = (results[ColNames.FILENAME].isin(mock_spectra.keys()))
    # Mask to select only the spectra in which H₂ was detected by the algorithm
    mask_valid = (results[ColNames.IS_VALID] == 1)

    # Initializing the dictionnaries containing the number of true positives, false positives, true negatives and false negatives for different QSO-Z slices
    true_positives = {}
    true_negatives = {}
    false_positives = {}
    false_negatives = {}

    # Looping over the QSO-Z slices
    for z_min in np.arange(2.5, 4.0, .25):
        # Mask to select only spectra with a QSO-Z in the current slice
        mask_qsoz = (results[ColNames.QSO_Z] >= z_min) & (results[ColNames.QSO_Z] < z_min + .25)
        # Computing the number of true positive
        true_positives[z_min] = np.sum(mask_true & mask_qsoz & mask_valid)
        # Computing the number of false positive
        false_positives[z_min] = np.sum(~mask_true & mask_qsoz & mask_valid)
        # Computing the number of true negative
        true_negatives[z_min] = np.sum(mask_true & mask_qsoz & ~mask_valid)
        # Computing the number of false negative
        false_negatives[z_min] = np.sum(~mask_true & mask_qsoz & ~mask_valid)

    # Returning the dictionnaries containing the number of true positives, false positives, true negatives and false negatives for different QSO-Z slices
    return true_positives, false_positives, true_negatives, false_negatives

# Function to plot the completeness and purity of the mock spectra sample and for different SNR thresholds as a function of the total column density
def plot_completeness_purity_snr(all_true_positives : list[dict[int, float]], all_false_positives : list[dict[int, float]], all_true_negatives : list[dict[int, float]], all_false_negatives : list[dict[int, float]], total_column_densities : np.ndarray[float], profile_to_fit : Profile, folder : str) -> None:
    """
    This function plots the evolution of the completeness and purity of the mock 
    spectra sample cross-correlation analysis as a function of the total column 
    density and the SNR threshold. Also saves the values to a file for manual 
    inspection.

    :param all_true_positives: List containing the dictionnaries containing the number of true positives in the mock spectra sample for different SNR thresholds.
    :type all_true_positives: list[dict[int, float]]
    :param all_false_positives: List containing the dictionnaries containing the number of false positives in the mock spectra sample for different SNR thresholds.
    :type all_false_positives: list[dict[int, float]]
    :param all_true_negatives: List containing the dictionnaries containing the number of true negatives in the mock spectra sample for different SNR thresholds.
    :type all_true_negatives: list[dict[int, float]]
    :param all_false_negatives: List containing the dictionnaries containing the number of false negatives in the mock spectra sample for different SNR thresholds.
    :type all_false_negatives: list[dict[int, float]]
    :param total_column_densities: Array containing the total column density values.
    :type total_column_densities: np.ndarray[float]
    :param profile_to_fit: Profile used for the cross-correlation analysis.
    :type profile_to_fit: Profile
    :param folder: Output folder.
    :type folder: str
    """

    # Turn interactive mode off
    plt.ioff()

    # Updating the matplotlib settings
    settings["xtick.top"] = True
    plt.rcParams.update(**settings)

    # Dictionnary for the colors
    colors = {SNR_THRESHOLD : "black", 2 : "blue", 3 : "green", 5 : "orange", 7 : "red"}

    # Computing the completenesses and purities from the values
    completenesses = [{snr : (all_true_positives[i][snr] / (all_true_positives[i][snr] + all_true_negatives[i][snr])) for snr in all_true_positives[i].keys()} for i in range(len(all_true_positives))]
    purities = [{snr : (1 - (all_false_positives[i][snr] / (all_true_positives[i][snr] + all_false_positives[i][snr]))) for snr in all_true_positives[i].keys()} for i in range(len(all_true_positives))]
    false_detection_rates = [{snr : (all_false_positives[i][snr] / (all_false_positives[i][snr] + all_false_negatives[i][snr])) for snr in all_true_positives[i].keys()} for i in range(len(all_true_positives))]

    # Loop over completenesses and purities
    for key, values_list in {"Completeness" : completenesses, "Purity" : purities, "False detection rate" : false_detection_rates}.items():

        # Creating the figure and axis
        _, ax = plt.subplots(figsize=(12,8))

        # Setting the labels and title of the plot
        plt.xlabel("Total column density")
        plt.ylabel(f"{key} (%)")
        plt.title(rf"{key} for the base program and with thresholds SNR $\geq$ {list(values_list[0].keys())[1:]}"+f"\nProfile: {profile_to_fit.name}")
        # Setting the limits of the plot
        plt.xlim(np.min(np.log10(total_column_densities))-0.1, np.max(np.log10(total_column_densities))+0.1)
        plt.ylim(-5, 105)

        # Looping over SNR values
        for snr in values_list[0].keys():
            # Retrieving the values for the current SNR
            values = [values_dict[snr]*100 for values_dict in values_list]
            # Plotting the values
            ax.plot(np.log10(total_column_densities), values, label=(f"SNR >= {snr}" if snr != SNR_THRESHOLD else "Base algorithm"), color=colors[snr], alpha=0.7)

        # Adding the legend
        plt.legend()
        plt.grid(alpha=0.3)

        # Saving the plot
        plt.savefig(f"{folder}{"snr_"+"-".join(key.lower().split(" "))}_vs_total-col-density.png")
        plt.close()
    
    # Saving the results of the analysis in the dedicated file
    with open(f"{folder}completeness_purity_analysis_snr.txt", "w") as file:
        # Writing the header
        file.write("\t".join(["log(N)", "SNR", "True positives", "True negatives", "False positives", "False negatives", "Completeness (%)", "Purity (%)", "False detection rate (%)"]) + "\n")
        # Looping over the total column densities
        for i in range(len(total_column_densities)):
            # Looping over the SNR values
            for snr in completenesses[0].keys():
                file.write(f"{log10(total_column_densities[i])}\t{snr}\t{all_true_positives[i][snr]}\t{all_true_negatives[i][snr]}\t{all_false_positives[i][snr]}\t{all_false_negatives[i][snr]}\t{completenesses[i][snr]*100}\t{purities[i][snr]*100}\t{false_detection_rates[i][snr]*100}\n")

    # Returning to the main function
    return

# Function to plot the completeness and purity of the mock spectra sample for different QSO-Z slices and for different total column density
def completeness_analysis_qsoz(all_true_positives : list[dict[int, float]], all_false_positives : list[dict[int, float]], all_true_negatives : list[dict[int, float]], all_false_negatives : list[dict[int, float]], total_column_densities : np.ndarray[float], profile_to_fit : Profile, folder : str) -> None:
    """
    This function plots the evolution of the completeness and purity of the mock 
    spectra sample cross-correlation analysis as a function of the total column 
    density and the QSO-Z slice. It also plots the completness, purity and false
    detection rate as a function of the QSO-Z for different total column density.
    Also saves the values to a file for manual inspection.

    :param all_true_positives: List containing the dictionnaries containing the number of true positives in the mock spectra sample for different SNR thresholds.
    :type all_true_positives: list[dict[int, float]]
    :param all_false_positives: List containing the dictionnaries containing the number of false positives in the mock spectra sample for different SNR thresholds.
    :type all_false_positives: list[dict[int, float]]
    :param all_true_negatives: List containing the dictionnaries containing the number of true negatives in the mock spectra sample for different SNR thresholds.
    :type all_true_negatives: list[dict[int, float]]
    :param all_false_negatives: List containing the dictionnaries containing the number of false negatives in the mock spectra sample for different SNR thresholds.
    :type all_false_negatives: list[dict[int, float]]
    :param total_column_densities: Array containing the total column density values.
    :type total_column_densities: np.ndarray[float]
    :param profile_to_fit: Profile used for the cross-correlation analysis.
    :type profile_to_fit: Profile
    :param folder: Output folder.
    :type folder: str
    """

    # Turn interactive mode off
    plt.ioff()

    # Updating the matplotlib settings
    settings["xtick.top"] = True
    plt.rcParams.update(**settings)

    # ==================
    # Completeness, purities and false detection rates as a function of the total column density from the results for different QSO-Z slices
    # ==================

    # Compute the completenesses, purities and false detection rates from the results
    completenesses = [{z_min : (all_true_positives[i][z_min] / (all_true_positives[i][z_min] + all_true_negatives[i][z_min])) for z_min in all_true_positives[i].keys()} for i in range(len(all_true_positives))]
    purities = [{z_min : (1 - (all_false_positives[i][z_min] / (all_true_positives[i][z_min] + all_false_positives[i][z_min]))) if (all_true_positives[i][z_min] + all_false_positives[i][z_min]) > 0. else 0. for z_min in all_true_positives[i].keys()} for i in range(len(all_true_positives))]
    false_detection_rates = [{z_min : (all_false_positives[i][z_min] / (all_false_positives[i][z_min] + all_false_negatives[i][z_min])) for z_min in all_true_positives[i].keys()} for i in range(len(all_true_positives))]

    # Loop over completenesses and purities
    for key, values_list in {"Completeness" : completenesses, "Purity" : purities, "False detection rate" : false_detection_rates}.items():

        # Creating the figure and axis
        _, ax = plt.subplots(figsize=(12,8))

        # Setting the labels and title of the plot
        plt.xlabel("Total column density (log10)")
        plt.ylabel(f"{key} (%)")
        plt.title(rf"{key} for the base program and with {ColNames.QSO_Z} slices between {list(completenesses[0].keys())[0]} and {list(completenesses[0].keys())[-1]}"+f"\nProfile: {profile_to_fit.name}")
        # Setting the limits of the plot
        plt.xlim(np.min(np.log10(total_column_densities))-0.1, np.max(np.log10(total_column_densities))+0.1)
        plt.ylim(-5, 105)

        # Looping over SNR values
        for z_min in values_list[0].keys():
            # Retrieving the values for the current SNR
            values = [values_dict[z_min]*100 for values_dict in values_list]
            # Plotting the values
            ax.plot(np.log10(total_column_densities), values, label=f"{z_min} <= {ColNames.QSO_Z} <= {z_min+.25}", alpha=0.7)

        # Adding the legend
        plt.legend()
        plt.grid(alpha=0.3)

        # Saving the plot
        plt.savefig(f"{folder}{"qso-z_"+"-".join(key.lower().split(" "))}_vs_total-col-density.png")

        # Closing the plot
        plt.close()
    
    # ==================
    # Completeness, purities and false detection rates as a function of QSO-Z from the results for different total column densities
    # ==================

    # Loop over the different total column densities
    for i, density in enumerate(total_column_densities):

        # Creating the figure
        _, ax = plt.subplots(figsize=(12,8))

        # Retrieving the true positives, false positives, true negatives and false negatives for the current total column density
        tp = all_true_positives[i]
        tn = all_true_negatives[i]
        fp = all_false_positives[i]
        fn = all_false_negatives[i]

        # Computing the completenesses, purities and false detection rates for the current total column density
        z_completenesses = np.asarray([tp[z_min] / (tp[z_min] + tn[z_min]) for z_min in tp.keys()])*100
        z_purities = np.asarray([1 - (fp[z_min] / (tp[z_min] + fp[z_min])) if (tp[z_min] + fp[z_min]) > 0. else 0. for z_min in tp.keys()])*100
        z_false_detection_rates = np.asarray([fp[z_min] / (fp[z_min] + fn[z_min]) for z_min in tp.keys()])*100

        # Computing QSO-Z bins center
        bins_center = [z_min + .25/2. for z_min in tp.keys()]

        # Plotting the histogram of the completenesses, purities and false detection rates for the current total column density
        ax.errorbar(bins_center, z_completenesses, xerr=.25/2., label="Completeness", fmt="o", color="g", ecolor="g", capsize=4, capthick=1)
        ax.errorbar(bins_center, z_purities, xerr=.25/2., label="Purity", fmt="o", color="k", ecolor="k", capsize=4, capthick=1)
        ax.errorbar(bins_center, z_false_detection_rates, xerr=.25/2., label="False detection rate", fmt="o", color="r", ecolor="r", capsize=4, capthick=1)

        # Setting axis limits
        plt.xlim(bins_center[0]-.25/2.-.1, bins_center[-1]+.25/2.+.1)
        plt.ylim(-5, 105)

        # Setting the labels and title of the plot
        plt.xlabel(f"{ColNames.QSO_Z}")
        plt.ylabel("Percentage (%)")
        plt.title(f"Completeness, purity and false detection rate for the base program as a function of {ColNames.QSO_Z}\n"+rf"Mocks: $\log_{{10}}(N_{{H_2}}) = {log10(density):.1f}$ | Profile fitted: $\log_{{10}}(N_{{H_2}}) = {log10(profile_to_fit.Ntot):.1f}$")

        # Adding the legend
        plt.legend()
        plt.grid(alpha=0.3)

        # Saving the plot
        outputfile = f"{folder}qso-z/comp-pur-fr_vs_qso-z_{log10(density):.1f}.png"
        os.makedirs(os.path.dirname(outputfile), exist_ok=True)
        plt.savefig(outputfile)

        # Closing the plot
        plt.close()

    # ==================
    # Saving results
    # ==================

    # Saving the results of the analysis in the dedicated file
    with open(f"{folder}completeness_purity_analysis_qso-z.txt", "w") as file:
        # Writing the header
        file.write("\t".join(["log(N)", "QSO-Z slice", "True positives", "True negatives", "False positives", "False negatives", "Completeness (%)", "Purity (%)", "False detection rate (%)"]) + "\n")
        # Looping over the total column densities
        for i in range(len(total_column_densities)):
            # Looping over the SNR values
            for z_min in completenesses[0].keys():
                file.write(f"{log10(total_column_densities[i])}\t{z_min}-{z_min+.25}\t{all_true_positives[i][z_min]}\t{all_true_negatives[i][z_min]}\t{all_false_positives[i][z_min]}\t{all_false_negatives[i][z_min]}\t{completenesses[i][z_min]*100}\t{purities[i][z_min]*100}\t{false_detection_rates[i][z_min]*100}\n")

    # Returning to the main function
    return

# Function to plot some of the statistics of the mock spectra analysis as well as some spectra
def mock_spectra_statistics(mock_spectra : dict[str, SpectrumRecord], profile_to_fit : Profile, output_folder = str) -> None:
    """
    This function performs the statistical analysis of the results from the cross-correlation analysis 
    on the sample containing the mock spectra. It plots some statistics distributions for multiple 
    data groups and a few mock spectra to manually inspect the results.
    
    :param mock_spectra: A dictionary containing the filenames and corresponding records of the mock spectra.
    :type mock_spectra: dict[str, SpectrumRecord]
    :param profile_to_fit: The profile the corss-correlation analysis was performed with.
    :type profile_to_fit: Profile
    :param output_folder: The folder where to save the plots.
    :type output_folder: str
    """

    # ================
    # Plotting mock spectra statistics
    # ================

    # Inform user
    print("\n[INFO] Plotting statistics distributions...")

    # Turn off interactive mode to prevent displaying bugs
    plt.ioff()
    # Update plot settings
    settings["ytick.right"] = True
    settings["xtick.top"]   = True
    plt.rcParams.update(**settings)

    # Defining the pairs of statistics to plot
    plot_pairs = [
        (ColNames.SNR, ColNames.CORR_PARAM),
        (ColNames.CORR_PARAM, ColNames.CORE_TRANS),
        (ColNames.CORR_COEFF, ColNames.CORE_TRANS),
        (ColNames.Z, ColNames.CORR_PARAM),
        (ColNames.GRADE, ColNames.CORR_PARAM),
    ]

    # Retrieve the results table from the `AnalysisResults` class
    results = AnalysisResults._results.copy()
    # Create a flag indicating whether the spectrum is a mock
    results["Mock Flag"] = results[ColNames.FILENAME].isin(mock_spectra.keys())
    # Retrieve the table containing the results for the spectra in which H₂ was added
    mock_results = results[results["Mock Flag"]].copy()
    # Retrieve the table containing the results for the mock spectra successfully found
    mock_success = mock_results[mock_results[ColNames.IS_VALID] == 1].copy()
    # Retrieve the table containing the results for the mock spectra not found
    mock_failed = mock_results[mock_results[ColNames.IS_VALID] == 0].copy()
    # Retrieve the table containing the results for the false mock spectra
    false_mock = results[~results["Mock Flag"]].copy()

    # Defining the data, save path and additionnal labels to plot on the statistics plots
    plot_params = [
        (results,      f"{output_folder}stats/statistics_all/",           "MOCK ANALYSIS : All spectra"),
        (mock_results, f"{output_folder}stats/statistics_mock/",          "MOCK ANALYSIS : Mock spectra"),
        (mock_success, f"{output_folder}stats/statistics_mock_valid/",    "MOCK ANALYSIS : Mock spectra (valid)"),
        (mock_failed,  f"{output_folder}stats/statistics_mock_not_valid/","MOCK ANALYSIS : Mock spectra (not valid)"),
        (false_mock,   f"{output_folder}stats/statistics_false_mock/",    "MOCK ANALYSIS : False mock spectra"),
    ]

    # Looping over the plot parameters
    for table, savepath, label in plot_params:
        # If the results are empty or less than 10, continue
        if len(table) < 5:
            continue
        # Calling the `plot_distribution` function to plot the statistics distributions
        plot_distribution(plot_pairs=plot_pairs, thresholds={}, profile_name=profile_to_fit.name, category_col="Mock Flag", color_col=ColNames.QSO_Z, mode=Modes.ALL, data=table, savepath=savepath, add_label=label)
    
    # ================
    # Plotting mock spectra
    # ================

    # Inform user
    print("\n[INFO] Plotting mock spectra...")

    # Selecting maximum 10 random valid mock spectra with a fixed seed for reproductibility
    table = mock_success.sample(n=min(5, len(mock_success)), random_state=42)
    # Loop on the list of valid spectra
    for _, row in tqdm(table.iterrows(), total=len(table), desc="Plotting valid mock spectra", unit="spectra"):
        # Plotting the spectrum using the dedicated function, without showing the plot
        plot_spectrum_from_row(row=row, folderpath="", record=mock_spectra[row[ColNames.FILENAME]], output_folder=f"{output_folder}spectra_mock_valid/")
    
    # Selecting maximum 10 random not valid mock spectra with a fixed seed for reproductibility
    table = mock_failed.sample(n=min(5, len(mock_failed)), random_state=42)
    # Loop on the list of valid spectra
    for _, row in tqdm(table.iterrows(), total=len(table), desc="Plotting not valid mock spectra", unit="spectra"):
        # Plotting the spectrum using the dedicated function, without showing the plot
        plot_spectrum_from_row(row=row, folderpath="", record=mock_spectra[row[ColNames.FILENAME]], output_folder=f"{output_folder}spectra_mock_not_valid/")

    # Returning to the main function
    return

# Function to study the evolution of sample completeness with the threshold on given columns
def sample_completeness_analysis(mock_spectra : dict[str, SpectrumRecord],  output_folder : str, profile_added : Profile, profile_fitted : Profile, columns : list[str] = [ColNames.CORR_PARAM]) -> None:
    """
    This function plots the evolution of the valid sample completeness and purity with the threshold on given columns.

    :param mock_spectra: Dictionary of mock spectra
    :type mock_spectra: dict[str, SpectrumRecord]
    :param output_folder: Output folder path
    :type output_folder: str
    :param profile_added: Profile added to the mock spectra
    :type profile_added: Profile
    :param profile_fitted: Profile fitted during the cross-correlation analysis
    :type profile_fitted: Profile
    :param columns: List of columns to threshold on, defaults to [ColNames.CORR_PARAM]
    :type columns: list[str], optional
    """

    # ================
    # Configuration
    # ================

    # Inform user
    print("\n[INFO] Plotting sample completeness analysis...")

    # Making sure the output folder exists
    output_folder = f"{output_folder}sample_completeness/"
    os.makedirs(output_folder, exist_ok=True)

    # Turn off interactive mode to prevent displaying bugs
    plt.ioff()

    # Update plot settings
    settings["ytick.right"] = True
    settings["xtick.top"]   = True
    plt.rcParams.update(**settings)

    # Retrieve the mock spectra analysis results
    results = AnalysisResults._results.copy()
    # Mask to select only the spectra in which there is H₂ to find
    mask = (results[ColNames.FILENAME].isin(mock_spectra.keys())) | (results[ColNames.CATEGORY] == Categories.CONFIRMED)
    # Table containing the results for the spectra in which there is H₂ to find
    results_true = results[mask].copy()
    # Table containing the results for the spectra in which there is no H₂ to find
    results_false = results[~mask].copy() 

    # Defining the dictionnary containing the thresholds to loop over
    thresholds_dict = {
        ColNames.CORR_PARAM : np.linspace(0.0, 1.0, 100),
        ColNames.CORR_COEFF : np.linspace(0.0, 1.0, 100),
        ColNames.CORE_TRANS : np.linspace(-1.0, 1.0, 200),
        ColNames.GRADE      : np.linspace(0.0, 6.0, 7),
    }

    # ================
    # Completness and purity analysis
    # ================
    
    # Looping over the columns
    for column in tqdm(columns, desc="Completeness analysis", unit="columns"):

        # Inform user
        tqdm.write(f"\n[INFO] Plotting {column.lower()} for mock spectra sample...")

        # Retrieve the thresholds for the current column
        thresholds = thresholds_dict[column]

        # Selecting comparator based on the selected column
        comparator = operator.le if column in [ColNames.CORE_TRANS] else operator.ge

        # Initializing the arrays to store the completenesses and purities
        completenesses = np.zeros(len(thresholds))
        purities = np.zeros(len(thresholds))
        false_detections = np.zeros(len(thresholds))

        # Looping over some values to set as thresholds for the current column
        for i, threshold in enumerate(thresholds):

            # Compute the completeness for the current threshold and add it to the array
            completeness = len(results_true[comparator(results_true[column], threshold)]) / len(results_true) if len(results_true) > 0 else 1
            completenesses[i] = completeness*100
            # Compute the purity for the current threshold and add it to the array
            purity = len(results_true[comparator(results_true[column], threshold)]) / (len(results_true[comparator(results_true[column], threshold)]) + len(results_false[comparator(results_false[column], threshold)])) if (len(results_true[comparator(results_true[column], threshold)]) + len(results_false[comparator(results_false[column], threshold)])) else np.nan
            purities[i] = purity*100
            # Compute the number of false detections for the current threshold and add it to the array
            false_detection = len(results_false[comparator(results_false[column], threshold)]) / len(results_false) if len(results_false) > 0 else 1
            false_detections[i] = false_detection*100

        # Creating the figure and axis
        _, ax = plt.subplots(figsize=(14,8))
        # Plotting the completenesses
        ax.plot(thresholds, completenesses, color='blue', label=rf"Completeness ($C$)")
        # Plotting the purities
        ax.plot(thresholds, purities, color='green', label=rf"Purity ($P$)")
        # Plotting the false detections
        ax.plot(thresholds, false_detections, color='red', label=rf"False detection rate ($FR$)")
        # Displaying the number of spectra used
        ax.text(0.05, 0.10, rf"N$_{{H_2}}$ = {len(results_true)}"+"\n"+rf"N$_{{~H_2}}$ = {len(results_false)}", transform=ax.transAxes, fontsize=12, va='top')
        # Finding the best threshold, corresponding to the first threshold value for which the false detection rate is inferior to 1%
        best_threshold = thresholds[np.argmax(false_detections < 1)]
        plt.axvline(best_threshold, color='red', linestyle='--', linewidth=1.5, label=rf"Best threshold: {best_threshold:.2f}, $C=${completenesses[np.argmax(false_detections < 1)]:.2f}%, $P=${purities[np.argmax(false_detections < 1)]:.2f}%, $FR=${false_detections[np.argmax(false_detections < 1)]:.2f}%")
        # Displaying the current threshold and the associated completeness
        if column == ColNames.CORR_PARAM:
            plt.axvline(CORRELATION_PARAM_THRESHOLD, color="k", linestyle=":", linewidth=1.5, label=f"Current threshold: {CORRELATION_PARAM_THRESHOLD:.2f}, $C=${completenesses[np.argmin(np.abs(thresholds - CORRELATION_PARAM_THRESHOLD))]:.2f}%, $P=${purities[np.argmin(np.abs(thresholds - CORRELATION_PARAM_THRESHOLD))]:.2f}%, $FR=${false_detections[np.argmin(np.abs(thresholds - CORRELATION_PARAM_THRESHOLD))]:.2f}%")
        # Setting x-axis and y-axis limits
        plt.xlim(min(thresholds), max(thresholds))
        plt.ylim(-5, 105)
        # Adding the legend and title
        plt.title(f"Evolution of algorithm completeness, purity and false detection rate with the threshold on {column}\nFitted profile: {profile_fitted.name}\nAdded profile: {profile_added.name}")
        plt.legend(loc="upper left", fontsize=10)
        # Setting axis labels
        plt.xlabel(f"{column} threshold value")
        plt.ylabel("Completeness, purity and false detection rate (%)")
        # Adding the grid
        plt.grid(alpha=0.3)
        # Saving the figure
        plt.savefig(f"{output_folder}{COLUMN_FILE_LABELS[column]}.png", dpi=400)
        # Closing the figure
        plt.close()

        # Inform user
        tqdm.write(f"[INFO] Sample completeness for column {column} plot saved as `{output_folder}{COLUMN_FILE_LABELS[column]}.png`.")

    # Returning to the main function
    return

# Function to run the program completeness and purity analysis
def run_completeness_analysis(profile_to_fit : Profile) -> None:
    """
    This function runs the complete mock sample analysis to inspect the performance of the algorithm.
    It loops over different values of the total column density, creates a mock sample reproducing the
    SNR distribution of the DESI sample and injects some H₂ into some of the spectra. It then performs
    the cross-correlation analysis over the mock spectra sample and computes the completeness and purity 
    of the algorithm.

    :param profile_to_fit: Profile to fit
    :type profile_to_fit: Profile
    :return None: The function does not return anything.
    """

    # ====================
    # Base configuration
    # ====================

    # Inform user
    print("\n[INFO] Starting program completeness analysis using mock spectra...")

    # Defining the output folder
    ANALYSIS_FOLDER = f"{RESULTS_FOLDER}completeness-analysis_{log10(profile_to_fit.Ntot):.1f}/"
    os.makedirs(ANALYSIS_FOLDER, exist_ok=True)

    # Loading all synthetic H₂ profiles
    ProfileManager.load_all(verbose=False)

    # ====================
    # Completeness analysis
    # ====================

    # List of total column density values to perform the completeness analysis on
    total_column_densities = 10**np.linspace(18, 20.5, 6)

    # Initializing lists to store the completeness and purity values for different total column densities and SNR thresholds
    all_true_positives = []
    all_false_positives = []
    all_true_negatives = []
    all_false_negatives = []
    # Initializing lists to store the completeness and purity values for different total column densities and QSO-Z slices
    all_qsoz_true_positives = []
    all_qsoz_false_positives = []
    all_qsoz_true_negatives = []
    all_qsoz_false_negatives = []

    # Looping over the total column densities
    for density in total_column_densities:

        # Inform user
        print(f"\n[INFO] Analyzing mock spectra with total column density {density:.2e} cm^-2...")

        # Defining the output subfolder
        subfolder = f"{ANALYSIS_FOLDER}{log10(density):.1f}/"
        os.makedirs(subfolder, exist_ok=True)

        # Creating a synthetic profile with the given total column density
        profile_to_add = Profile.from_synthetic(
            resolution_power= DESI_RESOLUTION_POWER,# Resolution power of the synthetic profile
            pixel_size      = 5.,                   # Pixel size in km/s for the synthetic profile
            T_exc0          = 75.,                  # Excitation temperature of the J=0 level in K
            Jmax            = 1,                    # Maximum rotational level to include in the synthetic profile (0 and 1 by default)
            Ntot            = density,              # Total column density of H₂ in cm^-2
            b_param         = 3.,                   # Doppler parameter for the synthetic profile in km/s
            save            = False,                # Do not save the profile
            verbose         = False                 # Do not print information about the profile
        )

        # If the output folder is empty
        if len(os.listdir(subfolder)) == 0:
            # Calling the function to create a sample of mock spectra with the same SNR and redshift distribution as the real sample
            mock_spectra, true_mock_spectra = create_mock_spectra_sample(profile_to_add, subfolder) 
        # Else, load directly the mock spectra sample and the dictionnary containing the real mock spetcra from local files
        else :
            # Loading the dictionary of the mock spectra in a pickle file
            with open(f"{subfolder}true_mock_spectra.pkl", "rb") as file:
                true_mock_spectra = pickle.load(file)
            # Loading the array of the mock spectra in a pickle file
            with open(f"{subfolder}mock_spectra.pkl", "rb") as file:
                mock_spectra = pickle.load(file)
            # Inform user
            print(f"\n[INFO] Loaded {len(mock_spectra)} mock spectra sample from {subfolder}, with {len(true_mock_spectra)} real mock spectra.")

        # Calling the function to perform the completeness analysis on the sample of mock spectra
        snr_results, qsoz_results = completeness_analysis(mock_spectra, true_mock_spectra, subfolder, profile_to_add, profile_to_fit)

        # Unpacking the values of true positives, false positives, true negatives and false negatives for different SNR thresholds
        true_positives, false_positives, true_negatives, false_negatives = snr_results
        # Unpacking the values of true positives, false positives, true negatives and false negatives for different QSO-Z slices
        qsoz_true_positives, qsoz_false_positives, qsoz_true_negatives, qsoz_false_negatives = qsoz_results

        # Appending the samples of true positives, false positives, true negatives and false negatives to their respective lists for different SNR thresholds
        all_true_positives.append(true_positives)
        all_false_positives.append(false_positives)
        all_true_negatives.append(true_negatives)
        all_false_negatives.append(false_negatives)

        # Appending samples of true positives, false positives, true negatives and false negatives to their respective lists for different QSO-Z slices
        all_qsoz_true_positives.append(qsoz_true_positives)
        all_qsoz_false_positives.append(qsoz_false_positives)
        all_qsoz_true_negatives.append(qsoz_true_negatives)
        all_qsoz_false_negatives.append(qsoz_false_negatives)
    
    # Calling the function to plot the completeness and purity values for different total column densities and SNR
    plot_completeness_purity_snr(all_true_positives, all_false_positives, all_true_negatives, all_false_negatives, total_column_densities, profile_to_fit, ANALYSIS_FOLDER)

    # Calling the function to plot the completeness and purity values for different total column densities and QSO-Z slices
    completeness_analysis_qsoz(all_qsoz_true_positives, all_qsoz_false_positives, all_qsoz_true_negatives, all_qsoz_false_negatives, total_column_densities, profile_to_fit, ANALYSIS_FOLDER)
