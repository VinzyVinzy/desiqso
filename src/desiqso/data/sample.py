"""
This module contains the function to easily build and access tables containing the data of only a selected subset of the data. Currently only contains the tools for the search sample.
"""

# Packages import
import astropy.constants as const
from astropy.convolution import (convolve, Gaussian1DKernel,)
from astropy.coordinates import (Angle, SkyCoord,)
from astropy.io import fits
from astropy.table import Table
from astroquery.sdss import SDSS
import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
import os
from pathlib import Path
import pandas as pd
from scipy.integrate import trapezoid
from scipy.interpolate import interp1d
from sparcl.client import SparclClient
from tqdm import tqdm

# Local imports
from src.desiqso.analysis.absorption import (compute_h2_absorption_masks, build_absorption_template)
from src.desiqso.config import (DESI_SPECTRA_FOLDER, PHOTOMETRY_ANALYSIS_FOLDER, SEARCH_SAMPLE_TABLE_PATH, SPECTRA_DATA_FOLDER, SPECTRA_PLOTS_FOLDER,)
from src.desiqso.constants import (Categories, Col, ColNames, MagColNames, PhysColNames, Modes,)
from src.desiqso.data.loader import (load_spectrum_from_filename, load_sdss_spectrum,)
from src.desiqso.data.spectra_utils import (generate_spectrum_name, process_spectrum_record,)
from src.desiqso.models.dataset import AnalysisResults
from src.desiqso.models.profile import ProfileManager
from src.desiqso.models.spectrum import SpectrumRecord
from src.desiqso.results import CONF_ZABS_LOGNHI

# Function to build the search sample data table and save it to a parquet file for later use
def build_search_sample_table() -> None:
    """
    This function builds a table containing all of the available data for the search sample, including cross-correlation analysis results, photometric data, physical data, synthetic photometry analysis results, and additional data for confirmed systems, if provided. The resulting table is saved to the `SEARCH_SAMPLE_TABLE_PATH` in parquet format for later use.

    Parameters:
        f_leak_data (list, optional): A list of tuples containing additional data for the confirmed systems in the search sample. Each tuple should contain the following elements: `Col.FILENAME`, `Col.LOG_N_HI`, and `Col.F_LEAK`. If not provided, the function will only include the data available from the analysis results and synthetic photometry analysis.
    """

    # Load the results from the analysis and copy the magnitudes and the physical data
    AnalysisResults.load_results(verbose=False)
    mag_table      = AnalysisResults._magnitudes.copy()
    physical_table = AnalysisResults._physical_data.copy()
    # Removing duplicate rows in the tables based on the "Name" column
    mag_table_unique = mag_table.drop_duplicates(subset=MagColNames.NAME, keep="first")
    physical_table_unique = physical_table.drop_duplicates(subset=PhysColNames.NAME, keep="first")

    # Loading the results from the synthetic photometry analysis
    cache_file_pho = os.path.join(PHOTOMETRY_ANALYSIS_FOLDER, "synthetic_photometry_results.pk1")
    if os.path.exists(cache_file_pho):
            data : pd.DataFrame = pd.read_pickle(cache_file_pho)
    else:
        raise FileNotFoundError(f"Synthetic photometry analysis results not found at {cache_file_pho}")
    data_unique = data.drop_duplicates(subset=Col.NAME, keep="first")

    # Loading the results corresponding to the search sample
    search_table = AnalysisResults.results_survey(mode=Modes.ALL, thresholds_dict={ColNames.SNR : (3., None), ColNames.QSO_Z : (2.6, None),})

    # Merge the tables on the "Name" column
    merged_table : pd.DataFrame = search_table[
          [ColNames.NAME, ColNames.FILENAME, ColNames.RA, ColNames.DEC, ColNames.QSO_Z, ColNames.Z, ColNames.SNR, ColNames.CORR_PARAM, ColNames.REL_SPEED, ColNames.CATEGORY]
    ].copy()
    merged_table = merged_table.merge(
          mag_table_unique[
                [MagColNames.NAME, MagColNames.TARGETID, MagColNames.G_FLUX, MagColNames.R_FLUX, MagColNames.Z_FLUX, MagColNames.MW_TRANS_G, MagColNames.MW_TRANS_R, MagColNames.MW_TRANS_Z, MagColNames.W1_FLUX, MagColNames.W2_FLUX, MagColNames.W3_FLUX, MagColNames.W4_FLUX, MagColNames.MW_TRANS_W1, MagColNames.MW_TRANS_W2, MagColNames.MW_TRANS_W3, MagColNames.MW_TRANS_W4, MagColNames.GAIA_G_MAG, MagColNames.GAIA_BP_MAG, MagColNames.GAIA_RP_MAG]
          ], 
          on=MagColNames.NAME, 
          how="left",
          validate="many_to_one",
        )
    merged_table = merged_table.merge(
          physical_table_unique[
                [PhysColNames.NAME, PhysColNames.MORPH_TYPE, PhysColNames.DCHISQ_PSF, PhysColNames.DCHISQ_REX, PhysColNames.DCHISQ_DEV, PhysColNames.DCHISQ_EXP, PhysColNames.DCHISQ_SER, PhysColNames.SHAPE_R, PhysColNames.SHAPE_E1, PhysColNames.SHAPE_E2, PhysColNames.SERSIC]
          ], 
          on=PhysColNames.NAME, 
          how="left",
          validate="many_to_one",
        )
    merged_table = merged_table.merge(
          data_unique[
                [Col.NAME, Col.G_R_COLOR, Col.G_I_COLOR, Col.G_Z_COLOR, Col.G_W1_COLOR, Col.R_I_COLOR, Col.R_Z_COLOR, Col.R_W1_COLOR, Col.AV_FIT, Col.OPT_RESIDUALS, Col.IFR_RESIDUALS,]
            ], 
          on=PhysColNames.NAME, 
          how="left",
          validate="many_to_one",
        )
    
    # If additional data concerning the fraction of leaking Lyman-alpha emission in the confirmed systems is provided, merge it with the merged table
    f_leak_data = compute_f_leak_conf()
    confirmed_table = pd.DataFrame(f_leak_data, columns=[Col.FILENAME, Col.LOG_N_HI, Col.F_LEAK])
    merged_table = merged_table.merge(
            confirmed_table,
            on=Col.FILENAME,
            how="left",
            validate="many_to_one",
    )

    # Save the merged table to a parquet file
    output_file = Path(SEARCH_SAMPLE_TABLE_PATH)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    merged_table.to_parquet(output_file, index=False, compression="snappy")
    file_size = output_file.stat().st_size / (1024 * 1024)  # Size in MB
    print(f"\n[INFO] Search sample table saved to {output_file} ({file_size:.2f} MB)\n")

    # Return to the calling function
    return

# Function to load the search sample data table from a parquet file, building it if it does not exist
def load_search_sample_table() -> pd.DataFrame:
    """
    This function loads the search sample data table from a parquet file located at `SEARCH_SAMPLE_TABLE_PATH`. If the file does not exist, it will build the table and save it to the specified path.

    Returns:
        pd.DataFrame: A DataFrame containing the search sample data, including cross-correlation analysis results, photometric data, physical data, synthetic photometry analysis results, and additional data for confirmed systems if available. The columns names are defined in the `Col` enumeration.
    """
    
    # Check if the search sample table exists, if not build it
    output_file = Path(SEARCH_SAMPLE_TABLE_PATH)
    if not output_file.exists():
        print(f"\n[INFO] Search sample table not found at {output_file}. Building the table...\n")
        build_search_sample_table()
    # Load the search sample table from the pickle file
    table = pd.read_parquet(output_file)

    # Return the table to the calling function
    return table

# Function to compute the fraction of leaking Lyman-alpha emission for the confirmed spectra using the manually fitted absorption templates
def compute_f_leak_conf() -> list[tuple[str, float, float]]:
    """
    This function computes the leaking Lyman-alpha fraction for all the spectra of our confirmed sample. This fraction is defined by the ratio between the integrated flux in the core of the DLA of the system observed spectrum and the integrated flux in the same region of the unabsorbed quasar Lyman-alpha emission (from the Vanden Berk+01 composite, rescaled).

    Returns:
        list[tuple[str, float, float]]: A list of tuple containing for each spectrum: the DESI spectrum filename as unique identifier, the redshift of absorption used for building the absorption template, and the manually fitted log(N_HI).
    """

    # List to store the results
    results = []

    # Looping over the confirmed systems to plot them with their absorption models
    for filename, zabs, lognhi in CONF_ZABS_LOGNHI:

        # Loading the spectrum
        spectrum = load_spectrum_from_filename(filename)
        wave = spectrum.wavelength
        flux = spectrum.flux * (1 + spectrum.redshift)

        # Computing the continuum and the model flux
        norm_model_flux, norm_continuum = build_absorption_template(spectrum, zabs, lognhi)

        # Computing the leaking Lyman-alpha fraction
        wave_abs = wave / (1 + zabs)
        mask_lya_1 = (wave_abs > 1150) & (wave_abs < 1250) 
        mask_lya = mask_lya_1 & (norm_model_flux < .05*max(norm_continuum[mask_lya_1]))
        flux_integral = trapezoid(flux[mask_lya], wave[mask_lya])
        continuum_integral = trapezoid(norm_continuum[mask_lya], wave[mask_lya])
        f_leak = flux_integral / continuum_integral if flux_integral > 0 else 0.

        # Store the results
        results.append((filename, lognhi, f_leak))

    # Display the computed mean and median leaking Lyman-alpha fraction
    f_leaks = [np.array([res[2] for res in results])]
    print(f"\nMean leaking fraction: {np.mean(f_leaks):.4f} ± {np.std(f_leaks):.4f}")
    print(f"Median leaking fraction: {np.median(f_leaks):.4f} ± {np.std(f_leaks):.4f}\n")

    # Return the results to the calling function
    return results

# Function to compare the spectra of the same objects in DESI-DR1 and DESI-DR2
def explore_desiDR2_spectra() -> None:

    # Loading the results from the analysis and the the absorption profiles
    AnalysisResults.load_results()
    table = AnalysisResults._results.copy()
    ProfileManager.load_all()
    # Selecting the file containing the DESI-DR2 spectra
    path=f"{SPECTRA_DATA_FOLDER}/desi-dr2/Test_spectra_Pasquier.fits"
    # Reading the DESI-DR2 data
    records=[]
    with fits.open(path) as hdul:
        fibermap = hdul["FIBERMAP"].data
        # Looping over the available spectra
        for i, row in enumerate(fibermap):
            ra =row["TARGET_RA"]
            dec=row["TARGET_DEC"]
            name=generate_spectrum_name(ra, dec)
            tab_row = table[table[ColNames.NAME]==name]
            # Checking if the spectrum was already in DESI-DR1, if not skip it
            if len(tab_row)==0:
                continue
            # Loading the DESI-DR1 spectrum
            path2 = os.path.join(DESI_SPECTRA_FOLDER, tab_row[ColNames.FILENAME].values[0])
            with fits.open(path2) as hdul2:
                record2=SpectrumRecord.from_fits(hdul2)
                record=SpectrumRecord(
                            wavelength  =   hdul["B_WAVELENGTH"].data,
                            flux        =   hdul["B_FLUX"].data[i,:],
                            err         =   hdul["B_IVAR"].data[i,:]**(-0.5),
                            redshift    =   tab_row[ColNames.QSO_Z].values[0],
                            redshift_err=   np.nan,
                            redshift_wrn=   np.nan,
                            name        =   name,
                            data_release=   "DESI-DR2",
                            model       =   record2.model,
                            mask        =   hdul["B_MASK"].data[i,:],
                            spectype    =   "QSO",
                            specid      =   np.nan,
                            ra          =   ra,
                            dec         =   dec,
                            chi_2       =   np.nan,
                            tsnr2_qso   =   np.nan,
                            )
                # If there are issues in any of the spectra, skip it
                if np.isnan(record.snr) or np.isnan(record2.snr):
                    continue
                records.append((record, record2, tab_row[ColNames.CATEGORY].values[0], tab_row[ColNames.Z].values[0], tab_row[ColNames.PROFILE].values[0]))

    # Looping over the records found to plot the spectra and the absorption template
    for new, old, cat, z_abs, p_name in records:

        # Initializing the figure and computing the absorption templae
        fig, ax = plt.subplots(figsize=(18,10))
        profile = ProfileManager.get(p_name)
        mask_data, _, flux_rebinned = compute_h2_absorption_masks(old.wavelength, z_abs, profile, old.mask)
        # Plotting
        ax.plot(new.wavelength/(1+new.redshift), new.flux, label=rf"DR2 spectrum ($S/N={new.snr:.2f}$)", alpha=0.3, linestyle="dashed", color="blue")
        ax.plot(new.wavelength/(1+new.redshift), convolve(new.flux, Gaussian1DKernel(3)), label=rf"Smoothed DR2 spectrum", alpha=0.8, color="blue")
        ax.plot(old.wavelength/(1+old.redshift), old.flux, label=rf"DR1 spectrum ($S/N={old.snr:.2f}$)", alpha=0.3, linestyle="dashed", color="orange")
        ax.plot(old.wavelength/(1+old.redshift), convolve(old.flux, Gaussian1DKernel(3)), label=rf"Smoothed DR1 spectrum", alpha=0.8, color="orange")
        ax.plot(old.wavelength/(1+old.redshift), flux_rebinned*old.continuum, label=rf"$\mathrm{{H}}_2$ absorption template", alpha=0.8, color="green")
        ax.plot(old.wavelength/(1+z_abs), old.model, label="Model spectrum from DESI-DR1", alpha=0.8, color="red")
        # Formatting and displaying the plot
        ax.grid(True, alpha=0.3)
        ax.legend(title=f"Category: {cat}", fontsize=10, loc="upper right")
        ax.set_xlim((old.wavelength[mask_data][0]/(1+old.redshift)-50/(1+old.redshift)), (old.wavelength[mask_data][-1]/(1+old.redshift)+50/(1+old.redshift)))
        ax.set_ylim(min(new.flux), max(new.flux))
        ax.set_ylim(min(min(old.flux[mask_data])*0.7,min(old.flux[mask_data])*0.7), max(old.flux[mask_data])*1.2)
        ax.set_xlabel(r"Restframe wavelength $\lambda_{\mathrm{rest}}$ ($\AA$)")
        ax.set_ylabel(r"$f_{\lambda_{\mathrm{obs}}}\ [10^{-17}\ erg\ s^{-1}\ cm^{-2}\ \AA^{-1}]$")
        plt.show(block=True)
        plt.close(fig)

    # Returning to the calling function
    return

# Function to explore the differences between the Noterdaeme+19 and this study samples
def explore_N19_samples() -> None:
    """
    This function explores the differences between the Noterdaeme+19 sample and the sample from this study with DESI-DR1. It first searches 
    """

    # Folders where the spectra downloaded will be saved
    cache_folder_desi = f"{SPECTRA_DATA_FOLDER}/Noterdaeme+19/N+19_in_desi/"
    os.makedirs(cache_folder_desi, exist_ok=True)
    cache_folder_sdss = f"{SPECTRA_DATA_FOLDER}/Noterdaeme+19/N+19_in_sdss/"
    os.makedirs(cache_folder_sdss, exist_ok=True)
    cache_folder_sdss_2 = f"{SPECTRA_DATA_FOLDER}/Noterdaeme+19/candidates_in_sdss/"
    os.makedirs(cache_folder_sdss_2, exist_ok=True)

    # List of systems to explore from the table of Noterdaeme+19
    systems = [
        {"ra": "00:15:14.82", "dec": "18:42:12.34", "id": "56270-06111-0908", "zH2": 2.628, "nHI": 20.85},
        {"ra": "00:19:30.55", "dec": "-01:37:08.46", "id": "55536-04366-0874", "zH2": 2.529, "nHI": 21.00},
        {"ra": "00:46:05.89", "dec": "00:43:27.81", "id": "55444-04222-0981", "zH2": 2.940, "nHI": 20.00},
        {"ra": "00:59:17.64", "dec": "11:24:07.70", "id": "56165-05706-0118", "zH2": 3.034, "nHI": 21.75},
        {"ra": "01:02:11.89", "dec": "02:52:07.18", "id": "57281-07858-0826", "zH2": 2.657, "nHI": 20.80},
        {"ra": "01:25:55.11", "dec": "-01:29:25.00", "id": "56898-07877-0966", "zH2": 2.665, "nHI": 21.75},
        {"ra": "01:26:54.45", "dec": "11:38:23.29", "id": "55831-04669-0080", "zH2": 2.603, "nHI": 20.50},
        {"ra": "01:36:44.02", "dec": "04:40:39.10", "id": "55508-04274-0691", "zH2": 2.779, "nHI": 20.75},
        {"ra": "02:16:02.33", "dec": "04:13:57.35", "id": "55486-04266-0012", "zH2": 2.661, "nHI": 20.55},
        {"ra": "02:19:26.55", "dec": "-01:10:57.30", "id": "55478-04237-0364", "zH2": 2.812, "nHI": 20.00},
        {"ra": "02:23:16.90", "dec": "-03:07:21.42", "id": "56904-07832-0378", "zH2": 2.583, "nHI": 22.00},
        {"ra": "07:54:02.68", "dec": "43:59:28.25", "id": "57067-08276-0092", "zH2": 2.948, "nHI": 21.40},
        {"ra": "07:56:34.69", "dec": "11:23:30.35", "id": "55602-04511-0874", "zH2": 3.315, "nHI": 21.00},
        {"ra": "07:59:01.28", "dec": "28:47:03.43", "id": "55535-04453-0850", "zH2": 2.822, "nHI": 21.30},
        {"ra": "08:03:51.64", "dec": "50:03:17.65", "id": "56992-07317-0693", "zH2": 2.977, "nHI": 20.65},
        {"ra": "08:07:57.45", "dec": "51:52:34.24", "id": "56741-07377-0768", "zH2": 3.124, "nHI": 21.00},
        {"ra": "08:16:14.21", "dec": "03:58:19.77", "id": "55869-04763-0096", "zH2": 3.682, "nHI": 20.00},
        {"ra": "08:21:26.13", "dec": "36:26:06.10", "id": "57449-08857-0340", "zH2": 2.597, "nHI": 21.30},
        {"ra": "08:55:02.19", "dec": "42:09:37.16", "id": "57375-08296-0646", "zH2": 2.719, "nHI": 22.30},
        {"ra": "08:58:59.67", "dec": "17:49:25.19", "id": "55913-05297-0566", "zH2": 2.625, "nHI": 20.40},
        {"ra": "09:11:46.70", "dec": "41:10:48.00", "id": "55999-04603-0104", "zH2": 2.840, "nHI": 21.15},
        {"ra": "09:18:50.50", "dec": "52:20:03.56", "id": "57039-07289-0121", "zH2": 3.230, "nHI": 21.35},
        {"ra": "09:47:38.40", "dec": "06:38:00.16", "id": "55926-04873-0354", "zH2": 2.954, "nHI": 20.80},
        {"ra": "09:48:27.31", "dec": "07:22:36.97", "id": "55926-04873-0684", "zH2": 2.671, "nHI": 21.40},
        {"ra": "09:55:49.68", "dec": "60:57:41.34", "id": "56014-05719-0786", "zH2": 2.894, "nHI": 20.10},
        {"ra": "10:06:40.78", "dec": "36:02:34.14", "id": "57453-08856-0500", "zH2": 3.210, "nHI": 21.20},
        {"ra": "10:08:52.61", "dec": "47:55:52.51", "id": "56338-06663-0946", "zH2": 2.852, "nHI": 21.55},
        {"ra": "10:11:04.27", "dec": "32:39:11.00", "id": "56329-06461-0750", "zH2": 2.540, "nHI": 21.35},
        {"ra": "10:14:04.96", "dec": "27:23:11.48", "id": "56334-06470-0814", "zH2": 3.025, "nHI": 21.75},
        {"ra": "10:31:43.87", "dec": "22:40:15.19", "id": "56298-06425-0304", "zH2": 2.516, "nHI": 21.50},
        {"ra": "10:45:02.97", "dec": "15:02:11.36", "id": "56009-05350-0802", "zH2": 3.657, "nHI": 21.60},
        {"ra": "10:47:21.79", "dec": "29:15:47.78", "id": "56356-06449-0618", "zH2": 2.978, "nHI": 20.65},
        {"ra": "10:52:51.23", "dec": "18:09:15.66", "id": "56035-05887-0388", "zH2": 2.866, "nHI": 21.50},
        {"ra": "11:10:41.05", "dec": "67:15:50.46", "id": "56741-07111-0732", "zH2": 3.343, "nHI": 20.60},
        {"ra": "11:11:03.78", "dec": "33:16:14.09", "id": "56370-06440-0770", "zH2": 2.960, "nHI": 20.00},
        {"ra": "11:11:24.18", "dec": "14:47:56.09", "id": "56017-05362-0176", "zH2": 3.049, "nHI": 21.70},
        {"ra": "11:22:14.56", "dec": "42:19:58.69", "id": "56013-04686-0206", "zH2": 2.620, "nHI": 20.60},
        {"ra": "11:23:40.09", "dec": "15:53:53.66", "id": "55986-05367-0926", "zH2": 3.392, "nHI": 21.20},
        {"ra": "11:31:55.38", "dec": "08:12:39.18", "id": "55947-05374-0724", "zH2": 2.716, "nHI": 21.20},
        {"ra": "11:35:17.10", "dec": "29:57:22.08", "id": "56342-06405-0832", "zH2": 2.694, "nHI": 21.40},
        {"ra": "11:44:10.88", "dec": "47:34:51.98", "id": "56401-06678-0237", "zH2": 2.588, "nHI": 21.00},
        {"ra": "11:44:52.49", "dec": "20:36:44.15", "id": "56309-06432-0648", "zH2": 3.118, "nHI": 21.05},
        {"ra": "11:45:52.44", "dec": "49:51:14.26", "id": "56412-06684-0118", "zH2": 3.043, "nHI": 20.80},
        {"ra": "11:53:14.86", "dec": "58:14:40.20", "id": "56658-07091-0724", "zH2": 2.663, "nHI": 21.00},
        {"ra": "12:00:51.84", "dec": "14:08:31.46", "id": "56009-05387-0256", "zH2": 3.034, "nHI": 19.35},
        {"ra": "12:28:56.08", "dec": "31:47:53.86", "id": "56364-06479-0390", "zH2": 2.544, "nHI": 20.55},
        {"ra": "12:36:02.11", "dec": "00:10:24.54", "id": "55647-03848-0266", "zH2": 3.033, "nHI": 20.55},
        {"ra": "12:41:10.70", "dec": "38:35:36.46", "id": "57424-08836-0360", "zH2": 2.950, "nHI": 20.80},
        {"ra": "12:42:01.74", "dec": "20:06:25.54", "id": "56088-05855-0612", "zH2": 3.387, "nHI": 20.95},
        {"ra": "12:42:34.82", "dec": "44:48:13.10", "id": "56365-06617-0748", "zH2": 2.872, "nHI": 21.40},
        {"ra": "12:45:27.17", "dec": "32:21:36.08", "id": "56358-06482-0070", "zH2": 3.206, "nHI": 20.35},
        {"ra": "12:48:29.51", "dec": "06:39:35.62", "id": "56016-04835-0844", "zH2": 2.530, "nHI": 20.55},
        {"ra": "12:59:17.31", "dec": "03:09:22.51", "id": "55325-04005-0624", "zH2": 3.246, "nHI": 21.40},
        {"ra": "13:07:09.97", "dec": "30:28:18.71", "id": "56362-06487-0380", "zH2": 3.594, "nHI": 21.35},
        {"ra": "13:11:29.11", "dec": "22:25:52.58", "id": "56066-05992-0136", "zH2": 3.092, "nHI": 20.80},
        {"ra": "13:19:04.34", "dec": "13:56:49.57", "id": "56003-05425-0142", "zH2": 3.253, "nHI": 20.65},
        {"ra": "13:26:18.07", "dec": "25:58:51.56", "id": "56096-05996-0912", "zH2": 2.887, "nHI": 21.60},
        {"ra": "13:31:11.41", "dec": "02:06:09.06", "id": "55622-04045-0836", "zH2": 2.922, "nHI": 21.30},
        {"ra": "13:36:50.63", "dec": "25:13:28.32", "id": "56089-05999-0079", "zH2": 2.810, "nHI": 20.25},
        {"ra": "13:58:08.94", "dec": "14:10:53.29", "id": "56014-05446-0139", "zH2": 2.892, "nHI": 21.20},
        {"ra": "13:59:35.08", "dec": "09:00:51.36", "id": "55958-05447-0810", "zH2": 2.766, "nHI": 20.30},
        {"ra": "14:11:18.14", "dec": "02:15:12.03", "id": "55634-04030-0564", "zH2": 2.969, "nHI": 20.10},
        {"ra": "14:17:45.90", "dec": "36:21:27.46", "id": "55246-03859-0592", "zH2": 3.339, "nHI": 22.45},
        {"ra": "14:21:41.26", "dec": "52:45:51.69", "id": "56799-07339-0068", "zH2": 2.653, "nHI": 21.45},
        {"ra": "14:30:42.90", "dec": "05:49:07.95", "id": "55691-04860-0172", "zH2": 2.837, "nHI": 20.80},
        {"ra": "14:49:24.08", "dec": "24:41:23.11", "id": "56067-06021-0794", "zH2": 3.293, "nHI": 20.80},
        {"ra": "15:04:50.99", "dec": "30:22:45.32", "id": "55245-03876-0340", "zH2": 2.781, "nHI": 21.60},
        {"ra": "15:12:22.27", "dec": "38:21:07.40", "id": "56066-05167-0082", "zH2": 2.977, "nHI": 21.65},
        {"ra": "15:15:04.52", "dec": "14:48:23.19", "id": "56030-05486-0112", "zH2": 2.782, "nHI": 20.70},
        {"ra": "15:44:43.05", "dec": "18:29:45.89", "id": "55352-03937-0212", "zH2": 3.166, "nHI": 21.45},
        {"ra": "15:46:20.43", "dec": "42:44:51.62", "id": "56101-06042-0364", "zH2": 3.324, "nHI": 20.90},
        {"ra": "16:04:32.33", "dec": "57:57:22.03", "id": "56448-06786-0724", "zH2": 2.867, "nHI": 20.65},
        {"ra": "16:06:38.54", "dec": "33:34:32.98", "id": "55721-04965-0091", "zH2": 3.085, "nHI": 20.80},
        {"ra": "16:38:31.22", "dec": "48:57:26.04", "id": "57186-08056-0154", "zH2": 2.757, "nHI": 20.30},
        {"ra": "16:41:04.00", "dec": "43:33:56.06", "id": "56091-06031-0436", "zH2": 3.024, "nHI": 20.20},
        {"ra": "17:06:15.68", "dec": "37:56:13.71", "id": "55836-04983-0122", "zH2": 2.831, "nHI": 21.65},
        {"ra": "21:58:28.89", "dec": "24:04:35.77", "id": "57311-07640-0252", "zH2": 2.688, "nHI": 21.30},
        {"ra": "22:28:07.36", "dec": "-02:21:17.17", "id": "55857-04380-0296", "zH2": 2.770, "nHI": 20.85},
        {"ra": "22:55:06.64", "dec": "19:49:10.14", "id": "56959-07609-0172", "zH2": 2.914, "nHI": 20.50},
        {"ra": "23:25:06.62", "dec": "15:39:29.31", "id": "56267-06143-0586", "zH2": 2.615, "nHI": 21.70},
        {"ra": "23:36:07.16", "dec": "22:53:25.83", "id": "56566-06519-0141", "zH2": 2.701, "nHI": 21.00},
    ]
    
    # ======================
    # Search of N+19 in DESI
    # ======================

    # If the cache folder contains all the systems
    if len(os.listdir(cache_folder_desi)) > 10:
        print(f"\n[INFO] All {len(systems)} systems are already cached in {cache_folder_desi}.\n")
    # Else, download and cache the spectrum for each system
    else:
        # Creation of Sparcl Client Instance
        client = SparclClient(connect_timeout=60.,read_timeout=10000, announcement=False)
        # Search radius (1.5 arcsec) in degrees
        radius = 1.5 / 3600.
        # Velocity range to search around the reported absorption redshift
        dv = 2500. 
        # Loop over all systems
        counter = 0
        for system in tqdm(systems, desc="Processing systems", unit="system"):
            # Coordinates
            ra = Angle(system["ra"], unit=u.hourangle).degree
            dec = Angle(system["dec"], unit=u.deg).degree
            # Redshift range to search
            z0 = system["zH2"]
            dz = (1 + z0) * (dv) / const.c.to("km/s").value
            # SPARCL constraints
            constraints = {
                "spectype" : ["QSO"],
                "data_release" : ["DESI-DR1"],
                "ra" : [ra - radius, ra + radius],
                "dec" : [dec - radius, dec + radius],
                "redshift":[z0 - dz, z0 + dz],
            }
            outfields = ["sparcl_id", "ra", "dec", "redshift", "spectype", "data_release"]
            fields = ["desiname", "ra", "dec", "sparcl_id", "specid", "flux", "wavelength", "ivar", "data_release", "spectype", "redshift", "model", "chi2", "redshift_err", "redshift_warning", "mask", "tsnr2_qso",]
            found = client.find(outfields=outfields, constraints=constraints)
            metadata = found.records
            if len(metadata) != 0:
                counter += 1
                retrieved = client.retrieve(uuid_list=found.ids, include=fields, dataset_list=["DESI-DR1"], limit=10)
                records = retrieved.records
                valid_records = [r for r in records if r.redshift_warning == 0]
                best_record = min(valid_records, key=lambda r: abs(r.redshift - z0))
                process_spectrum_record(best_record, counter, folder=cache_folder_desi, ra=ra, dec=dec)
        
        print(f"[INFO] Found {counter} out of {len(systems)} systems in SPARCL.")

    # ======================================
    # Downloading the N+19 SDSS DR20 spectra
    # ======================================

    # If the cache folder contains all the systems
    if len(os.listdir(cache_folder_sdss)) >= len(systems):
        print(f"\n[INFO] All {len(systems)} systems are already cached in {cache_folder_sdss}.\n")
    # Else, download and cache the spectra for each system
    else:
        # Search radius of 1 arcsec
        radius = 1. * u.arcsec
        # Loop over all systems
        counter = 0
        for system in tqdm(systems, desc="Processing systems", unit="system"):
            # Coordinates of the system researched
            ra = Angle(system["ra"], unit=u.hourangle).degree
            dec = Angle(system["dec"], unit=u.deg).degree
            pos = SkyCoord(ra=ra, dec=dec, unit="deg", frame="icrs")
            # Attempting to search for spectroscopic data in SDSS within the specified radius
            try:
                mjd, plate, fiberID = system["id"].split("-")
                spec : fits.HDUList = SDSS.get_spectra(plate=int(plate), fiberID=int(fiberID), mjd=int(mjd), data_release=20, timeout=10000)[0]
                name = generate_spectrum_name(ra, dec)
                filename = f"desi_J{name.replace(':', '')}.fits"
                spec.writeto(os.path.join(cache_folder_sdss, filename), overwrite=True)
                tqdm.write(f"[INFO] Found spectrum: {system["id"]}")
                counter += 1 
            except Exception as e:
                tqdm.write(f"[ERROR] SDSS query failed for system {system['ra']}, {system['dec']}")
                tqdm.write(f"Exception -> {type(e).__name__}: {e}")
                tqdm.write(f"{ra}, {dec}")

        print(f"\n[INFO] Found {counter} out of {len(systems)} systems in SDSS.")           

    # ======================================================================
    # Plotting the DESI and SDSS spectra of the N+19 spectra to compare them
    # ======================================================================

    # Looping over the systems to plot their spectra
    plot_folder_N19 = f"{SPECTRA_PLOTS_FOLDER}/Noterdaeme+19/N+19_desi_vs_sdss"
    os.makedirs(plot_folder_N19, exist_ok=True)
    if len(os.listdir(plot_folder_N19)) < 32:
        for system in tqdm(systems, desc="Plotting spectra", unit="system"):
            # Coordinates of the system
            ra = Angle(system["ra"], unit=u.hourangle).degree
            dec = Angle(system["dec"], unit=u.deg).degree
            name = generate_spectrum_name(ra, dec)
            filename = f"desi_J{name.replace(':', '')}.fits"
            desi_file = os.path.join(cache_folder_desi, filename)
            sdss_file = os.path.join(cache_folder_sdss, filename)
            # Checking if the system has both DESI and SDSS spectra cached
            if os.path.exists(desi_file) and os.path.exists(sdss_file):
                tqdm.write(f"[INFO] Plotting spectra for system: {name}")
                # Loading the spectra from the cached files
                spectrum_desi = load_spectrum_from_filename(filename, cache_folder_desi)
                spectrum_sdss = load_sdss_spectrum(sdss_file)
                spectrum_sdss.redshift = spectrum_desi.redshift
                # Plotting the spectra
                fig, ax = plt.subplots(figsize=(12,8))
                ax.plot(spectrum_sdss.wavelength/(1.+spectrum_sdss.redshift), spectrum_sdss.flux*(1.+spectrum_sdss.redshift), label=rf"SDSS, $S/N={spectrum_sdss.snr:.2f}$")
                ax.plot(spectrum_desi.wavelength/(1+spectrum_desi.redshift), spectrum_desi.flux*(1.+spectrum_desi.redshift), label=rf"DESI, $S/N={spectrum_desi.snr:.2f}$, $z_{{\mathrm{{em}}}}={spectrum_desi.redshift:.3f}$")
                h2_template = build_absorption_template(spectrum_desi, system["zH2"], system["nHI"])[0]
                ax.plot(spectrum_desi.wavelength/(1+spectrum_desi.redshift), h2_template, label=rf"$\mathrm{{H}}_2$ absorption template, $z_{{\mathrm{{H}}_2}}={system['zH2']:.3f}$, $N(\mathrm{{H}}_2)=10^{{{system['nHI']:.2f}}}\ \mathrm{{cm}}^{{-2}}$")
                ax.set_xlabel(r"Restframe wavelength $\lambda_{\mathrm{rest}}$ ($\AA$)")
                ax.set_xlim(1000, 1250)
                mask = (spectrum_desi.wavelength/(1+spectrum_desi.redshift) >= 1000) & (spectrum_desi.wavelength/(1+spectrum_desi.redshift) <= 1250)
                ax.set_ylim(0, max(h2_template[mask]))
                plt.legend(loc="upper left", fontsize=10)
                plt.grid(True, alpha=.3)
                plt.tight_layout()
                plt.savefig(os.path.join(plot_folder_N19, f"{filename.replace('.fits', '')}.png"), dpi=300)
                plt.close(fig)    
    # If the spectra have already been plotted, inform the user
    else:
        print(f"\n[INFO] All spectra have already been plotted in {plot_folder_N19}.\n")

    # =======================================================================
    # Information on systems in N+19 candidates and this study search sample
    # =======================================================================

    # Loading the search sample table to check for N+19 spectra
    data = load_search_sample_table()
    # Filtering the search sample data to only include candidates systems from our search
    cand_data = data[data[Col.CATEGORY].isin([Categories.CONFIRMED, Categories.UNSURE])]
    counter = 0
    # Looping over the systems to check for N+19 spectra in the search sample
    for system in tqdm(systems, desc="Checking N+19 spectra in the search sample", unit="system"):
        # Retrieving the RA and Dec of the system
        ra = Angle(system["ra"], unit=u.hourangle).degree
        dec = Angle(system["dec"], unit=u.deg).degree
        # Creating a mask to find the system in the search sample based on RA and Dec, with a tolerance of 1 arcsec
        mask = (np.abs(data[Col.RA] - ra) < 1./3600.) & (np.abs(data[Col.DEC] - dec) < 1./3600.)
        if np.sum(mask) > 0:
            row = data.loc[mask, :]
            tqdm.write(f"[INFO] Found system {row[Col.FILENAME].values[0]}. The DESI cross-correlation analysis yielded:")
            tqdm.write(f"\t- Emission redshift: {row[Col.QSO_Z].values[0]}")
            tqdm.write(f"\t- Absorption redshift: {row[Col.Z].values[0]} ({system["zH2"]} in N+19)")
            tqdm.write(f"\t- SNR: {row[Col.SNR].values[0]}")
            tqdm.write(f"\t- Category (after visual inspection): {row[Col.CATEGORY].values[0]}")
            tqdm.write(f"\t- Correlation parameter value: {row[Col.CORR_PARAM].values[0]}\n")
        if np.sum(mask & data[Col.CATEGORY].isin([Categories.CONFIRMED])) > 0:
            counter += 1
    print(f"\n[INFO] Found {counter} systems detected in both N+19 the DESI cross-correlation analysis.\n")

    # =================================================================
    # Searching for spectra of this study candidate sample in SDSS-DR20
    # =================================================================

    # If the cache folder contains all the systems
    if len(os.listdir(cache_folder_sdss_2)) >= 22:
        print(f"\n[INFO] All {len(cand_data)} systems are already cached in {cache_folder_sdss_2}.\n")
    # Else, download and cache the spectrum for each system
    else:
        counter = 0
        # Looping over these systems to search for relevant spectra in SDSS-DR20
        for _, row in tqdm(cand_data.iterrows(), desc="Searching for spectra in SDSS-DR20", unit="system", total=len(cand_data)):
            # Retrieving the RA and Dec of the system
            pos = SkyCoord(ra=row[Col.RA], dec=row[Col.DEC], unit="deg", frame="icrs")
            try:
                xid : Table = SDSS.query_region(pos, radius=2.*u.arcsec, spectro=True, data_release=20, timeout=10000)
                if len(xid) > 0:
                    dz = np.abs(xid["z"] - row[Col.QSO_Z])
                    idx = np.nanargmin(dz)
                    best_match = xid[idx]
                    spec : fits.HDUList = SDSS.get_spectra(plate=best_match["plate"], fiberID=int(best_match["fiberID"]), mjd=int(best_match["mjd"]), data_release=20, timeout=10000)[0]
                    spec.writeto(os.path.join(cache_folder_sdss_2, row[Col.FILENAME]), overwrite=True)
                    tqdm.write(f"[INFO] Found spectrum: {row[Col.FILENAME]} in SDSS-DR20")
                    counter += 1
            except Exception as e:
                pass
        print(f"\n[INFO] Found {counter}/{len(cand_data)} systems detected in the DESI cross-correlation analysis with SDSS-DR20 spectra.\n")

    
    # Looping over the systems to plot their spectra
    plot_folder_N19_2 = f"{SPECTRA_PLOTS_FOLDER}Noterdaeme+19/candidates_desi_vs_sdss/"
    os.makedirs(f"{plot_folder_N19_2}double/", exist_ok=True)
    os.makedirs(f"{plot_folder_N19_2}combined/", exist_ok=True)
    cand_data = data[data[Col.CATEGORY].isin([Categories.CONFIRMED, Categories.UNSURE]) | (data[Col.FILENAME] == "desi_J081614.21+035819.79.fits")]
    if len(os.listdir(f"{plot_folder_N19_2}double/")) <= 23:
        for _, row in tqdm(cand_data.iterrows(), desc="Plotting spectra", unit="system", total=len(cand_data)):
            sdss_file = os.path.join(cache_folder_sdss_2, row[Col.FILENAME]) if row[Col.FILENAME] != "desi_J081614.21+035819.79.fits" else os.path.join(cache_folder_sdss, "desi_J081614.21+035819.77.fits")
            # Checking if the system has both DESI and SDSS spectra cached
            if os.path.exists(sdss_file):
                tqdm.write(f"[INFO] Plotting spectra for system: {row[Col.FILENAME]}")
                # Loading the spectra from the cached files
                spectrum_desi = load_spectrum_from_filename(row[Col.FILENAME])
                spectrum_sdss = load_sdss_spectrum(sdss_file)
                spectrum_sdss.redshift = spectrum_desi.redshift

                # Plotting both spectra
                fig, ax = plt.subplots(figsize=(12,8))
                ax.plot(spectrum_sdss.wavelength/(1.+spectrum_sdss.redshift), spectrum_sdss.flux*(1.+spectrum_sdss.redshift), label=rf"SDSS, $S/N={spectrum_sdss.snr:.2f}$")
                ax.plot(spectrum_desi.wavelength/(1+spectrum_desi.redshift), spectrum_desi.flux*(1.+spectrum_desi.redshift), label=rf"DESI, $S/N={spectrum_desi.snr:.2f}$, $z_{{\mathrm{{em}}}}={spectrum_desi.redshift:.3f}$, Category: {row[Col.CATEGORY]}")
                mask = (spectrum_desi.wavelength/(1+spectrum_desi.redshift) >= 1000) & (spectrum_desi.wavelength/(1+spectrum_desi.redshift) <= 1250)

                log_nhi = row[Col.LOG_N_HI] if not np.isnan(row[Col.LOG_N_HI]) else 20.

                h2_template = build_absorption_template(spectrum_desi, row[Col.Z], log_nhi)[0]
                ax.plot(spectrum_desi.wavelength/(1+spectrum_desi.redshift), h2_template, label=rf"$\mathrm{{H}}_2$ absorption template, $z_{{\mathrm{{H}}_2}}={row[Col.Z]:.3f}$, $N(\mathrm{{HI}})=10^{{{log_nhi:.2f}}}\ \mathrm{{cm}}^{{-2}}$")
                ax.set_ylim(0, max(h2_template[mask]))
                ax.set_xlabel(r"Restframe wavelength $\lambda_{\mathrm{rest}}$ ($\AA$)")
                ax.set_ylabel(r"$f_{\lambda}\ [10^{-17}\ erg\ s^{-1}\ cm^{-2}\ \AA^{-1}]$")
                ax.set_xlim(1000, 1250)
                plt.legend(loc="upper left", fontsize=10)
                plt.grid(True, alpha=.3)
                plt.tight_layout()
                plt.savefig(os.path.join(plot_folder_N19_2, f"double/{row[Col.FILENAME].replace('.fits', '')}.png"), dpi=300)
                plt.close(fig)

                # Plotting the combined spectrum
                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12,8))
                
                wave=spectrum_sdss.wavelength
                desi_flux=interp1d(spectrum_desi.wavelength, spectrum_desi.flux, bounds_error=False, fill_value=np.nan)(wave)
                desi_ivar=interp1d(spectrum_desi.wavelength, spectrum_desi.ivar, bounds_error=False, fill_value=.0)(wave)

                sdss_flux, sdss_ivar = spectrum_sdss.flux, spectrum_sdss.ivar
                sdss_mask = np.isfinite(sdss_flux) & np.isfinite(sdss_ivar) & (sdss_ivar > 0)
                desi_mask = np.isfinite(desi_flux) & np.isfinite(desi_ivar) & (desi_ivar > 0)
                ivar1, ivar2 = np.where(sdss_mask, sdss_ivar, 0), np.where(desi_mask, desi_ivar, 0)
                flux1, flux2 = np.where(sdss_mask, sdss_flux, 0), np.where(desi_mask, desi_flux, 0)
                combined_ivar = ivar1+ivar2
                combined_flux = np.divide(flux1*ivar1 + flux2*ivar2, combined_ivar, out=np.full_like(combined_ivar, np.nan, dtype=float), where=(combined_ivar>0))

                if row[Col.FILENAME] in ["desi_J081614.21+035819.79.fits", "desi_J142141.26+524551.52.fits", "desi_J160638.53+333432.97.fits"]:
                    #filename = os.path.join(plot_folder_N19, f"{row[Col.FILENAME][:-5]}.dat")
                    with open(f"{plot_folder_N19}/{row[Col.FILENAME][:-5]}.dat", "w") as f:
                        for w, flux, ivar in zip(wave, combined_flux, combined_ivar):
                            f.write(f"{w:12.6f} {flux:12.6g} {ivar:12.6g}\n")

                region_snr = (wave >= 1400*(1.+spectrum_desi.redshift)) & (wave <= 1500*(1.+spectrum_desi.redshift))
                snr = np.median(combined_flux[region_snr]*np.sqrt(combined_ivar[region_snr]))

                mask1 = (spectrum_desi.wavelength/(1+spectrum_desi.redshift) >= 1040) & (spectrum_desi.wavelength/(1+spectrum_desi.redshift) <= 1120)
                ax1.plot(wave/(1.+spectrum_desi.redshift), combined_flux*(1.+spectrum_desi.redshift), label=rf"Combined spectrum ({row[Col.CATEGORY]}) ($S/N={snr:.2f}$)")
                ax1.plot(spectrum_desi.wavelength/(1+spectrum_desi.redshift), h2_template, label=rf"$\mathrm{{H}}_2$ absorption template, $z_{{\mathrm{{H}}_2}}={row[Col.Z]:.3f}$, $N(\mathrm{{HI}})=10^{{{log_nhi:.2f}}}\ \mathrm{{cm}}^{{-2}}$")
                ax1.set_ylabel(r"$f_{\lambda}\ [10^{-17}\ erg\ s^{-1}\ cm^{-2}\ \AA^{-1}]$")
                ax1.set_ylim(0, max(h2_template[mask1]))
                ax1.set_xlim(1040, 1120)
                ax1.legend(loc="lower right", fontsize=9)
                ax1.grid(True, alpha=.3)

                mask2 = (spectrum_desi.wavelength/(1+spectrum_desi.redshift) >= 1180) & (spectrum_desi.wavelength/(1+spectrum_desi.redshift) <= 1240)
                ax2.plot(wave/(1.+spectrum_desi.redshift), combined_flux*(1.+spectrum_desi.redshift), label=rf"Combined spectrum ({row[Col.CATEGORY]}) ($S/N={snr:.2f}$)")
                ax2.plot(spectrum_desi.wavelength/(1+spectrum_desi.redshift), h2_template, label=rf"$\mathrm{{H}}_2$ absorption template, $z_{{\mathrm{{H}}_2}}={row[Col.Z]:.3f}$, $N(\mathrm{{HI}})=10^{{{log_nhi:.2f}}}\ \mathrm{{cm}}^{{-2}}$")
                ax2.set_ylabel(r"$f_{\lambda}\ [10^{-17}\ erg\ s^{-1}\ cm^{-2}\ \AA^{-1}]$")
                ax2.set_ylim(0, max(h2_template[mask2]))
                ax2.set_xlabel(r"Restframe wavelength $\lambda_{\mathrm{rest}}$ ($\AA$)")
                ax2.set_xlim(1180, 1240)
                ax2.legend(loc="lower right", fontsize=9)
                ax2.grid(True, alpha=.3)

                plt.tight_layout()
                plt.savefig(os.path.join(plot_folder_N19_2, f"combined/{row[Col.FILENAME].replace('.fits', '')}.png"), dpi=300)
                plt.close(fig)

    # If the spectra have already been plotted, inform the user
    else:
        print(f"\n[INFO] All spectra have already been plotted in {plot_folder_N19_2}.\n")

    # Returning to the calling function
    return
