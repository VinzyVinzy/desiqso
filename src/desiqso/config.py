"""
This module contains global configuration parameters for the program.
It contains parameters related to the following tasks:
- Matplotlib plots settings
- Spectra analysis (cross-correlation analysis, statistics analysis)
- Synthetic profiles generation (SNR estimation region, redshift range, etc.)
- Files paths (spectra data, synthetic profiles, etc.)
"""

# Matplotlib plots settings
settings = {
    'font.size'             : 16,
    'axes.linewidth'        : 2.0,
    'xtick.major.size'      : 12.0,
    'xtick.minor.size'      : 8.0,
    'xtick.major.width'     : 2.0,
    'xtick.minor.width'     : 1.5,
    'xtick.direction'       : 'in', 
    'xtick.minor.visible'   : True,
    'xtick.top'             : False,
    'ytick.major.size'      : 6.0,
    'ytick.minor.size'      : 4.0,
    'ytick.major.width'     : 2.0,
    'ytick.minor.width'     : 1.5,
    'ytick.direction'       : 'in', 
    'ytick.minor.visible'   : True,
    'ytick.right'           : True,
}

# ================
# Spectra analysis parameters
# ================

# Threshold for the p-value (log10) to consider a successful cross-correlation detection
PVALUE_THRESHOLD = -10.

# Threshold for the correlation parameter to consider a successful cross-correlation detection
CORRELATION_PARAM_THRESHOLD = 0.43

# Threshold for the Core Transmission to consider a successful cross-correlation detection
CORE_TRANSMISSION_THRESHOLD = 0.2

# ================
# Spectra retrieval parameters
# ================

# Minimum redshift for QSOs spectra retrieval
REDSHIFT_RANGE = [2.6, 10.]

# Number of QSOs spectra to retrieve by RA slice
NUMBER_OF_SPECTRA = 10000

# ================
# Cross-correlation parameters
# ================

# Parameter to know whether to use the basic preliminary synthetic profiles (from Pasquier) or not
USE_BASIC_SYNTHETIC_PROFILES = False

# SNR threshold for performing the cross-correlation analysis
SNR_THRESHOLD = 1.5

# Velocity range for the cross-correlation analysis (in km/s)
VELOCITY_RANGE = 2500.

# Number of redshift values to search for the H₂ absorption features in the cross-correlation analysis
NUM_REDSHIFT_VALUES = 100

# Threshold for the cross-correlation function to consider a H₂ absorption features in the synthetic profile
ABSORPTION_FEATURE_THRESHOLD = 0.95

# Threshold for the cross-correlation fonction to consider a core H₂ absorption feature in the synthetic profile
CORE_ABSORPTION_FEATURE_THRESHOLD = 0.15

# Flag to multiply the synthetic profiles by the estimated continuum level of the spectrum for the cross-correlation analysis
MULTIPLY_BY_CONTINUUM = True

# Flag to plot the correlation coefficients as a function of redshift for each spectrum
PLOT_CORRELATION_COEFFICIENTS = False

# Flag to plot the 2D distribution of the correlation coefficient and the core transmission for each redshift value during the cross-correlation analysis
PLOT_2D_DISTRIBUTION = False

# =========================
# Results files management
# =========================

# Path to the folder containing the figures
FIGURES_FOLDER = "outputs/figures/"

# Path to the folder containing the results
RESULTS_FOLDER = "outputs/results/"

# Path to the spectra plots folder
SPECTRA_PLOTS_FOLDER = FIGURES_FOLDER + "spectra/"

# Path to the statistics plots folder
STATISTICS_PLOTS_FOLDER = FIGURES_FOLDER + "statistics/"

# Path to the sample statistics results folder
SAMPLE_STATISTICS_FOLDER = FIGURES_FOLDER + "sample_statistics/"

# Path to the physical analysis results folder
PHYSICAL_ANALYSIS_FOLDER = FIGURES_FOLDER + "physical_analysis/"

# Path to cross-correlation analysis results folder
CROSS_CORRELATION_RESULTS_FOLDER = RESULTS_FOLDER + "cross_correlation/"

# Path to cross-correlation analysis figures folder
CROSS_CORRELATION_FIGURES_FOLDER = FIGURES_FOLDER + "cross-correlation/"

# Path to the metallicity analysis results folder
METALLICITY_FIGURES_FOLDER = FIGURES_FOLDER + "metallicity/"

# Path to the synthetic photometry analysis results folders
PHOTOMETRY_ANALYSIS_FOLDER = RESULTS_FOLDER + "photometry/"
PHOTOMETRY_FIGURES_FOLDER = FIGURES_FOLDER + "photometry/"

# Path to the composite spectra folder built
COMPOSITE_SPECTRA_FILE = RESULTS_FOLDER + "composite_spectra/composite_spectra.npz"
COMPOSITE_SPECTRA_FIGURES_FOLDER = FIGURES_FOLDER + "composite_spectra/"

# Path to the exported lists folder
EXPORTED_LISTS_FOLDER = RESULTS_FOLDER + "exported_lists/"

# Path to the file stocking the complete search sample table
SEARCH_SAMPLE_TABLE_PATH = RESULTS_FOLDER + "samples/search_sample_table.parquet"


# =========================
# Data files management
# =========================

# Path to the folder containing the preliminary cross-correlation analysis results (by Pasquier)
PRELIMINARY_DATA_PATH = "data/raw/preliminary/"

# Path to the folder containing the visual inspection results (by Pasquier)
VISUAL_INSPECTION_PATH = "data/processed/visual_inspection/"

# Path to the spectra data folder
SPECTRA_DATA_FOLDER = "data/raw/spectra/"

# Path to the DESI spectra folder
DESI_SPECTRA_FOLDER = SPECTRA_DATA_FOLDER + "desi/"

# Path to the PAQS spectra folder
PAQS_SPECTRA_FOLDER = SPECTRA_DATA_FOLDER + "paqs/"

# Path to the magnitudes data folder
MAGNITUDES_DATA_FOLDER = "data/raw/magnitudes/"

# Path to the physical data folder
PHYSICAL_DATA_FOLDER = "data/raw/physical_data/"

# Path to the image data folder
IMAGE_DATA_FOLDER = "data/raw/images/"

# Path to the synthetic profiles folder
SYNTHETIC_PROFILES_FOLDER = "data/processed/synthetic_profiles/"

# Path to the composite spectra folder
COMPOSITE_SPECTRA_FOLDER = "data/external/quasar_composite/"

# Path to the spectroscopic data table file
ATOMIC_DATA_TABLE_FILE = "data/external/spectroscopy/atom.dat"
LINE_LIST_FILE = "data/external/spectroscopy/linelist.dat"
