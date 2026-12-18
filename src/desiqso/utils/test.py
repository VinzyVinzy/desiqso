"""
This module is dedicated to perform tests on the code.
"""

# Packages import
import numpy as np
import os

# Local imports
from src.desiqso.analysis.metallicity import curve_of_growth
from src.desiqso.analysis.photometry import (plot_photometry_analysis_figures, synthetic_photometry_analysis,)
from src.desiqso.analysis.spectra_stacker import build_absorption_stacks
from src.desiqso.constants import (Col, Categories,)
from src.desiqso.data.sample import (explore_N19_samples, load_search_sample_table, build_search_sample_table,)
from src.desiqso.data.spectroscopy import (LINES,)
from src.desiqso.utils.paper import make_results_table_latex
from src.desiqso.visualization.other import (didactic_mock_spectra, plot_corr_param_dist, col_density_vs_completeness, plot_velocity_offset_dist,)
from src.desiqso.visualization.spectra import plot_all_confirmed_spectra

# Entry point for the `make test` command
if __name__ == "__main__":

#    col_density_vs_completeness()
#    didactic_mock_spectra()
#    explore_N19_samples()
#    make_results_table_latex()
#    plot_corr_param_dist()
#    plot_all_confirmed_spectra()
#    plot_velocity_offset_dist()
#    build_absorption_stacks()
#    synthetic_photometry_analysis()
#    build_search_sample_table()
#    plot_photometry_analysis_figures()
    curve_of_growth()

    pass
