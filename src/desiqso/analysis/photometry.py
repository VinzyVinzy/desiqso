# Packages import
import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import pickle
from scipy.interpolate import interp1d
from speclite.filters import load_filters
from tqdm import tqdm

# Local imports
from src.desiqso.config import (settings, COMPOSITE_SPECTRA_FOLDER, PHOTOMETRY_ANALYSIS_FOLDER,)
from src.desiqso.constants import (Categories, ColNames, MagColNames, Modes,)
from src.desiqso.data.loader import load_spectrum_from_filename
from src.desiqso.models.dataset import AnalysisResults
from src.desiqso.utils.helpers import compute_legacy_magnitude

# Function to load the Vanden Berk+01 and Selsin+16 composite spectra and combine them into a single spectrum
def load_composite_spectrum() -> tuple[np.ndarray, np.ndarray]:
    """"""

    # Load the Vanden Berk+01 composite spectrum
    vanden01 = np.loadtxt(os.path.join(COMPOSITE_SPECTRA_FOLDER, "VandenBerk2001.dat"))
    if vanden01.ndim != 2 or vanden01.shape[1] < 2:
        raise ValueError(f"[ERROR] The composite spectrum file is not in the expected format. It should have at least two columns (wavelength and flux).")

    # Load the Selsing+16 composite spectrum
    selsing16 = np.loadtxt(os.path.join(COMPOSITE_SPECTRA_FOLDER, "Selsing2015.dat"))
    if selsing16.ndim != 2 or selsing16.shape[1] < 2:
        raise ValueError(f"[ERROR] The composite spectrum file is not in the expected format. It should have at least two columns (wavelength and flux).")

    # Extract wavelength and flux from the composite spectrum (third column, if available, is the error)
    wave_vdb = vanden01[:, 0] * u.AA
    flux_vdb = vanden01[:, 1]
    wave_sel = selsing16[:, 0] * u.AA
    flux_sel = selsing16[:, 1]

    # Select the normalisation wavelength range (8000-8400 Å)
    norm_reg = ((wave_vdb >= 4000 * u.AA) & (wave_vdb <= 4600 * u.AA))
    # Interpolate the Selsing+16 composite onto the Vanden Berk+01 wavelength grid
    f_interp = interp1d(wave_sel, flux_sel, bounds_error=False, fill_value=np.nan)
    flux_sel_interp = f_interp(wave_vdb)
    # Compute the normaliztion factor and rescale the Vanden Berk+01 composite
    ratio = (flux_sel_interp[norm_reg] / flux_vdb[norm_reg])
    flux_sel_scaled = flux_sel / np.nanmedian(ratio)
    # Combining the two composites into a single spectrum
    mask_vdb = wave_vdb < 5000 * u.AA
    mask_sel = wave_sel >= 5000 * u.AA
    wave_combined = np.concatenate([wave_vdb[mask_vdb], wave_sel[mask_sel]])
    flux_combined = np.concatenate([flux_vdb[mask_vdb], flux_sel_scaled[mask_sel]])
    sort_idx = np.argsort(wave_combined.value)
    wave_rest = wave_combined[sort_idx]
    flux_rest = flux_combined[sort_idx]

#    fig, ax = plt.subplots(figsize=(10, 6))
#    ax.plot(wave_rest, flux_rest, label="Combined composite", lw=3.)
#    ax.plot(wave_sel, flux_sel_scaled, label="Selsing+16")
#    ax.plot(wave_vdb, flux_vdb, label="Vanden Berk+01")
#    plt.legend()
#    plt.show(block=True)

    # Remove invalid rows
    valid = (np.isfinite(wave_rest.value) & np.isfinite(flux_rest) & (wave_rest.value > 0))
    wave_rest = wave_rest[valid]
    flux_rest = flux_rest[valid]

    return wave_rest, flux_rest

# Function to compute the SMC Bar extinction curve
def smc_extinction_curve(wave : u.Quantity) -> np.ndarray:
    """
    Compute the SMC Bar extinction curve using the 
    Fitzpatrick & Massa (1990 - FM90) parametrisation 
    with Gordon+03 SMC Bar reported mean parameters.

    Parameters
    ----------
    wavelength : astropy.units.Quantity
        Rest-frame wavelength grid.
    
    Returns
    -------
    tau : np.ndarray
        Extinction curve A(lambda)/A(V).
    """

    # Convert the wavelengths to inverse microns
    x = (1. / wave).to(1. / u.micron).value

    # SMC Bar parameters (Gordon+03)
    x0      = 4.600
    gamma   = 1.000
    c1      =-4.959
    c2      = 2.264
    c3      = 0.389
    c4      = 0.461
    rv      = 2.740

    # Drude profile: 2175 AA bump
    dx = x**2 / (
        (x**2 - x0**2)**2 + x**2 * gamma**2
    )

    # Far-UV curvature
    fx = np.zeros_like(x)
    mask_fuv = x > 5.9
    fx[mask_fuv] = (
        0.5392 * (x[mask_fuv] - 5.9)**2 
        + 0.05644 * (x[mask_fuv] - 5.9)**3
    )

    # FM90 parametrisation
    tau_fm = (c1 + c2*x + c3*dx + c4*fx) / rv + 1.

    # Infrared extension
    x_join = 2.269
    tau_ir = 1.11 * 1.415 * (x / x_join)**1.7
    # Normalisation at the junction
    idx = np.argmin(np.abs(x - x_join))
    norm = tau_fm[idx] / tau_ir[idx]

    # Combine optical/UV and infrared extinction curves
    tau = np.where(x > x_join, tau_fm, tau_ir*norm)
    return tau

# Function to compute synthetic photometry for a quasar using the VanedenBerk+01 and Selsing+16composite spectra
def quasar_synthetic_photometry(zem : float, Av : float, wave_rest : np.ndarray, flux_rest : np.ndarray) -> dict[str, float]:
    """
    Compute synthetic AB magnitudes and colors for a quasar using the Selsing+16 composite spectrum.

    The composite is attenuated by SMC dust at the quasar redshift, shifted to the observer frame, and integrated through the SDSS-2010 g/i/r/z and WISE W1 filters.

    :param zem: Quasar emission redshift.
    :type zem: float
    :param Av: Visual extinction in magnitudes, in the quasar rest frame.
    :type Av: float
    :return: A dictionnary containing the emission redshift, the visual extinction, the synthetic g-band, r-band and W1-band AB magnitudes, and the  synthetic g-r and W1-r colors.
    :rtype: dict[str, float]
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

#
def synthetic_photometry_analysis() -> None:
    """"""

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
        os.makedirs(PHOTOMETRY_ANALYSIS_FOLDER, exist_ok=True)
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
            path = os.path.join(PHOTOMETRY_ANALYSIS_FOLDER, "colors_vs_redshift")
            os.makedirs(path, exist_ok=True)
            plt.savefig(f"{PHOTOMETRY_ANALYSIS_FOLDER}colors_vs_redshift/{col}.png", dpi=300, bbox_inches="tight")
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

        # Load the SDSS-2010 g/i/r and WISE W1 filters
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
#        data["E(g-r)"] = E_g_r
#        data["E(r-i)"] = E_r_i
#        data["E(r-z)"] = E_r_z
#        data["E(r-W1)"] = E_r_w1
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

    # Loop on the colors used for prediction
    print("\n[INFO] Plotting fitted extinction and residuals distributions...\n")
    # Configuring plot
    plot_config = {
    "Av_fit": {
        "column": "Av_fit ({col})",
        "bins": extinctions,
        "xlabel": r"Visual extinction $A_V$ (mag)",
        "filename": "fitted_Av",
        "xlim": None
    },
    "IR": {
        "column": "R_r-W1 ({col})",
        "bins": np.arange(-2, 2.8, 0.2),
        "xlabel": r"Infrared residual $(r-W1)_\mathrm{obs} - (r-W1)_\mathrm{pred}$ (mag)",
        "filename": "r-W1_residuals",
        "xlim": (-2, 2.8)
    },
    "Optical": {
        "column": "R_r-z ({col})",
        "bins": np.arange(-0.7, 0.6, 0.05),
        "xlabel": r"Optical residual $(r-z)_\mathrm{obs} - (r-z)_\mathrm{pred}$ (mag)",
        "filename": "r-z_residuals",
        "xlim": (-0.7, 0.6)
    }}
    
    # Mask to select the candidates
    conf_mask = data[ColNames.CATEGORY].isin([Categories.CONFIRMED])
    ref_mask = ~conf_mask
    fits = ["g-r", "r-i"]      
    for fit in fits:
        os.makedirs(f"{PHOTOMETRY_ANALYSIS_FOLDER}", exist_ok=True)
        for config in plot_config.values():
            plot_distributions(
                data=data,
                column=config["column"].format(col=fit),
                bins=config["bins"],
                x_label=config["xlabel"]+f" (predicted from $({fit})$)",
                output_file=(
                    f"{PHOTOMETRY_ANALYSIS_FOLDER}"
                    f"{config['filename']}_{fit}.png"
                ),
                ref_mask=ref_mask,
                conf_mask=conf_mask,
                xlim=config["xlim"]
            )

    # Plotting
    for col in col_list:
        fig, ax = plt.subplots(figsize=(10,6))
        # Observed colors: scatter
        ax.scatter(data.loc[ref_mask, ColNames.QSO_Z], data.loc[ref_mask, col], color="black", alpha=0.2, s=6, label=rf"Search sample ($N={sum(ref_mask)}$)")
        ax.scatter(data.loc[conf_mask, ColNames.QSO_Z], data.loc[conf_mask, col], color="tab:red", alpha=0.7, s=20, label=rf"Confirmed ($N={sum(conf_mask)}$)")
        # Median observed color: search sample
        z_bin = pd.cut(data.loc[ref_mask, ColNames.QSO_Z], np.arange(2.6, 3.725, .025))
        median_colors = (data.loc[ref_mask].groupby(z_bin, observed=True)[col].median())
        z_centers = np.array([interval.mid for interval in median_colors.index])
        ax.plot(z_centers, median_colors.values, color="tab:blue", lw=2, label="Search sample median")
        # Synthetic colors for given Av values
        for Av in [0., .1, .2, .3]:
            i_Av = np.argmin(np.abs(extinctions-Av))
            ax.plot(redshifts, colors[col][:,i_Av], label=rf"$A_V={extinctions[i_Av]:.2f}$", lw=1.5, ls="--")
        # Formatting
        ax.set_xlabel(r"$z_\mathrm{em}$")
        ax.set_ylabel(f"{col} [mag]")
        ax.set_xlim(redshifts[0], redshifts[-1])
        ymin, ymax = np.quantile(data.loc[ref_mask, col].dropna().values, (0.02, 0.98))
        delta = ymax - ymin
        ax.set_ylim(ymin - .1*delta, ymax + .1*delta)
        ax.set_title(rf"{col} - Synthetic predictions from $A_V$ fitted using {fit}")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{PHOTOMETRY_ANALYSIS_FOLDER}/{col}_vs_qso-z.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # Return to the main program
    return

def plot_distributions(data, column, bins, x_label, output_file, ref_mask, conf_mask, xlim=None):
    """
    Plot distributions using two independent linear y-axes.

    Left axis: Search sample.
    Right axis: Candidates and rejected sample.
    """

    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax2 = ax1.twinx()

    samples = {
        "Search sample": (ref_mask, "blue", 1.5, ax1),
        "Confirmed": (conf_mask, "orange", 3., ax2),
    }

    handles = []

    for name, (mask, color, lw, ax) in samples.items():

        values = data.loc[mask, column].dropna()
        median = np.nanmedian(values)

        # Histogram
        hist = ax.hist(values, bins=bins, histtype="step", color=color, linewidth=lw, label=rf"{name} ($N={len(values)}$)")

        # Median
        median_line = ax.axvline(median, color=color, linestyle="dashed", linewidth=1.5, label=rf"{name} median: {median:.3f}")

        handles.extend([hist[-1][0], median_line])

    # Axis labels
    ax1.set_xlabel(x_label)
    ax1.set_ylabel("Number of spectra (search sample)")
    ax2.set_ylabel("Number of spectra (confirmed)")

    # Both axes are linear
    ax1.set_yscale("linear")
    ax2.set_yscale("linear")

    if xlim is not None:
        ax1.set_xlim(xlim)

    ax1.grid(True, alpha=0.3)

    # Combined legend
    ax1.legend(
        handles=handles,
        title="Sample categories",
        fontsize=9,
        loc="upper right"
    )

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return
