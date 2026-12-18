"""
"""

# Importing necessary libraries
from astropy.coordinates import Angle
import numpy as np

# Local imports
from src.desiqso.constants import (Categories, Col,)
from src.desiqso.data.sample import load_search_sample_table

# Utility function to print a ready to use LaTeX table from our results to use in the paper
def make_results_table_latex() -> None:
    """
    This function prints a ready to use LaTeX table from our results to use in the paper. It retrieves the relevant data from the `search_sample` table and formats it into a LaTeX table format.
    """

    # List of all systems from Noterdaeme+19 to include in the table
    N19_systems = [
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
    # Build a set of unique (hour, minute, degree) pairs from the N19 coordinates
    n19_ra_hm_dec = {tuple(system["ra"].split(":")[:2] + system["dec"].split(":")[:1]) for system in N19_systems}

    # Loading the data and selecting only the confirmed and unsure candidates
    data = load_search_sample_table()
    conf = data[data[Col.CATEGORY].isin([Categories.CONFIRMED])]
    unsu = data[data[Col.CATEGORY].isin([Categories.UNSURE])]

    # Looping over the confirmed table rows and printing the relevant information in LaTeX format
    for _, row in conf.iterrows():
        # Formatting the RA and Dec values
        ra_h, ra_m, ra_s = Angle(row[Col.RA], unit="deg").hms
        dec_d, dec_m, dec_s = Angle(row[Col.DEC], unit="deg").dms
        ra_str = f"{int(ra_h):02d}:{int(ra_m):02d}:{abs(ra_s):05.2f}"
        sign = "+" if row[Col.DEC] >= 0 else "-"
        dec_str = f"{sign}{int(abs(dec_d)):02d}:{int(abs(dec_m)):02d}:{abs(dec_s):05.2f}"
        # Formatting the relative speed values
        rel_str = f"{'+' if row[Col.REL_SPEED] >= 0 else '-'}{round(abs(row[Col.REL_SPEED]) / 10) * 10:.0f}"
        # Formatting the A_V values
        av_str = f"{row[Col.AV_FIT]:.2f}" if not np.isnan(row[Col.AV_FIT]) else "N/A"
        # Formatting the reference
        ra_hm_dec = (f"{int(ra_h):02d}", f"{int(ra_m):02d}", f"{int(dec_d):02d}")
        ref_str = "\\cite{Noterdaeme2019}" if ra_hm_dec in n19_ra_hm_dec else "-"
        # Formatting the LaTeX table row and printing it
        print(f"\t{ra_str} & {dec_str} & {row[Col.QSO_Z]:.3f} & {row[Col.Z]:.3f} & {rel_str} & {row[Col.LOG_N_HI]} & {row[Col.F_LEAK]:.2f} & {av_str} & {ref_str}"+" \\\\")

    # Add separator between confirmed and unsure candidates
    print("\t\\midrule")
    print("\t\\multicolumn{9}{c}{\\emph{Additional systems classified as unsure}} \\\\")
    print("\t\\midrule")

    # Looping over the unsure table rows and printing the relevant information in LaTeX format
    for _, row in unsu.iterrows():
        # Formatting the RA and Dec values
        ra_h, ra_m, ra_s = Angle(row[Col.RA], unit="deg").hms
        dec_d, dec_m, dec_s = Angle(row[Col.DEC], unit="deg").dms
        ra_str = f"{int(ra_h):02d}:{int(ra_m):02d}:{abs(ra_s):05.2f}"
        sign = "+" if row[Col.DEC] >= 0 else "-"
        dec_str = f"{sign}{int(abs(dec_d)):02d}:{int(abs(dec_m)):02d}:{abs(dec_s):05.2f}"
        # Formatting the relative speed values
        rel_str = f"{'+' if row[Col.REL_SPEED] >= 0 else '-'}{round(abs(row[Col.REL_SPEED]) / 10) * 10:.0f}"
        # Formatting the A_V values
        av_str = f"{row[Col.AV_FIT]:.2f}" if not np.isnan(row[Col.AV_FIT]) else "N/A"
        # Formatting the reference
        ra_hm_dec = (f"{int(ra_h):02d}", f"{int(ra_m):02d}", f"{int(dec_d):02d}")
        ref_str = "\\cite{Noterdaeme2019}" if ra_hm_dec in n19_ra_hm_dec else "-"
        # Formatting the LaTeX table row and printing it
        print(f"\t{ra_str} & {dec_str} & {row[Col.QSO_Z]:.3f} & {row[Col.Z]:.3f} & {rel_str} & {row[Col.LOG_N_HI]} & {row[Col.F_LEAK]:.2f} & {av_str} & {ref_str}"+" \\\\")
    
    # Returning to the calling function
    return
