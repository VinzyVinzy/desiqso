"""
This module contains multiple elements linked to the results of the cross-correlation analysis.

Currently, it contains:
- `CONF_ZABS_LOGNHI`: a list of tuples containing, for each of the confirmed system: its DESI spectrum filename, its best-fit absorption redshift (manually corrected for some of them), the manually fitted log(N_HI) of the DLA, and some coments on individuals systems.
"""

# List precurssor of (Col.FILENAME, Col.Z, Col.LOG_N_HI) -- Manually fitted
CONF_ZABS_LOGNHI = [
    # List of confirmed systems
    ('desi_J010929.82+053407.56.fits', 3.59173, 20.5), # => Leaking Ly-a
    ('desi_J013644.02+044039.11.fits', 2.77953, 20.8), # => N+19 (3A)
    ('desi_J021026.29+293525.17.fits', 2.91897, 21.1), 
    ('desi_J021602.33+041357.30.fits', 2.66163, 20.6), # => Leaking Ly-a / N+19 (3A)
    ('desi_J024147.23+064454.18.fits', 2.94408, 20.8), 
    ('desi_J033635.84-011058.27.fits', 3.03679, 21.4), 
    ('desi_J034600.17-053409.47.fits', 2.97276, 21.5),
#        ('desi_J044017.36-080458.64.fits', 2.62710, 20.9), => Intervening DLA => note needed
    ('desi_J074811.69+404453.10.fits', 2.78464, 20.0), # => multiple components => note needed (?)
    ('desi_J075355.62+290205.64.fits', 2.91487, 20.9), # => Leaking Ly-a
    ('desi_J075901.28+284703.43.fits', 2.82168, 21.3), # N+19 (3A)
    ('desi_J082126.14+362606.11.fits', 2.59672, 21.3), # N+19 (3A)
#        ('desi_J084312.72+022117.36.fits', 2.89018, 20.6), => Intervening DLA => note needed
    ('desi_J093045.09+014846.65.fits', 2.96906, 21.4), # => Leaking Ly-a
    ('desi_J093644.83-025333.22.fits', 2.60876, 20.6), 
    ('desi_J103446.47-063542.34.fits', 2.70003, 20.5), # => Leaking Ly-a
    ('desi_J103725.04-032631.11.fits', 3.18860, 21.5), # => Leaking Ly-a??
    ('desi_J103759.51+075935.93.fits', 2.88313, 20.8), # => Leaking Ly-a (to be checked)
    ('desi_J105822.94-011543.56.fits', 3.04445, 22.1), 
    ('desi_J110741.92+055016.24.fits', 2.69870, 21.2), # => Leaking Ly-a??
    ('desi_J111036.03+021756.98.fits', 3.29892, 21.1),
    ('desi_J114717.97+240032.89.fits', 2.69545, 21.1),
    ('desi_J120306.25-052730.05.fits', 2.92148, 20.8), 
    ('desi_J122539.38+342707.18.fits', 2.67833, 21.3), 
    ('desi_J123844.63+052146.57.fits', 2.73822, 21.5), # => Leaking Ly-a??
    ('desi_J124827.04-035529.04.fits', 2.72871, 21.3), # => Leaking Ly-a??
    ('desi_J125811.22+030159.83.fits', 2.74688, 21.5), # => Leaking Ly-a
    ('desi_J131001.96-030718.31.fits', 2.82689, 21.5),
    ('desi_J131119.53+072627.49.fits', 2.76676, 21.8),
    ('desi_J131323.17+314644.99.fits', 3.50200, 21.5), # => Leaking Ly-a
    ('desi_J131717.32+010913.66.fits', 2.65795, 20.0), # (to be checked)
    ('desi_J133111.41+020608.99.fits', 2.92212, 21.3), # => Leaking Ly-a / N+19 (3A)
    ('desi_J140435.74+054342.38.fits', 2.87738, 20.9), # => Leaking Ly-a
    ('desi_J141118.15+021512.00.fits', 2.96995, 20.0), # N+19 (0A)
    ('desi_J142829.08-031106.82.fits', 3.04950, 21.1),
    ('desi_J145525.86+063351.84.fits', 2.83909, 21.7), # => Leaking Ly-a
    ('desi_J150331.59+353211.37.fits', 2.71773, 21.4), # => Leaking Ly-a??
    ('desi_J150450.99+302245.26.fits', 2.78185, 21.7), # => Leaking Ly-a?? / N+19 (3A)
#        ('desi_J151936.84+295820.04.fits', 2.82140, 20.0), => Intervening DLA => note needed
    ('desi_J152202.55+100749.89.fits', 2.83032, 21.2),
    ('desi_J154620.43+424451.60.fits', 3.32372, 21.1), # => Leaking Ly-a?? / N+19 (3A)
    ('desi_J154652.79+064117.82.fits', 2.86809, 21.1), # => TF??
    ('desi_J160638.53+333432.97.fits', 3.08450, 20.7), # N+19 (3A)
    ('desi_J161148.69+095337.05.fits', 2.61964, 21.3),
    ('desi_J162850.94+434629.87.fits', 2.59501, 21.3),
    ('desi_J170355.42+331111.57.fits', 2.73436, 20.8), # => Leaking Ly-a
    ('desi_J170615.68+375613.74.fits', 2.83143, 21.6), # => Leaking Ly-a / N+19 (3A)
    ('desi_J171919.07+172735.45.fits', 2.79851, 21.2), # => Leaking Ly-a??
    ('desi_J184522.91+531002.58.fits', 2.84220, 20.9),
    ('desi_J224652.40-103902.22.fits', 2.73494, 21.0), # => Leaking Ly-a
    ('desi_J225338.21+054807.14.fits', 2.64136, 21.0), # => Leaking Ly-a??
    ('desi_J232506.61+153929.39.fits', 2.61510, 21.7),

    # List of unsure systems
    ('desi_J075749.30+164748.80.fits', 2.86501, 21.5),
    ('desi_J082020.88+340505.65.fits', 2.97194, 19.8),
    ('desi_J083543.95+053450.69.fits', 3.17833, 19.7),
    ('desi_J101509.53+114829.27.fits', 3.27625, 21.0),
    ('desi_J102728.36+001931.53.fits', 3.21721, 19.9),
    ('desi_J110526.40-075401.50.fits', 2.98400, 20.9),
    ('desi_J114430.80+250036.98.fits', 2.68797, 20.7),
    ('desi_J125332.58+351205.33.fits', 2.71322, 21.2),
    ('desi_J140205.90+053549.64.fits', 2.65617, 20.8),
    ('desi_J142141.26+524551.52.fits', 2.65223, 21.7),
    ('desi_J151651.22+070018.18.fits', 2.84950, 19.8),
    ('desi_J160857.37+493346.67.fits', 3.39577, 20.8),
    ('desi_J165615.05+174906.85.fits', 2.90921, 20.9),
    ('desi_J170752.55+121120.65.fits', 2.71294, 20.8),
    ('desi_J172544.82+151442.23.fits', 2.87170, 21.3),
    ('desi_J173117.65+144547.58.fits', 2.76514, 20.7),
    ('desi_J180139.25+531918.03.fits', 3.05961, 21.8),
    ('desi_J233216.96+155049.96.fits', 2.76418, 20.9),
    ('desi_J235238.82+015033.85.fits', 2.92297, 21.2),
    ]
