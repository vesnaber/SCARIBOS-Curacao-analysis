'''
Config for SCARIBOS_analysis_organized. ONE place for paths, sections, periods.
Folders cache/, plots/, animations/ are auto-created on import.
Filename convention: plots/GLO_02_... = made by script 02 from GLORYS,
plots/SCA_07_... = script 07 from SCARIBOS, plots/MATCH_01_... = period matching.
Note on files starting with a dot (.DS_Store, ._xxx): macOS metadata written on
external drives - harmless, not ours, safe to delete; all scripts here ignore them.
'''
#%%
from pathlib import Path

BASE = Path(__file__).resolve().parent
SCARIBOS_DIR = Path('../SCARIBOS_CROCO')   # <- EDIT: croco_avg harddrive folder
GLORYS_3D    = BASE.parent / 'SCARIBOS_analysis' / 'GLORYS' / 'cmems_mod_glo_phy-cur_anfc_0.083deg_PT6H-i_1783696233630.nc'   # <- EDIT if you move it

CACHE = BASE / 'cache';  PLOTS = BASE / 'plots';  ANIM = BASE / 'animations'
for p in (CACHE, PLOTS, ANIM):
    p.mkdir(parents=True, exist_ok=True)

# ---- cross-sections (LAT1, LON1, LAT2, LON2), OFFSHORE -> ONSHORE
GLO_SECTIONS = {
    'GLO01west': (11.991490, -69.828478, 12.240481, -69.113705),
    'GLO03east': (11.447673, -69.021563, 12.045889, -68.829620),
}
SCA_SECTIONS = {
    'SCA01west': (12.252297, -69.450234, 12.342993, -69.158669),
    'SCA02mid':  (11.917381, -69.280891, 12.187327, -69.032326),
    'SCA03east': (11.772223, -68.907356, 12.038286, -68.811226),
}
CKC_SECTION = {'SCA04ckc': (11.994632, -68.649864, 12.041644, -68.741188)}

# ---- SCARIBOS periods of interest (3): run 01_find_periods.py, then EDIT these
PERIODS = [
    ('2021-07-31', '2021-08-14'),   # nRMSE = 0.250
    ('2020-07-11', '2020-07-25'),   # nRMSE = 0.321
    ('2021-07-16', '2021-07-30'),   # nRMSE = 0.398
]

# ---- analysis knobs
DIST_OFFSETS  = [10, 20]          # km from the coast for hovmollers/spectra
                                     # (plus "closest to coast" automatically)
SPEC_DEPTHS   = [0, 100, 200, 300, 600, 800]   # m, spectra lines (plus depth-avg)
STRIDE_HOURS  = 3                    # SCARIBOS section sampling
GLO_HOV_QUANTITY = 'normal'          # 'normal' or 'speed'
SCA_HOV_QUANTITY = 'speed'
W_BANDS       = [(0, 10), (10, 50), (50, 100), (100, 200)]   # vertical-velocity bands
W_ANIM_BAND   = (50, 100)            # band used for the w animation
DAILY_DEPTHS  = [0, 100, 200]        # SCARIBOS daily current fields (native grid)
ISOBATHS      = [100, 200, 500]      # cross-isobath transport contours
ISLAND_BOX    = (-69.55, -68.55, 11.75, 12.55)   # around Curacao  GUESSING!!
CUW_SHP       = Path('../cuw_adm0/CUW_adm0.shp')  # Curacao shapefile (indication only)
CURACAO_CENTER = (12.18, -68.97)     # (lat, lon) island centre  GUESSING!!
ISO_RADIUS_KM = 55.0                 # only isobath segments within this radius of
                                     # the island count (excludes Venezuela shelf)
HOURLY_FPS    = 12                   # fps for the 1-hourly surface animations (14)
ZOOM_MARGIN   = 0.10                 # deg margin around SCA03east for the zoom anim
INTRA_STRIDE  = 6                    # snapshots/day for daily means
SUB           = 1                    # native grid subsampling
TIME_ORIGIN   = 'ignored'            # times come from filenames now

def tag(period):
    return f'{period[0]}_to_{period[1]}'

# %%
