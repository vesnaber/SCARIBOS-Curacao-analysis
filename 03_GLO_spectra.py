'''
GLORYS spectral analysis per cross-section (GLO_03_*).
For each GLO section: ONE figure, one subplot per location along the line
(closest to coast, 5, 10, 20 km offshore, top to bottom). Each subplot: PSD of
the current speed time series, one line per level: depth-average, surface,
100, 200, 300, 600, 800 m. Tidal (M2/S2/K1/O1, dashed) and local inertial
(red dotted) frequencies are marked.
NOTE: GLORYS here is 6-hourly over ~2 weeks -> Nyquist 2 cpd, so M2 (1.93 cpd)
is only marginally resolved; treat semidiurnal peaks with caution.
'''
#%% imports
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import config as cf
import tools as tl

#%% load, loop sections
dsg = xr.open_dataset(cf.GLORYS_3D)
zdep = dsg['depth'].values         # positive down
t0s, t1s = str(dsg.time.values[0])[:10], str(dsg.time.values[-1])[:10]
for nm, line in cf.GLO_SECTIONS.items():
    a1, o1, a2, o2 = line
    lons, lats, dist, e_n = tl.section_line((a1, o1), (a2, o2), 120)
    plon = xr.DataArray(lons, dims='d'); plat = xr.DataArray(lats, dims='d')
    u = dsg['uo'].interp(longitude=plon, latitude=plat).values
    v = dsg['vo'].interp(longitude=plon, latitude=plat).values
    spd = np.hypot(u, v)                               # (t, z, d)
    valid_along = np.isfinite(spd[0, 0])
    locs = tl.coast_locations(dist, valid_along)
    loc_rows = []
    for lab, i in locs:
        series = {'depth avg': np.nanmean(spd[:, :, i], axis=1)}
        for dtar in cf.SPEC_DEPTHS:
            k = int(np.argmin(np.abs(zdep - dtar)))
            s = spd[:, k, i]
            if np.isfinite(s).sum() > 16:
                series[f'{zdep[k]:.0f} m'] = s
        loc_rows.append((lab, series))
    tl.spectra_column(loc_rows, fs_cpd=4.0, mean_lat=np.mean(lats),
                      suptitle=f'GLORYS {nm}: speed spectra per location, '
                               f'6-hourly {t0s} to {t1s}',
                      savename=f'GLO_03_spectra_{nm}',
                      inset_line=line, all_lines=cf.GLO_SECTIONS)
    plt.show()
print('Done.')

# %%
