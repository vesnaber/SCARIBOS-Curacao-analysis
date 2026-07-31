'''
GLORYS hovmoller columns per cross-section (GLO_02_*).
For each GLO section (offshore -> onshore): ONE figure, one column of
depth-vs-time hovmollers of the currents. Top row = averaged across the whole
section; rows below = at fixed distances from the coast (closest, 5, 10, 20 km).
Quantity: config.GLO_HOV_QUANTITY ('normal' = flow across the line, signed;
'speed' = magnitude). A small inset map shows where the line is.
'''
#%% imports
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import config as cf
import tools as tl

QUANT = cf.GLO_HOV_QUANTITY
VLIM = 0.5

#%% load GLORYS, loop sections
dsg = xr.open_dataset(cf.GLORYS_3D)
tlab = [str(t)[:16].replace('T', ' ') for t in dsg.time.values]
zdep = -dsg['depth'].values
for nm, line in cf.GLO_SECTIONS.items():
    a1, o1, a2, o2 = line
    lons, lats, dist, e_n = tl.section_line((a1, o1), (a2, o2), 120)
    plon = xr.DataArray(lons, dims='d'); plat = xr.DataArray(lats, dims='d')
    u = dsg['uo'].interp(longitude=plon, latitude=plat).values   # (t, z, d)
    v = dsg['vo'].interp(longitude=plon, latitude=plat).values
    if QUANT == 'normal':
        vals = u * e_n[0] + v * e_n[1]; signed = True
        qlab = 'normal velocity [m/s] (+ = left of offshore->coast)'
    else:
        vals = np.hypot(u, v); signed = False; qlab = 'speed [m/s]'
    valid_along = np.isfinite(vals[0, 0])
    locs = tl.coast_locations(dist, valid_along)
    rows = [('AVERAGE across the whole section', zdep, np.nanmean(vals, axis=2))]
    rows += [(lab, zdep, vals[:, :, i]) for lab, i in locs]
    tl.hov_column(rows, tlab, qlab, VLIM,
                  f'GLORYS {nm}: {QUANT} hovmollers (6-hourly), {tlab[0]} to {tlab[-1]}',
                  f'GLO_02_hovmoller_{nm}', inset_line=line,
                  all_lines=cf.GLO_SECTIONS, signed=signed)
    plt.show()
print('Done.')

# %%
