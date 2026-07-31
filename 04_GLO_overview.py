'''
GLORYS overview (GLO_04_*): daily-mean surface current grid over the whole
window, and a side-by-side animation surface | ~200 m (same clock, 6-hourly).
Every panel title states the averaging (daily mean / snapshot time).
'''
#%% imports
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import cmocean
import config as cf
import tools as tl

QS = 2
dsg = xr.open_dataset(cf.GLORYS_3D)
glon = dsg['longitude'].values; glat = dsg['latitude'].values
u0 = dsg['uo'].isel(depth=0); v0 = dsg['vo'].isel(depth=0)
GLAND = tl.glo_land(dsg)     # GLORYS land = NaN mask (its mask_rho equivalent)

#%% daily-mean surface grid
du = u0.resample(time='1D').mean(); dv = v0.resample(time='1D').mean()
nd = du.sizes['time']; nc = 5; nr = int(np.ceil(nd / nc))
fig, axes = plt.subplots(nr, nc, figsize=(3.3*nc, 2.5*nr), sharex=True, sharey=True)
axes = np.atleast_2d(axes)
for i in range(nr*nc):
    ax = axes[i // nc, i % nc]
    if i >= nd: ax.set_axis_off(); continue
    uu = du.isel(time=i).values; vv = dv.isel(time=i).values
    pm = ax.pcolormesh(glon, glat, np.hypot(uu, vv), cmap=cmocean.cm.ice_r, vmin=0, vmax=1)
    ax.quiver(glon[::QS+1], glat[::QS+1], uu[::QS+1, ::QS+1], vv[::QS+1, ::QS+1],
              scale=15, width=0.004)
    tl.land_overlay(ax, 'GLO', GLAND)
    for a1, o1, a2, o2 in cf.GLO_SECTIONS.values():
        ax.plot([o1, o2], [a1, a2], 'r-', lw=0.8, zorder=6)
    ax.set_title(f'daily mean {str(du.time.values[i])[:10]}', fontsize=8)
fig.suptitle('GLORYS daily-mean SURFACE currents (red = GLO sections)')
cax = fig.add_axes([0.92, 0.15, 0.013, 0.7]); plt.colorbar(pm, cax=cax, label='speed [m/s]')
tl.save(fig, 'GLO_04_daily_surface_grid'); plt.show()

#%% side-by-side animation: surface | ~200 m
us = u0.values; vs = v0.values
udd = dsg['uo'].sel(depth=200, method='nearest'); dact = float(udd.depth)
ud = udd.values; vd = dsg['vo'].sel(depth=200, method='nearest').values
tlab = [str(t)[:16].replace('T', ' ') for t in dsg.time.values]
nt = len(tlab)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), sharex=True, sharey=True)
pm1 = ax1.pcolormesh(glon, glat, np.hypot(us[0], vs[0]), cmap=cmocean.cm.ice_r, vmin=0, vmax=1)
q1 = ax1.quiver(glon[::QS], glat[::QS], us[0, ::QS, ::QS], vs[0, ::QS, ::QS], scale=12, width=0.004)
ax1.set_title('surface'); plt.colorbar(pm1, ax=ax1, label='speed [m/s]')
pm2 = ax2.pcolormesh(glon, glat, np.hypot(ud[0], vd[0]), cmap=cmocean.cm.ice_r, vmin=0, vmax=0.5)
q2 = ax2.quiver(glon[::QS], glat[::QS], ud[0, ::QS, ::QS], vd[0, ::QS, ::QS], scale=6, width=0.004)
ax2.set_title(f'{dact:.0f} m'); plt.colorbar(pm2, ax=ax2, label='speed [m/s]')
for ax in (ax1, ax2):
    tl.land_overlay(ax, 'GLO', GLAND)
    for a1, o1, a2, o2 in cf.GLO_SECTIONS.values():
        ax.plot([o1, o2], [a1, a2], 'r-', lw=1, zorder=6)
sup = fig.suptitle('')

def upd(i):
    pm1.set_array(np.hypot(us[i], vs[i]).ravel()); q1.set_UVC(us[i, ::QS, ::QS], vs[i, ::QS, ::QS])
    pm2.set_array(np.hypot(ud[i], vd[i]).ravel()); q2.set_UVC(ud[i, ::QS, ::QS], vd[i, ::QS, ::QS])
    sup.set_text(f'GLORYS currents, SNAPSHOT at {tlab[i]} (6-hourly; red = GLO sections)')
    return pm1, q1, pm2, q2, sup

upd(0)
tl.save_anim(FuncAnimation(fig, upd, frames=nt, blit=False),
             f'GLO_04_surface_vs_{dact:.0f}m')
plt.close(fig)
print('Done.')

# %%
