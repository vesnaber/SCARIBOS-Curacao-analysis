'''
SCARIBOS overview per period (SCA_08_*), from the 06 cache (fast):
  - grid of DAILY-mean surface currents over the period (native grid)
  - side-by-side animation: surface | 200 m (daily means, same clock)
'''
#%% imports
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import cmocean
import config as cf
import tools as tl

QS = 12 * cf.SUB

for period in cf.PERIODS:
    z = np.load(cf.CACHE / f'SCA_period_{cf.tag(period)}.npz', allow_pickle=True)
    lon, lat, h = z['lon'], z['lat'], z['h']
    ss = slice(None, None, cf.SUB)
    lon_c, lat_c = lon[ss, ss], lat[ss, ss]
    dd = list(z['daily_depths'])
    j0, j2 = dd.index(0), dd.index(200)
    du, dv = z['daily_u'], z['daily_v']
    days = [str(d) for d in z['daily_dates']]
    nd = len(days)

    #%% daily surface grid
    nc = 5; nr = int(np.ceil(nd / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(3.3*nc, 2.6*nr), sharex=True, sharey=True)
    axes = np.atleast_2d(axes)
    for i in range(nr*nc):
        ax = axes[i // nc, i % nc]
        if i >= nd: ax.set_axis_off(); continue
        spd = np.hypot(du[i, j0], dv[i, j0])
        pm = ax.pcolormesh(lon_c, lat_c, spd, cmap=cmocean.cm.ice_r, vmin=0, vmax=1)
        ax.quiver(lon_c[::QS, ::QS], lat_c[::QS, ::QS],
                  du[i, j0, ::QS, ::QS], dv[i, j0, ::QS, ::QS], scale=14, width=0.004)
        tl.land_overlay(ax, 'SCA')
        for a1, o1, a2, o2 in {**cf.SCA_SECTIONS, **cf.CKC_SECTION}.values():
            ax.plot([o1, o2], [a1, a2], 'r-', lw=0.7, zorder=6)
        ax.set_xlim(cf.ISLAND_BOX[:2]); ax.set_ylim(cf.ISLAND_BOX[2:])
        ax.set_title(f'daily mean {days[i]}', fontsize=8)
    fig.suptitle(f'SCARIBOS daily-mean SURFACE currents, {period[0]} to {period[1]} '
                 f'(red = SCA sections)')
    cax = fig.add_axes([0.92, 0.15, 0.013, 0.7])
    plt.colorbar(pm, cax=cax, label='speed [m/s]')
    tl.save(fig, f'SCA_08_daily_surface_grid_{cf.tag(period)}'); plt.show()

    #%% side-by-side animation surface | 200 m (daily means)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), sharex=True, sharey=True)
    pm1 = ax1.pcolormesh(lon_c, lat_c, np.hypot(du[0, j0], dv[0, j0]),
                         cmap=cmocean.cm.ice_r, vmin=0, vmax=1)
    q1 = ax1.quiver(lon_c[::QS, ::QS], lat_c[::QS, ::QS],
                    du[0, j0, ::QS, ::QS], dv[0, j0, ::QS, ::QS], scale=12, width=0.004)
    ax1.set_title('surface'); plt.colorbar(pm1, ax=ax1, label='speed [m/s]')
    pm2 = ax2.pcolormesh(lon_c, lat_c, np.hypot(du[0, j2], dv[0, j2]),
                         cmap=cmocean.cm.ice_r, vmin=0, vmax=0.5)
    q2 = ax2.quiver(lon_c[::QS, ::QS], lat_c[::QS, ::QS],
                    du[0, j2, ::QS, ::QS], dv[0, j2, ::QS, ::QS], scale=6, width=0.004)
    ax2.set_title('200 m'); plt.colorbar(pm2, ax=ax2, label='speed [m/s]')
    for ax in (ax1, ax2):
        tl.land_overlay(ax, 'SCA')
        for a1, o1, a2, o2 in {**cf.SCA_SECTIONS, **cf.CKC_SECTION}.values():
            ax.plot([o1, o2], [a1, a2], 'r-', lw=1, zorder=6)
        ax.set_xlim(cf.ISLAND_BOX[:2]); ax.set_ylim(cf.ISLAND_BOX[2:])
    sup = fig.suptitle('')

    def upd(i):
        pm1.set_array(np.hypot(du[i, j0], dv[i, j0]).ravel())
        q1.set_UVC(du[i, j0, ::QS, ::QS], dv[i, j0, ::QS, ::QS])
        pm2.set_array(np.hypot(du[i, j2], dv[i, j2]).ravel())
        q2.set_UVC(du[i, j2, ::QS, ::QS], dv[i, j2, ::QS, ::QS])
        sup.set_text(f'SCARIBOS currents, DAILY MEAN {days[i]} ({i+1}/{nd})')
        return pm1, q1, pm2, q2, sup

    upd(0)
    tl.save_anim(FuncAnimation(fig, upd, frames=nd, blit=False),
                 f'SCA_08_surface_vs_200m_{cf.tag(period)}', fps=3)
    plt.close(fig)
print('Done.')

# %%
