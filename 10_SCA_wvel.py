'''
SCARIBOS VERTICAL VELOCITY (SCA_10_*), from the 06 cache.
Variable used: 'w' = TRUE vertical velocity (m/s), converted to m/day for
readability (upwelling of a few m/day is significant). NOT 'omega' (grid flux).
  - grid figure: rows = depth bands (full-depth average, 0-10, 10-50, 50-100,
    100-200 m), columns = the three periods; each panel = PERIOD-MEAN w.
    Near-surface w is small and noisy by nature; the physically meaningful
    upwelling/downwelling signal usually lives in the 10-200 m bands along the
    coasts and in the island wake - that is why the bands are arranged this way.
  - animation per period: DAILY-mean w in config.W_ANIM_BAND.
'''
#%% imports
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import cmocean
import config as cf
import tools as tl

BANDS = ['full'] + cf.W_BANDS
SEC2DAY = 86400.0

#%% grid figure: rows = bands, cols = periods (period means)
caches = {p: np.load(cf.CACHE / f'SCA_period_{cf.tag(p)}.npz', allow_pickle=True)
          for p in cf.PERIODS}
z0 = caches[cf.PERIODS[0]]
if not bool(z0['has_w']):
    raise SystemExit("no 'w' in the files - vertical velocity analysis not possible")
lon, lat, h, s_rho = z0['lon'], z0['lat'], z0['h'], z0['s_rho']
z3d = h[None] * s_rho[:, None, None]
ss = slice(None, None, cf.SUB)

fig, axes = plt.subplots(len(BANDS), len(cf.PERIODS),
                         figsize=(4.6*len(cf.PERIODS), 3.4*len(BANDS)),
                         sharex=True, sharey=True, squeeze=False)
vlim = None
for col, p in enumerate(cf.PERIODS):
    z = caches[p]
    for row, b in enumerate(BANDS):
        wb = tl.band_mean(z['w'], z3d, h, b) * SEC2DAY
        if vlim is None:
            vlim = np.nanpercentile(np.abs(wb), 98)
        ax = axes[row, col]
        pm = ax.pcolormesh(lon, lat, wb, cmap=cmocean.cm.balance,
                           vmin=-vlim, vmax=vlim, shading='auto')
        ax.contour(lon, lat, h, levels=[150, 1000], colors='0.4', linewidths=0.3)
        tl.land_overlay(ax, 'SCA')
        ax.set_xlim(cf.ISLAND_BOX[:2]); ax.set_ylim(cf.ISLAND_BOX[2:])
        if row == 0:
            ax.set_title(f'TIME-MEAN {p[0]} to {p[1]}', fontsize=9)
        if col == 0:
            ax.set_ylabel('full-depth avg' if b == 'full' else f'{b[0]}-{b[1]} m',
                          fontsize=9)
plt.colorbar(pm, ax=axes, label='vertical velocity w [m/day] (+ = upwelling)',
             shrink=0.6)
fig.suptitle('SCARIBOS vertical velocity: period means per depth band')
tl.caption(fig, 'Red = water moving UP (upwelling), blue = down. Each panel is the '
                'time average over the period, averaged over the depth band on the '
                'left. Coherent red/blue patches along the coast and behind the '
                'island (wake) mark where deep water is lifted towards the surface.')
tl.save(fig, 'SCA_10_wvel_bands_x_periods'); plt.show()

#%% animation per period: daily-mean w in W_ANIM_BAND
band_labels = [str(b) for b in BANDS]
jb = band_labels.index(str(cf.W_ANIM_BAND))
for p in cf.PERIODS:
    z = caches[p]
    dw = z['daily_w'][:, jb] * SEC2DAY
    days = [str(d) for d in z['daily_dates']]
    fig, ax = plt.subplots(figsize=(9, 6.5))
    pm = ax.pcolormesh(lon[ss, ss], lat[ss, ss], dw[0], cmap=cmocean.cm.balance,
                       vmin=-vlim*2, vmax=vlim*2, shading='auto')
    ax.contour(lon, lat, h, levels=[150, 1000], colors='0.4', linewidths=0.3)
    tl.land_overlay(ax, 'SCA')
    ax.set_xlim(cf.ISLAND_BOX[:2]); ax.set_ylim(cf.ISLAND_BOX[2:])
    plt.colorbar(pm, ax=ax, label='w [m/day] (+ = up)')
    title = ax.set_title('')

    def upd(i):
        pm.set_array(dw[i].ravel())
        title.set_text(f'SCARIBOS vertical velocity, {cf.W_ANIM_BAND[0]}-'
                       f'{cf.W_ANIM_BAND[1]} m band\nDAILY MEAN {days[i]} '
                       f'({i+1}/{len(days)})')
        return pm, title

    upd(0)
    tl.save_anim(FuncAnimation(fig, upd, frames=len(days), blit=False),
                 f'SCA_10_wvel_{cf.W_ANIM_BAND[0]}-{cf.W_ANIM_BAND[1]}m_{cf.tag(p)}',
                 fps=3)
    plt.close(fig)
print('Done.')

# %%
