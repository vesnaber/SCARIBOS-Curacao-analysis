'''
GLORYS cross-section animation (GLO_05_*): the two GLO sections SIDE BY SIDE,
normal velocity vs distance and depth, one frame per 6-hourly snapshot,
same clock. Titles state the snapshot time. Inset map shows both lines.
'''
#%% imports
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import cmocean
import config as cf
import tools as tl

VLIM = 0.8
dsg = xr.open_dataset(cf.GLORYS_3D)
zdep = -dsg['depth'].values
tlab = [str(t)[:16].replace('T', ' ') for t in dsg.time.values]
nt = len(tlab)

#%% precompute both sections
data = {}
for nm, line in cf.GLO_SECTIONS.items():
    a1, o1, a2, o2 = line
    lons, lats, dist, e_n = tl.section_line((a1, o1), (a2, o2), 120)
    plon = xr.DataArray(lons, dims='d'); plat = xr.DataArray(lats, dims='d')
    u = dsg['uo'].interp(longitude=plon, latitude=plat).values
    v = dsg['vo'].interp(longitude=plon, latitude=plat).values
    un = u * e_n[0] + v * e_n[1]
    fin = np.isfinite(un[0])
    bottom = np.where(fin.any(0), zdep[np.maximum(fin.sum(0) - 1, 0)], 0.0)
    data[nm] = dict(un=un, dist=dist, bottom=bottom)

#%% animate side by side
fig, axes = plt.subplots(1, len(data), figsize=(7*len(data), 5.2), sharey=True)
pms = {}
for ax, (nm, d) in zip(np.atleast_1d(axes), data.items()):
    X = np.tile(d['dist'], (zdep.size, 1)); Z = np.tile(zdep[:, None], (1, d['dist'].size))
    pms[nm] = ax.pcolormesh(X, Z, d['un'][0], cmap=cmocean.cm.balance,
                            vmin=-VLIM, vmax=VLIM, shading='auto', rasterized=True)
    ymin = 1.05 * d['bottom'].min()
    ax.fill_between(d['dist'], d['bottom'], ymin, color='grey', alpha=0.6, zorder=3)
    ax.set_ylim([ymin, 0]); ax.set_xlim([d['dist'][0], d['dist'][-1]])
    ax.set_xlabel('distance offshore -> coast [km]')
    ax.set_title(nm, fontsize=10)
np.atleast_1d(axes)[0].set_ylabel('depth [m]')
plt.colorbar(pms[nm], ax=axes, label='normal velocity [m/s] (+ = left of offshore->coast)',
             shrink=0.85)
sup = fig.suptitle('')
tl.add_inset(fig, list(cf.GLO_SECTIONS.values()), cf.GLO_SECTIONS,
             anchor='nw', width=0.10)

def upd(i):
    for nm in data:
        pms[nm].set_array(data[nm]['un'][i].ravel())
    sup.set_text(f'GLORYS cross-sections, SNAPSHOT at {tlab[i]} ({i+1}/{nt}, 6-hourly)')
    return tuple(pms.values()) + (sup,)

upd(0)
tl.save_anim(FuncAnimation(fig, upd, frames=nt, blit=False), 'GLO_05_sections_sidebyside')
plt.close(fig)
print('Done.')

# %%
