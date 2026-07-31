'''
SCARIBOS HOURLY surface-current animations (SCA_14_*), per period:
  (a) the whole island (ISLAND_BOX)
  (b) zoomed to the SCA03east area
Every hour of the period is a frame (SNAPSHOT, not daily mean). The hourly
surface fields are read once per period, CROPPED to the island box and cached
(cache/SCA_hourlysurf_*.npz) -> reruns and re-styling are instant.
Land is sandy (mask_rho) with the Curacao shapefile on top.
'''
#%% imports
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import cmocean
import config as cf
import tools as tl
import section_tools as st

MARGIN = 0.08          # crop margin around ISLAND_BOX (deg)
VMAX = 1.0

g = tl.sca_grid()
lon1d = g['lon'][0, :]; lat1d = g['lat'][:, 0]
i0 = int(np.searchsorted(lon1d, cf.ISLAND_BOX[0] - MARGIN))
i1 = int(np.searchsorted(lon1d, cf.ISLAND_BOX[1] + MARGIN))
j0 = int(np.searchsorted(lat1d, cf.ISLAND_BOX[2] - MARGIN))
j1 = int(np.searchsorted(lat1d, cf.ISLAND_BOX[3] + MARGIN))
lon_c = g['lon'][j0:j1, i0:i1]; lat_c = g['lat'][j0:j1, i0:i1]

# zoom box around SCA03east
a1, o1, a2, o2 = cf.SCA_SECTIONS['SCA03east']
ZOOM = (min(o1, o2) - cf.ZOOM_MARGIN, max(o1, o2) + cf.ZOOM_MARGIN,
        min(a1, a2) - cf.ZOOM_MARGIN, max(a1, a2) + cf.ZOOM_MARGIN)

#%% build / load hourly surface cache per period
def hourly_surface(period):
    cache = cf.CACHE / f'SCA_hourlysurf_{cf.tag(period)}.npz'
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        print(f'{cache.name}: loaded from cache')
        return z['u'], z['v'], list(z['labels'])
    d0 = np.datetime64(period[0]); d1 = np.datetime64(period[1])
    U, V, labels = [], [], []
    for m in st.months_between(*period):
        f = str(cf.SCARIBOS_DIR / f'croco_avg_{m}.nc')
        if not os.path.exists(f):
            print(f'WARNING missing {f}'); continue
        ds = st.open_scaribos(f)
        tt = st.file_times(f, None, n_steps=ds.sizes['time'])
        sel = np.where((tt >= d0) & (tt < d1 + np.timedelta64(1, 'D')))[0]
        print(f'{m}: {sel.size} hourly steps')
        for c, it in enumerate(sel):
            u = ds.u.isel(time=int(it), s_rho=-1).values
            v = ds.v.isel(time=int(it), s_rho=-1).values
            u_r = 0.5 * (u[:, :-1] + u[:, 1:])[1:-1, :]
            v_r = 0.5 * (v[:-1, :] + v[1:, :])[:, 1:-1]
            U.append(u_r[j0:j1, i0:i1].astype(np.float32))
            V.append(v_r[j0:j1, i0:i1].astype(np.float32))
            labels.append(str(tt[it])[:16].replace('T', ' '))
            if c % 48 == 0:
                print(f'  {c+1}/{sel.size}', flush=True)
        ds.close()
    U = np.stack(U); V = np.stack(V)
    np.savez_compressed(cache, u=U, v=V, labels=np.array(labels))
    print(f'saved {cache.name}')
    return U, V, labels

#%% animations
def animate(U, V, labels, box, qs, name, ptag):
    spd = np.hypot(U, V)
    fig, ax = plt.subplots(figsize=(9.5, 9.5 * (box[3] - box[2]) /
                                    ((box[1] - box[0]) * 0.976)))
    pm = ax.pcolormesh(lon_c, lat_c, spd[0], cmap=cmocean.cm.ice_r, vmin=0, vmax=VMAX)
    q = ax.quiver(lon_c[::qs, ::qs], lat_c[::qs, ::qs],
                  U[0, ::qs, ::qs], V[0, ::qs, ::qs], scale=14, width=0.0035)
    # tl.land_overlay(ax, 'SCA')
    for nm2, (b1, p1, b2, p2) in {**cf.SCA_SECTIONS, **cf.CKC_SECTION}.items():
        ax.plot([p1, p2], [b1, b2], 'r-', lw=1)
    ax.set_xlim(box[:2]); ax.set_ylim(box[2:])
    ax.set_aspect(1 / np.cos(np.deg2rad(0.5 * (box[2] + box[3]))))
    plt.colorbar(pm, ax=ax, label='surface speed [m/s]', shrink=0.8)
    title = ax.set_title('')

    def upd(i):
        pm.set_array(spd[i].ravel())
        q.set_UVC(U[i, ::qs, ::qs], V[i, ::qs, ::qs])
        title.set_text(f'SCARIBOS surface currents, HOURLY SNAPSHOT at {labels[i]} '
                       f'({i+1}/{len(labels)})')
        return pm, q, title

    upd(0)
    tl.save_anim(FuncAnimation(fig, upd, frames=len(labels), blit=False),
                 f'SCA_14_{name}_{ptag}', fps=cf.HOURLY_FPS)
    plt.close(fig)

for period in cf.PERIODS:
    U, V, labels = hourly_surface(period)
    ptag = cf.tag(period)
    animate(U, V, labels, cf.ISLAND_BOX, 10 * cf.SUB, 'hourly_island', ptag)
    animate(U, V, labels, ZOOM, 4 * cf.SUB, 'hourly_zoom_SCA03east', ptag)
print('Done.')

# %%
