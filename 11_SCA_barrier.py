'''
SCARIBOS barrier analysis, TRIMMED to the useful plots, with plain-language
captions under every figure (SCA_11_*). Per period:
  1. onshore / alongshore decomposition maps (surface, 100 m, 200 m)
  2. surface streamlines (FIXED: fields resampled to a uniform grid first)
  3. surface relative vorticity zeta/f (with a caption explaining what it is)
  4. cross-isobath transport for MULTIPLE isobaths (100, 200, 500 m): map with
     the contours colored by transport + one profile plot per isobath
Needs: cache from 06_SCA_cache.py.
'''
#%% imports
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import cmocean
import config as cf
import tools as tl

KM = 111.32

#%% helper: isobath contour with onshore normals
def _isobath(h, lon, lat, level, box, spacing_km=2.0):
    fig = plt.figure(); ax = fig.add_subplot()
    cs = ax.contour(lon, lat, h, levels=[level])
    import config as _cf
    clat0, clon0 = _cf.CURACAO_CENTER
    mla = np.cos(np.deg2rad(clat0))
    def _dist_km(v):
        return np.hypot((v[:, 0] - clon0) * mla * KM, (v[:, 1] - clat0) * KM)
    segs = []
    for p in cs.get_paths():
        v = p.vertices
        m = ((v[:, 0] >= box[0]) & (v[:, 0] <= box[1]) &
             (v[:, 1] >= box[2]) & (v[:, 1] <= box[3]))
        v = v[m]
        if v.shape[0] > 10 and np.mean(_dist_km(v)) < _cf.ISO_RADIUS_KM:
            segs.append(v)                    # only contours AROUND CURACAO
    plt.close(fig)
    if not segs:
        raise ValueError(f'no {level} m isobath within {_cf.ISO_RADIUS_KM} km of '
                         f'the island - adjust CURACAO_CENTER / ISO_RADIUS_KM')
    v = max(segs, key=len)
    v = v[_dist_km(v) < _cf.ISO_RADIUS_KM * 1.2]     # crop stray far points
    mlat = np.deg2rad(np.mean(v[:, 1]))
    x = (v[:, 0] - v[0, 0]) * np.cos(mlat) * KM
    y = (v[:, 1] - v[0, 1]) * KM
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    si = np.arange(0, s[-1], spacing_km)
    clon = np.interp(si, s, v[:, 0]); clat = np.interp(si, s, v[:, 1])
    tx = np.gradient(np.interp(si, s, x)); ty = np.gradient(np.interp(si, s, y))
    tlen = np.hypot(tx, ty) + 1e-12
    nx, ny = -ty / tlen, tx / tlen
    smp = tl.RegSampler(lon[0, :], lat[:, 0], clon, clat)
    eps = 0.02
    h_plus = tl.RegSampler(lon[0, :], lat[:, 0],
                           clon + eps*nx/np.cos(np.deg2rad(clat)), clat + eps*ny)(h)
    flip = h_plus > smp(h)
    return clon, clat, si, (np.where(flip, -nx, nx), np.where(flip, -ny, ny))


#%% main loop
for period in cf.PERIODS:
    z = np.load(cf.CACHE / f'SCA_period_{cf.tag(period)}.npz', allow_pickle=True)
    lon, lat, h, s_rho = z['lon'], z['lat'], z['h'], z['s_rho']
    ss = slice(None, None, cf.SUB)
    lon_c, lat_c = lon[ss, ss], lat[ss, ss]
    dd = list(z['daily_depths'])
    ptag = cf.tag(period); plab = f'TIME-MEAN {period[0]} to {period[1]}'

    # onshore frame from smoothed bathymetry
    hs = gaussian_filter(h, 6)
    dx_m = np.gradient(lon, axis=1) * np.cos(np.deg2rad(lat)) * KM * 1000
    dy_m = np.gradient(lat, axis=0) * KM * 1000
    gx = np.gradient(hs, axis=1) / dx_m; gy = np.gradient(hs, axis=0) / dy_m
    gg = np.hypot(gx, gy) + 1e-12
    nx_on, ny_on = -gx / gg, -gy / gg          # onshore = towards shallow

    #%% 1. onshore / alongshore maps
    fig, axes = plt.subplots(2, len(dd), figsize=(4.8*len(dd), 7.4),
                             sharex=True, sharey=True, squeeze=False)
    for col, d in enumerate(dd):
        um = np.nanmean(z['daily_u'][:, col], 0)
        vm = np.nanmean(z['daily_v'][:, col], 0)
        u_on = um * nx_on[ss, ss] + vm * ny_on[ss, ss]
        u_al = -um * ny_on[ss, ss] + vm * nx_on[ss, ss]
        for row, (f, vlim) in enumerate([(u_on, 0.3), (u_al, 0.8)]):
            ax = axes[row, col]
            pm = ax.pcolormesh(lon_c, lat_c, f, cmap=cmocean.cm.balance,
                               vmin=-vlim, vmax=vlim, shading='auto')
            ax.contour(lon, lat, h, levels=[150, 1000], colors='k', linewidths=0.3)
            tl.land_overlay(ax, 'SCA')
            ax.set_xlim(cf.ISLAND_BOX[:2]); ax.set_ylim(cf.ISLAND_BOX[2:])
            if row == 0: ax.set_title(f'{d} m', fontsize=10)
            plt.colorbar(pm, ax=ax, shrink=0.8)
    axes[0, 0].set_ylabel('ONSHORE component'); axes[1, 0].set_ylabel('ALONGSHORE component')
    fig.suptitle(f'Flow split into onshore and alongshore parts, {plab}')
    tl.caption(fig, 'Top row: how much of the current points TOWARDS the coast '
                    '(red) or away (blue). Bottom row: how much flows ALONG the '
                    'coast. The barrier = a band around the island where the top '
                    'row is white/blue (nothing goes in) while the bottom row is '
                    'still strong (the current slides past instead of entering).')
    tl.save(fig, f'SCA_11_onshore_alongshore_{ptag}'); plt.show()

    #%% 2. streamlines (uniform-grid resample fixes the earlier ValueError)
    j0 = dd.index(0)
    um = np.nanmean(z['daily_u'][:, j0], 0); vm = np.nanmean(z['daily_v'][:, j0], 0)
    xu, yu, uu, vu, su = tl.to_uniform(lon_c[0, :], lat_c[:, 0],
                                       np.nan_to_num(um), np.nan_to_num(vm),
                                       np.hypot(np.nan_to_num(um), np.nan_to_num(vm)))
    fig, ax = plt.subplots(figsize=(10, 7))
    pm = ax.pcolormesh(xu, yu, su, cmap=cmocean.cm.ice_r, vmin=0, vmax=1.0)
    ax.streamplot(xu, yu, uu, vu, color='k', density=2.2, linewidth=0.6, arrowsize=0.7)
    ax.contour(lon, lat, h, levels=[150], colors='r', linewidths=0.9)
    tl.land_overlay(ax, 'SCA')
    ax.set_xlim(cf.ISLAND_BOX[:2]); ax.set_ylim(cf.ISLAND_BOX[2:])
    plt.colorbar(pm, ax=ax, label='surface speed [m/s]')
    ax.set_title(f'Surface mean-flow streamlines, {plab}')
    tl.caption(fig, 'Streamlines follow the average surface current. The red line '
                    'is the 150 m depth contour: if streamlines bend AROUND it '
                    'instead of crossing it, offshore water is being deflected '
                    'around the island - that deflection is the barrier.')
    tl.save(fig, f'SCA_11_streamlines_{ptag}'); plt.show()

    #%% 3. surface relative vorticity zeta/f
    dxc = np.gradient(lon_c, axis=1) * np.cos(np.deg2rad(lat_c)) * KM * 1000
    dyc = np.gradient(lat_c, axis=0) * KM * 1000
    zeta = np.gradient(vm, axis=1) / dxc - np.gradient(um, axis=0) / dyc
    fcor = 2 * 7.2921e-5 * np.sin(np.deg2rad(lat_c))
    fig, ax = plt.subplots(figsize=(10, 7))
    pm = ax.pcolormesh(lon_c, lat_c, zeta / fcor, cmap=cmocean.cm.curl,
                       vmin=-3, vmax=3, shading='auto')
    ax.contour(lon, lat, h, levels=[150, 1000], colors='k', linewidths=0.3)
    tl.land_overlay(ax, 'SCA')
    ax.set_xlim(cf.ISLAND_BOX[:2]); ax.set_ylim(cf.ISLAND_BOX[2:])
    plt.colorbar(pm, ax=ax, label='zeta / f')
    ax.set_title(f'Surface relative vorticity of the mean flow, {plab}')
    tl.caption(fig, 'Relative vorticity zeta = the local SPIN of the water '
                    '(dv/dx - du/dy); divided by f (the spin the Earth itself '
                    'gives, the Coriolis parameter) it becomes dimensionless. '
                    '|zeta/f| near 1 = very strong shear or rotation. Red = '
                    'counter-clockwise (cyclonic), blue = clockwise. A long '
                    'single-colored stripe hugging the coast is the SHEAR LINE '
                    'where the fast alongshore current rubs against the calm '
                    'nearshore water - i.e. the edge of the barrier.')
    tl.save(fig, f'SCA_11_vorticity_{ptag}'); plt.show()

    #%% 4. cross-isobath transport, MULTIPLE isobaths
    ds_s = np.gradient(s_rho)
    dz = h[None] * ds_s[:, None, None]
    U_int = np.nansum(z['u'] * dz, axis=0); V_int = np.nansum(z['v'] * dz, axis=0)

    fig_m, axm = plt.subplots(figsize=(10, 7))
    axm.contour(lon, lat, h, levels=[50], colors='0.6', linewidths=0.5)
    tl.land_overlay(axm, 'SCA')
    axm.set_aspect(1 / np.cos(np.deg2rad(0.5 * (cf.ISLAND_BOX[2] + cf.ISLAND_BOX[3]))))
    fig_p, axes_p = plt.subplots(len(cf.ISOBATHS), 1,
                                 figsize=(11, 2.4*len(cf.ISOBATHS)), sharex=False)
    sc = None
    for axp, iso in zip(np.atleast_1d(axes_p), cf.ISOBATHS):
        clon, clat, cdist, (cnx, cny) = _isobath(h, lon, lat, iso, cf.ISLAND_BOX)
        smp = tl.RegSampler(lon[0, :], lat[:, 0], clon, clat)
        T_on = smp(U_int) * cnx + smp(V_int) * cny
        vmax = np.nanpercentile(np.abs(T_on), 95)
        sc = axm.scatter(clon, clat, c=T_on, s=14, cmap=cmocean.cm.balance,
                         vmin=-vmax, vmax=vmax)
        axm.annotate(f'{iso:.0f} m', (clon[0], clat[0]), fontsize=7)
        axp.plot(cdist, T_on, lw=1); axp.axhline(0, color='k', lw=0.7)
        axp.set_title(f'{iso:.0f} m isobath', fontsize=9, loc='left')
        axp.set_ylabel('onshore transport\n[m$^2$/s]', fontsize=8); axp.grid(alpha=0.3)
    np.atleast_1d(axes_p)[-1].set_xlabel('distance along the contour [km]')
    axm.set_xlim(cf.ISLAND_BOX[:2]); axm.set_ylim(cf.ISLAND_BOX[2:])
    fig_m.colorbar(sc, ax=axm, label='onshore transport [m$^2$/s]')
    axm.set_title(f'Cross-isobath transport at {cf.ISOBATHS} m contours, {plab}')
    tl.caption(fig_m, 'Every dot sits on a depth contour and is colored by how much '
                      'water crosses that contour TOWARDS the coast (red) or away '
                      '(blue), summed over the whole water column, per meter of '
                      'contour. The barrier = the contours around the island staying '
                      'white/blue: water flows along them, not across them. Comparing '
                      'contours shows at which depth line the "wall" sits.')
    fig_p.suptitle(f'Cross-isobath transport profiles, {plab}', fontsize=11)
    tl.caption(fig_p, 'Same numbers as the map, plotted along each contour. A profile '
                      'pinned near zero means (almost) no exchange across that depth '
                      'line - the quantitative signature of the barrier.')
    fig_p.tight_layout()
    tl.save(fig_m, f'SCA_11_isobath_flux_map_{ptag}')
    tl.save(fig_p, f'SCA_11_isobath_flux_profiles_{ptag}')
    plt.show()
print('Done.')

# %%
