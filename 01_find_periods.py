'''
Find the 3 SCARIBOS periods (May-September only, window = GLORYS span) whose
SURFACE currents around Curacao best match the GLORYS forecast window
(speed AND direction: normalized vector RMSE on the GLORYS 3D-box grid).
Daily SCARIBOS surface fields are cached per month in cache/ (2D reads, cheap).
Prints the PERIODS block to paste into config.py. Outputs -> plots/MATCH_01_*.
'''
#%% imports
import os
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import cmocean
import config as cf
import tools as tl
import section_tools as st

TOP_N = 3

#%% GLORYS reference (surface period mean)
dsg = xr.open_dataset(cf.GLORYS_3D)
ug0 = dsg['uo'].isel(depth=0).mean('time').values
vg0 = dsg['vo'].isel(depth=0).mean('time').values
glon = dsg['longitude'].values; glat = dsg['latitude'].values
GLON, GLAT = np.meshgrid(glon, glat)
valid = np.isfinite(ug0) & np.isfinite(vg0)
rms = np.sqrt(np.nanmean(ug0[valid]**2 + vg0[valid]**2))
t0g, t1g = dsg.time.values[0], dsg.time.values[-1]
WIN = int(round((t1g - t0g) / np.timedelta64(1, 'D'))) + 1
gper = f'{str(t0g)[:10]} to {str(t1g)[:10]}'
print(f'window {WIN} days, GLORYS {gper}')

#%% SCARIBOS daily surface fields on the GLORYS grid (cached per month)
months = [f'Y{y}M{m:02d}' for y in (2020, 2021, 2022) for m in range(1, 13)
          if not (y == 2020 and m < 4) and not (y == 2022 and m > 3)]
interp = None
dates_all, U, V = [], [], []
for mth in months:
    cache = cf.CACHE / f'dailysurf_{mth}.npz'
    if cache.exists():
        z = np.load(cache)
        dates_all.append(z['dates']); U.append(z['u']); V.append(z['v'])
        print(f'{mth}: cache'); continue
    f = str(cf.SCARIBOS_DIR / f'croco_avg_{mth}.nc')
    if not os.path.exists(f):
        print(f'missing {mth}'); continue
    ds = st.open_scaribos(f)
    n = ds.sizes['time']; spd = 24
    nd = n // spd
    yr, mo = int(mth[1:5]), int(mth[6:8])
    dates = np.datetime64(f'{yr}-{mo:02d}-01') + np.arange(nd).astype('timedelta64[D]')
    mu = np.full((nd,) + GLON.shape, np.nan, np.float32); mv = np.full_like(mu, np.nan)
    print(f'{mth}: {nd} daily surface means...')
    for d in range(nd):
        its = d * spd + np.arange(0, spd, cf.INTRA_STRIDE)
        us = vs = None
        for t in its:
            uu = ds.u.isel(time=int(t), s_rho=-1).values
            vv = ds.v.isel(time=int(t), s_rho=-1).values
            us = uu if us is None else us + uu
            vs = vv if vs is None else vs + vv
        us /= len(its); vs /= len(its)
        u_r = 0.5 * (us[:, :-1] + us[:, 1:])[1:-1, :]
        v_r = 0.5 * (vs[:-1, :] + vs[1:, :])[:, 1:-1]
        if interp is None:
            g = tl.sca_grid()
            ss = slice(None, None, 2)
            interp = tl.FixedGridInterp(g['lon'][ss, ss], g['lat'][ss, ss], GLON, GLAT)
        ss = slice(None, None, 2)
        mu[d] = interp(u_r[ss, ss]); mv[d] = interp(v_r[ss, ss])
    ds.close()
    np.savez_compressed(cache, u=mu, v=mv, dates=dates)
    dates_all.append(dates); U.append(mu); V.append(mv)
dates = np.concatenate(dates_all); U = np.concatenate(U); V = np.concatenate(V)

#%% score windows (May-September starts AND ends only)
starts = np.arange(0, len(dates) - WIN + 1)
score = np.full(len(starts), np.nan)
for i, s0 in enumerate(starts):
    s1 = s0 + WIN
    if (dates[s1-1] - dates[s0]) != np.timedelta64(WIN - 1, 'D'): continue
    mo0 = int(str(dates[s0])[5:7]); mo1 = int(str(dates[s1-1])[5:7])
    if not (5 <= mo0 <= 9 and 5 <= mo1 <= 9): continue
    du = np.nanmean(U[s0:s1], 0) - ug0
    dv = np.nanmean(V[s0:s1], 0) - vg0
    m = valid & np.isfinite(du) & np.isfinite(dv)
    score[i] = np.sqrt(np.mean(du[m]**2 + dv[m]**2)) / rms

order = np.argsort(score)
top = []
for i in order:
    if not np.isfinite(score[i]): continue
    if all(abs(starts[i] - starts[j]) >= WIN for j in top): top.append(i)
    if len(top) == TOP_N: break

print(f'\nTOP {TOP_N} May-Sep periods (surface nRMSE vs GLORYS {gper}):')
print('PERIODS = [')
for i in top:
    d0 = dates[starts[i]]; d1 = dates[starts[i] + WIN - 1]
    print(f"    ('{d0}', '{d1}'),   # nRMSE = {score[i]:.3f}")
print(']')
print('-> paste this into config.py')

#%% score timeline + top-3 quiver panels
fig, ax = plt.subplots(figsize=(12, 3.8))
ax.plot(dates[starts], score, lw=0.9)
for r, i in enumerate(top, 1):
    ax.axvspan(dates[starts[i]], dates[starts[i] + WIN - 1], alpha=0.3, color='tab:red')
    ax.annotate(str(r), (dates[starts[i]], np.nanmin(score)), fontsize=10)
ax.set_ylabel('surface nRMSE (lower = better)'); ax.grid(alpha=0.3)
ax.set_title(f'{WIN}-day May-Sep windows vs GLORYS surface, {gper} (time-mean match)')
tl.save(fig, 'MATCH_01_score_timeline'); plt.show()

qs = 2
fig, axes = plt.subplots(1, TOP_N + 1, figsize=(4.4*(TOP_N+1), 3.8), sharex=True, sharey=True)
panels = [(f'GLORYS time-mean\n{gper}', ug0, vg0)]
for r, i in enumerate(top, 1):
    s0 = starts[i]
    panels.append((f'#{r}: time-mean {dates[s0]} to {dates[s0+WIN-1]}',
                   np.nanmean(U[s0:s0+WIN], 0), np.nanmean(V[s0:s0+WIN], 0)))
for ax, (nm, uu, vv) in zip(axes, panels):
    pm = ax.pcolormesh(glon, glat, np.hypot(uu, vv), cmap=cmocean.cm.ice_r, vmin=0, vmax=1)
    ax.quiver(glon[::qs], glat[::qs], uu[::qs, ::qs], vv[::qs, ::qs], scale=12, width=0.004)
    ax.set_title(nm, fontsize=8)
plt.colorbar(pm, ax=axes, label='speed [m/s]', shrink=0.8)
tl.save(fig, 'MATCH_01_top3_quiver'); plt.show()
print('Done.')

# %%
