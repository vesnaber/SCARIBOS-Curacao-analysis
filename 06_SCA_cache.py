'''
SCARIBOS CACHE BUILDER (run first for all SCA scripts). Per period in
config.PERIODS, one strided pass through the files builds:
  - period-mean 3D u, v (rotated to east/north, interior rho points)
  - period-mean 3D VERTICAL VELOCITY: uses variable 'w' = true vertical velocity
    in m/s. NOT 'omega' (that is CROCO's s-coordinate grid-relative volume flux,
    not a physical velocity). If 'w' sits on w-levels (s_w) it is averaged to
    rho levels.  GUESSING!! variable naming - auto-detects 'w'/'wvel'.
  - DAILY band-mean w at config.W_BANDS + full-depth (native grid) -> w animation
  - DAILY u, v at config.DAILY_DEPTHS (native grid) -> overview/barrier/vorticity
Cached to cache/SCA_period_<dates>.npz.
'''
#%% imports
import os
import numpy as np
import config as cf
import tools as tl
import section_tools as st

STRIDE = cf.STRIDE_HOURS
BANDS = ['full'] + cf.W_BANDS


def stagger(u, v, angle):
    u_r = 0.5 * (u[..., :, :-1] + u[..., :, 1:])[..., 1:-1, :]
    v_r = 0.5 * (v[..., :-1, :] + v[..., 1:, :])[..., :, 1:-1]
    if angle is not None:
        u_e = u_r * np.cos(angle) - v_r * np.sin(angle)
        v_n = u_r * np.sin(angle) + v_r * np.cos(angle)
        u_r, v_r = u_e, v_n
    return u_r, v_r


def interp_depth(f3d, z3d, h2d, target):
    zt = -abs(target); ns = z3d.shape[0]
    k = np.clip((z3d < zt).sum(0) - 1, 0, ns - 2)
    z0 = np.take_along_axis(z3d, k[None], 0)[0]; z1 = np.take_along_axis(z3d, k[None]+1, 0)[0]
    f0 = np.take_along_axis(f3d, k[None], 0)[0]; f1 = np.take_along_axis(f3d, k[None]+1, 0)[0]
    out = f0 + (zt - z0) / (z1 - z0) * (f1 - f0)
    out[h2d < abs(target)] = np.nan
    return out


def read_w(ds, it, ns):
    """Vertical velocity at rho levels; averages from w-levels if needed."""
    for nmv in ('w', 'wvel'):
        if nmv in ds:
            w = ds[nmv].isel(time=int(it)).values.astype(np.float32)
            if w.shape[0] == ns + 1:      # on s_w levels -> average to rho levels
                w = 0.5 * (w[:-1] + w[1:])
            return w[:, 1:-1, 1:-1]
    return None


    #%% build caches
for period in cf.PERIODS:
    out_f = cf.CACHE / f'SCA_period_{cf.tag(period)}.npz'
    if out_f.exists():
        print(f'{out_f.name} exists -> skipping'); continue
    print(f'\n=== {period[0]} to {period[1]} ===')
    d0 = np.datetime64(period[0]); d1 = np.datetime64(period[1])

    g = tl.sca_grid()
    z3d = g['h'][None] * g['s_rho'][:, None, None]
    angle = None
    sums = {}; n_tot = 0
    day = {}; day_n = 0; cur = None
    D = dict(u=[], v=[], w=[], dates=[])

    def fin_day():
        global day, day_n
        if day_n == 0: return
        u_r, v_r = stagger(day['u'] / day_n, day['v'] / day_n, angle)
        ss = slice(None, None, cf.SUB)
        D['u'].append(np.stack(
            [u_r[-1][ss, ss] if d == 0 else interp_depth(u_r, z3d, g['h'], d)[ss, ss]
             for d in cf.DAILY_DEPTHS]).astype(np.float32))
        D['v'].append(np.stack(
            [v_r[-1][ss, ss] if d == 0 else interp_depth(v_r, z3d, g['h'], d)[ss, ss]
             for d in cf.DAILY_DEPTHS]).astype(np.float32))
        if 'w' in day:
            wr = day['w'] / day_n
            D['w'].append(np.stack(
                [tl.band_mean(wr, z3d, g['h'], b)[ss, ss] for b in BANDS]).astype(np.float32))
        D['dates'].append(cur)
        day = {}; day_n = 0

    for m in st.months_between(*period):
        f = str(cf.SCARIBOS_DIR / f'croco_avg_{m}.nc')
        if not os.path.exists(f):
            print(f'WARNING missing {f}'); continue
        ds = st.open_scaribos(f)
        if angle is None and 'angle' in ds:
            angle = ds.angle.values[1:-1, 1:-1]
        ns = ds.sizes['s_rho']
        tt = st.file_times(f, None, n_steps=ds.sizes['time'])
        print(f'{m}: covers {str(tt[0])[:16]} .. {str(tt[-1])[:16]}')
        sel = np.where((tt >= d0) & (tt < d1 + np.timedelta64(1, 'D')))[0][::STRIDE]
        if sel.size == 0:
            ds.close(); continue
        print(f'{m}: {sel.size} timesteps')
        for c, it in enumerate(sel):
            dnow = tt[it].astype('datetime64[D]')
            if cur is not None and dnow != cur: fin_day()
            cur = dnow
            u = ds.u.isel(time=int(it)).values.astype(np.float32)
            v = ds.v.isel(time=int(it)).values.astype(np.float32)
            w = read_w(ds, it, ns)
            for k, val in (('u', u), ('v', v)) + ((('w', w),) if w is not None else ()):
                sums[k] = val if k not in sums else sums[k] + val
                day[k] = val if k not in day else day[k] + val
            n_tot += 1; day_n += 1
            if c % 8 == 0: print(f'  {c+1}/{sel.size}', flush=True)
        ds.close()
    fin_day()
    if n_tot == 0:
        raise ValueError(f'no timesteps for {period} - check the "covers" lines above')

    u_m, v_m = stagger(sums['u'] / n_tot, sums['v'] / n_tot, angle)
    save = dict(u=u_m.astype(np.float32), v=v_m.astype(np.float32),
                lon=g['lon'], lat=g['lat'], h=g['h'], s_rho=g['s_rho'],
                daily_u=np.stack(D['u']), daily_v=np.stack(D['v']),
                daily_dates=np.array(D['dates']),
                daily_depths=np.array(cf.DAILY_DEPTHS),
                has_w=('w' in sums), n_steps=n_tot, t0=period[0], t1=period[1])
    if 'w' in sums:
        save['w'] = (sums['w'] / n_tot).astype(np.float32)
        save['daily_w'] = np.stack(D['w'])
        save['w_bands'] = np.array([str(b) for b in BANDS])
    else:
        print("WARNING: no 'w'/'wvel' variable found -> vertical-velocity scripts "
              "will not work with these files")
    np.savez_compressed(out_f, **save)
    print(f'saved {out_f.name} ({n_tot} steps, {len(D["dates"])} days)')
print('Done.')

# %%
