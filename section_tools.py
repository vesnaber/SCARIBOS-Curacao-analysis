'''
Shared functions for extracting an ANGLED vertical cross-section from SCARIBOS (CROCO)
sigma-layer output between two (lat, lon) points, with horizontal interpolation.
Used by 03_scaribos_crosssection.py and 04_scaribos_crosssection_animation.py.

Time handling (fixes the "No timesteps found in period" error):
file_times() checks whether TIME_ORIGIN is consistent with the month in the FILENAME.
If not (or origin=None), it reconstructs the times from the filename month + the raw
time spacing, and prints what the true origin probably is. So a wrong TIME_ORIGIN can
no longer silently select zero timesteps.

Supports single-file extraction (extract, extract_many) and MULTI-FILE PERIOD
extraction (extract_period) with npz caching shared between scripts 03 and 04.
Normal component is positive to the LEFT of the walking direction p1 -> p2.
Depth convention: depth = h * s_rho, same as your monthly-matrix plotting script.
'''
#%%
import os
import re
import time
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import cmocean
from scipy.ndimage import map_coordinates

KM_PER_DEG = 111.32


def open_scaribos(file):
    """Open croco_avg file. Dropping 'time' is required, otherwise it does not open."""
    return xr.open_dataset(file, drop_variables=['time'])


def _month_start_from_name(file):
    m = re.search(r'Y(\d{4})M(\d{2})', os.path.basename(file))
    if m is None:
        return None
    return np.datetime64(f'{m.group(1)}-{m.group(2)}-01')


def file_times(file, origin=None, verbose=True, n_steps=None, hours_per_step=1.0):
    """Datetimes of all timesteps of one croco_avg file, WITHOUT EVER READING the
    'time' variable (it is unreadable in these files - any access to it errors or
    hangs, which is why the files must be opened with drop_variables=['time']).
    Times are reconstructed as: filename month start + k * hours_per_step.
    GUESSING!! that step 0 is at 00:00 and output is hourly (744 steps in July fits).
    `origin` is accepted for backward compatibility but IGNORED.
    Pass n_steps if you already have the file open (skips a re-open)."""
    month0 = _month_start_from_name(file)
    if month0 is None:
        raise ValueError(f'{file}: no YyyyyMmm in the filename - cannot reconstruct times')
    if n_steps is None:
        ds = open_scaribos(file)
        n_steps = ds.sizes['time']
        ds.close()
    t = month0 + (np.arange(n_steps) * hours_per_step * 3600 * 1000
                  ).astype('int64').astype('timedelta64[ms]')
    ndays = n_steps * hours_per_step / 24
    if verbose and abs(ndays - round(ndays)) > 1e-6:
        print(f'WARNING: {os.path.basename(file)}: {n_steps} steps = {ndays:.2f} days '
              f'at {hours_per_step} h/step -> check hours_per_step')
    return t


def get_times(file, origin=None):
    """String time labels, or None on failure (callers fall back to indices)."""
    try:
        t = file_times(file, origin)
        return [str(x)[:16].replace('T', ' ') for x in t]
    except Exception as e:
        print(f'(could not build time labels: {e} -> using timestep indices)')
        return None


def months_between(t0, t1):
    """List of YyyyyMmm month strings covering [t0, t1]."""
    a = np.datetime64(t0, 'M'); b = np.datetime64(t1, 'M')
    out = []
    m = a
    while m <= b:
        y = m.astype('datetime64[Y]').astype(int) + 1970
        mo = int(m.astype(int) % 12) + 1
        out.append(f'Y{y}M{mo:02d}')
        m += np.timedelta64(1, 'M')
    return out


class SectionExtractor:
    def __init__(self, ds, lat1, lon1, lat2, lon2, npoints=200, verbose=True):
        t0 = time.time()
        # interior rho grid (where both averaged u and v exist)
        self.lon_i = ds.lon_rho.values[1:-1, 1:-1]
        self.lat_i = ds.lat_rho.values[1:-1, 1:-1]
        self.h_i   = ds.h.values[1:-1, 1:-1]
        self.s_rho = ds.s_rho.values
        self.ns    = self.s_rho.size
        if verbose:
            print(f'  grid read:        {time.time()-t0:5.1f}s'); t0 = time.time()

        # section points on straight line in lon/lat
        self.lons = np.linspace(lon1, lon2, npoints)
        self.lats = np.linspace(lat1, lat2, npoints)
        mlat = np.deg2rad(0.5 * (lat1 + lat2))
        dx = (self.lons - lon1) * np.cos(mlat) * KM_PER_DEG
        dy = (self.lats - lat1) * KM_PER_DEG
        self.dist_km = np.hypot(dx, dy)

        # unit vectors: along-section and normal (left of p1->p2)
        ex, ey = dx[-1], dy[-1]
        L = np.hypot(ex, ey)
        self.e_along  = (ex / L, ey / L)
        self.e_normal = (-ey / L, ex / L)

        # fractional indices, computed once
        self.eta_f, self.xi_f = self._fractional_indices(verbose)
        if np.any(np.isnan(self.eta_f)) or np.any(np.isnan(self.xi_f)):
            raise ValueError('Section endpoints fall outside the SCARIBOS grid.')
        if verbose:
            print(f'  section indices:  {time.time()-t0:5.1f}s'); t0 = time.time()

        # bathymetry and depth of sigma layers along the section
        self.h_sec = self._sample2d(self.h_i)
        self.depth = self.h_sec[None, :] * self.s_rho[:, None]

        # grid rotation angle along section, if present
        if 'angle' in ds:
            self.angle_sec = self._sample2d(ds.angle.values[1:-1, 1:-1])
        else:
            self.angle_sec = None  # assume grid axes = east/north  GUESSING!! that SCARIBOS grid is not rotated
        if verbose:
            print(f'  depth + angle:    {time.time()-t0:5.1f}s')

    def _fractional_indices(self, verbose=True):
        """Fractional (eta, xi) indices of the section points in the interior rho grid."""
        rectilinear = (np.ptp(self.lon_i, axis=0).max() < 1e-4 and
                       np.ptp(self.lat_i, axis=1).max() < 1e-4)
        if rectilinear:
            if verbose:
                print('  (rectilinear grid -> fast index path)')
            lon1d = self.lon_i[0, :]
            lat1d = self.lat_i[:, 0]
            xi_f  = np.interp(self.lons, lon1d, np.arange(lon1d.size),
                              left=np.nan, right=np.nan)
            eta_f = np.interp(self.lats, lat1d, np.arange(lat1d.size),
                              left=np.nan, right=np.nan)
            return eta_f, xi_f
        if verbose:
            print('  (curvilinear grid -> subsampled griddata path)')
        from scipy.interpolate import griddata
        ny, nx = self.lon_i.shape
        sub = max(1, min(ny, nx) // 80)
        jj = np.arange(0, ny, sub); ii = np.arange(0, nx, sub)
        JJ, II = np.meshgrid(jj, ii, indexing='ij')
        pts = np.column_stack([self.lon_i[::sub, ::sub].ravel(),
                               self.lat_i[::sub, ::sub].ravel()])
        eta_f = griddata(pts, JJ.ravel().astype(float), (self.lons, self.lats), method='linear')
        xi_f  = griddata(pts, II.ravel().astype(float), (self.lons, self.lats), method='linear')
        return eta_f, xi_f

    def _sample2d(self, field2d):
        return map_coordinates(field2d, [self.eta_f, self.xi_f],
                               order=1, mode='constant', cval=np.nan)

    def extract(self, ds, itime):
        """Cross-section of ONE timestep. Reads only that timestep from disk."""
        u = ds.u.isel(time=itime).values
        v = ds.v.isel(time=itime).values
        u_r = 0.5 * (u[:, :, :-1] + u[:, :, 1:])[:, 1:-1, :]
        v_r = 0.5 * (v[:, :-1, :] + v[:, 1:, :])[:, :, 1:-1]
        u_sec = np.empty((self.ns, self.dist_km.size))
        v_sec = np.empty_like(u_sec)
        for k in range(self.ns):
            u_sec[k] = self._sample2d(u_r[k])
            v_sec[k] = self._sample2d(v_r[k])
        if self.angle_sec is not None:
            a = self.angle_sec[None, :]
            u_e = u_sec * np.cos(a) - v_sec * np.sin(a)
            v_n = u_sec * np.sin(a) + v_sec * np.cos(a)
        else:
            u_e, v_n = u_sec, v_sec
        u_along = u_e * self.e_along[0]  + v_n * self.e_along[1]
        u_norm  = u_e * self.e_normal[0] + v_n * self.e_normal[1]
        return dict(u_norm=u_norm, u_along=u_along, u_east=u_e, v_north=v_n,
                    speed=np.hypot(u_e, v_n))

    def extract_scalar(self, ds, var, itime=None):
        """Cross-section of a rho-point 3D scalar (e.g. 'temp', 'salt') for one
        timestep (or the time-mean if itime is None). Returns (s_rho, npoints)."""
        f = ds[var]
        f = (f.mean('time') if itime is None else f.isel(time=itime)).values
        f = f[:, 1:-1, 1:-1]
        out = np.empty((self.ns, self.dist_km.size))
        for k in range(self.ns):
            out[k] = self._sample2d(f[k])
        return out

    def extract_many(self, ds, itimes, component='normal', cache_file=None, verbose=True):
        """Loop over timestep indices of ONE file -> (ntime, s_rho, npoints), cached."""
        itimes = np.asarray(list(itimes))
        if cache_file and os.path.exists(cache_file):
            z = np.load(cache_file)
            if np.array_equal(z['itimes'], itimes):
                print(f'loaded extracted stack from cache: {cache_file}')
                return z['stack']
            print('cache exists but timesteps differ -> recomputing')
        n = len(itimes)
        key = {'normal': 'u_norm', 'along': 'u_along', 'speed': 'speed'}.get(
            component, 'u_norm')
        stack = np.empty((n, self.ns, self.dist_km.size))
        t0 = time.time()
        for i, t in enumerate(itimes):
            stack[i] = self.extract(ds, int(t))[key]
            if verbose and (i % max(1, n // 20) == 0 or i == n - 1):
                el = time.time() - t0
                eta = el / (i + 1) * (n - i - 1)
                print(f'  {i+1}/{n}  elapsed {el:5.0f}s  ~{eta:4.0f}s left', flush=True)
        if cache_file:
            np.savez_compressed(cache_file, stack=stack, itimes=itimes)
            print(f'saved stack to cache: {cache_file}')
        return stack

    def extract_period(self, scaribos_dir, origin, t0, t1, stride_hours=6,
                       component='normal', cache_file=None):
        """MULTI-FILE extraction over the period [t0, t1] (date strings, end
        inclusive). Walks the monthly files, selects timesteps by their actual time
        values (validated / reconstructed by file_times, so a wrong origin cannot
        select zero timesteps anymore). Returns (stack, labels)."""
        if cache_file and os.path.exists(cache_file):
            z = np.load(cache_file, allow_pickle=True)
            if str(z['t0']) == str(t0) and str(z['t1']) == str(t1) and \
               int(z['stride_hours']) == int(stride_hours):
                print(f'loaded period stack from cache: {cache_file}')
                return z['stack'], list(z['labels'])
            print('cache exists but period differs -> recomputing')
        d0 = np.datetime64(f'{t0}'); d1 = np.datetime64(f'{t1}')
        stacks, labels = [], []
        for m in months_between(t0, t1):
            f = f'{scaribos_dir}/croco_avg_{m}.nc'
            if not os.path.exists(f):
                print(f'WARNING: missing {f} -> period will have a gap'); continue
            ds = open_scaribos(f)
            tt = file_times(f, origin, n_steps=ds.sizes['time'])
            print(f'{m}: file covers {str(tt[0])[:16]} .. {str(tt[-1])[:16]}')
            sel = np.where((tt >= d0) & (tt < d1 + np.timedelta64(1, 'D')))[0]
            if sel.size == 0:
                print(f'{m}: no timesteps inside {t0}..{t1}')
                ds.close(); continue
            # keep every stride_hours-th of the selected steps (hourly output)  GUESSING!! hourly spacing
            sel = sel[::stride_hours]
            print(f'{m}: extracting {sel.size} timesteps')
            stacks.append(self.extract_many(ds, sel, component=component))
            labels += [str(tt[i])[:16].replace('T', ' ') for i in sel]
            ds.close()
        if not stacks:
            raise ValueError(f'No timesteps found in period {t0} to {t1}. Check the '
                             f'file-coverage lines printed above.')
        stack = np.concatenate(stacks, axis=0)
        if cache_file:
            np.savez_compressed(cache_file, stack=stack, labels=np.array(labels),
                                t0=str(t0), t1=str(t1), stride_hours=stride_hours)
            print(f'saved period stack to cache: {cache_file}')
        return stack, labels


def plot_section(sec, field, title='', vlim=0.8, cmap=None, ax=None,
                 clabel='velocity [m/s]'):
    """Plot one cross-section field (s_rho, npoints): pcolormesh vs distance and
    depth, grey bathymetry fill."""
    cmap = cmap or cmocean.cm.balance
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    else:
        fig = ax.figure
    X = np.tile(sec.dist_km, (sec.ns, 1))
    pm = ax.pcolormesh(X, sec.depth, field, cmap=cmap, vmin=-vlim, vmax=vlim,
                       shading='auto', rasterized=True)
    ymin = -1.05 * np.nanmax(sec.h_sec)
    ax.fill_between(sec.dist_km, -sec.h_sec, ymin, color='grey', alpha=0.6, zorder=3)
    ax.set_ylim([ymin, 0])
    ax.set_xlim([sec.dist_km[0], sec.dist_km[-1]])
    ax.set_xlabel('distance along section [km]')
    ax.set_ylabel('depth [m]')
    ax.set_title(title)
    cb = fig.colorbar(pm, ax=ax, label=clabel)
    return fig, ax, pm


def plot_section_map(sec, ds, outfile=None):
    """Small map showing where the section is, over bathymetry contours."""
    fig, ax = plt.subplots(figsize=(7, 6))
    pm = ax.pcolormesh(sec.lon_i, sec.lat_i, sec.h_i, cmap=cmocean.cm.deep, shading='auto')
    ax.contour(sec.lon_i, sec.lat_i, sec.h_i, levels=[50, 200, 500, 1000, 2000],
               colors='w', linewidths=0.4)
    ax.plot(sec.lons, sec.lats, 'r-', lw=2)
    ax.plot(sec.lons[0], sec.lats[0], 'ro'); ax.plot(sec.lons[-1], sec.lats[-1], 'r^')
    ax.annotate('p1', (sec.lons[0], sec.lats[0]), color='r')
    ax.annotate('p2', (sec.lons[-1], sec.lats[-1]), color='r')
    plt.colorbar(pm, ax=ax, label='depth [m]')
    ax.set_title('Section location (o = p1, ^ = p2; normal = left of p1->p2)')
    ax.set_xlabel('lon'); ax.set_ylabel('lat')
    dlon = abs(sec.lons[-1] - sec.lons[0]) + 0.3
    dlat = abs(sec.lats[-1] - sec.lats[0]) + 0.3
    ax.set_xlim(min(sec.lons) - 0.3, min(sec.lons) + dlon)
    ax.set_ylim(min(sec.lats) - 0.3, min(sec.lats) + dlat)
    if outfile:
        plt.savefig(outfile, dpi=200, bbox_inches='tight')
    return fig, ax
