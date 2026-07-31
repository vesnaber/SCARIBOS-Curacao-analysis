'''
Shared helpers for SCARIBOS_analysis_organized:
grids, the Curacao SHAPEFILE (built-in minimal .shp reader - no geopandas needed),
location insets with CORRECT ASPECT and multi-line highlighting, land overlays
(sandy color: mask_rho for SCARIBOS, NaN mask for GLORYS), save with tight layout,
hovmoller/spectra figure builders, uniform-grid resampling (streamplot fix),
OVERLAP-WEIGHTED depth-band means (fixes the white w patches in deep water),
interpolators, animation saver.
'''
#%%
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, PillowWriter
import cmocean
import config as cf
import section_tools as st

KM_PER_DEG = 111.32
SAND = '#e6d2a8'
_sca_grid = {}
_cuw = {}


def save(fig, name):
    try:
        fig.tight_layout()
    except Exception:
        pass
    f = cf.PLOTS / f'{name}.png'
    fig.savefig(f, dpi=220, bbox_inches='tight')
    print(f'saved plots/{f.name}')


def save_anim(anim, name, fps=5, dpi=130):
    out = cf.ANIM / name
    try:
        anim.save(f'{out}.mp4', writer=FFMpegWriter(fps=fps, bitrate=2500), dpi=dpi)
        print(f'saved animations/{name}.mp4')
    except Exception as e:
        print(f'ffmpeg failed ({e}), saving gif...')
        anim.save(f'{out}.gif', writer=PillowWriter(fps=fps), dpi=90)
        print(f'saved animations/{name}.gif')


def sca_grid():
    """SCARIBOS interior-rho grid (lon, lat, h, s_rho, mask[water=True]), loaded once."""
    if not _sca_grid:
        f = None
        for yr in (2020, 2021, 2022):
            for mo in range(1, 13):
                c = cf.SCARIBOS_DIR / f'croco_avg_Y{yr}M{mo:02d}.nc'
                if c.exists(): f = str(c); break
            if f: break
        if f is None:
            raise FileNotFoundError(f'no croco_avg files in {cf.SCARIBOS_DIR}')
        ds = st.open_scaribos(f)
        _sca_grid.update(lon=ds.lon_rho.values[1:-1, 1:-1],
                         lat=ds.lat_rho.values[1:-1, 1:-1],
                         h=ds.h.values[1:-1, 1:-1], s_rho=ds.s_rho.values,
                         first_file=f)
        if 'mask_rho' in ds:
            _sca_grid['mask'] = ds.mask_rho.values[1:-1, 1:-1] > 0.5
        else:
            _sca_grid['mask'] = _sca_grid['h'] > 25.0   # fallback if no mask_rho
        ds.close()
    return _sca_grid


# -------------- Curacao shapefile (built-in reader, no dependencies) --------------
def _read_shp_polygons(path):
    """Minimal ESRI .shp reader for Polygon (type 5) records.
    Returns list of rings, each an (n, 2) array of (lon, lat)."""
    import struct
    rings = []
    with open(path, 'rb') as fh:
        data = fh.read()
    pos = 100                                     # skip main file header
    while pos < len(data):
        (_, clen) = struct.unpack('>ii', data[pos:pos+8]); pos += 8
        rec = data[pos:pos + clen*2]; pos += clen*2
        shp_type = struct.unpack('<i', rec[:4])[0]
        if shp_type != 5:
            continue
        nparts, npts = struct.unpack('<ii', rec[36:44])
        parts = struct.unpack(f'<{nparts}i', rec[44:44+4*nparts])
        xy = np.frombuffer(rec[44+4*nparts:44+4*nparts+16*npts],
                           dtype='<f8').reshape(npts, 2)
        for i, p0 in enumerate(parts):
            p1 = parts[i+1] if i+1 < nparts else npts
            rings.append(xy[p0:p1].copy())
    return rings


def curacao_shape():
    """Rings of the Curacao shapefile (config.CUW_SHP); [] if not found."""
    if 'rings' not in _cuw:
        try:
            _cuw['rings'] = _read_shp_polygons(str(cf.CUW_SHP))
            print(f'(Curacao shapefile: {len(_cuw["rings"])} rings)')
        except Exception as e:
            print(f'(no Curacao shapefile: {e} -> using model mask for the island)')
            _cuw['rings'] = []
    return _cuw['rings']


def draw_curacao(ax, fc=SAND, ec='0.35', lw=0.4, zorder=4):
    """Fill Curacao from the shapefile (fallback: SCARIBOS mask).
    For LOCATION INDICATION only - never used for model output."""
    rings = curacao_shape()
    if rings:
        for r in rings:
            ax.fill(r[:, 0], r[:, 1], fc=fc, ec=ec, lw=lw, zorder=zorder)
    else:
        g = sca_grid()
        ax.contourf(g['lon'], g['lat'], (~g['mask']).astype(float),
                    levels=[0.5, 1.5], colors=[fc], zorder=zorder)


def land_overlay(ax, model='SCA', glo_land_mask=None, zorder=3):
    """Sandy land on map plots. SCA: mask_rho. GLO: pass glo_land_mask =
    (glon, glat, land_bool) from glo_land(). Shapefile island drawn on top."""
    if model == 'SCA':
        g = sca_grid()
        ax.contourf(g['lon'], g['lat'], (~g['mask']).astype(float),
                    levels=[0.5, 1.5], colors=[SAND], zorder=zorder)
    elif glo_land_mask is not None:
        glon, glat, m = glo_land_mask
        ax.contourf(glon, glat, m.astype(float),
                    levels=[0.5, 1.5], colors=[SAND], zorder=zorder)
    draw_curacao(ax, zorder=zorder + 1)


def glo_land(dsg):
    """(glon, glat, land_bool) from the GLORYS surface NaN mask - the GLORYS
    equivalent of mask_rho (velocities are NaN over land, not zero)."""
    m = np.isnan(dsg['uo'].isel(depth=0, time=0).values)
    return dsg['longitude'].values, dsg['latitude'].values, m


# ---------- location inset (correct aspect, multi-line highlight) ----------
def add_inset(fig, lines, all_lines=None, anchor='ne', width=0.15):
    """Small location map: Curacao (shapefile, sandy) + isobaths; the section(s)
    belonging to THIS figure in red (pass one tuple OR a list of tuples for
    side-by-side figures), all other known lines in grey. Geographic aspect is
    correct. anchor: 'ne','nw','se','sw' corner of the figure."""
    if isinstance(lines, tuple):
        lines = [lines]
    g = sca_grid()
    ex0 = cf.ISLAND_BOX[0] - 0.35; ex1 = cf.ISLAND_BOX[1] + 0.10
    ey0 = cf.ISLAND_BOX[2] - 0.35; ey1 = cf.ISLAND_BOX[3] + 0.10
    for a1, o1, a2, o2 in list(lines) + list((all_lines or {}).values()):
        ex0 = min(ex0, o1 - 0.05, o2 - 0.05); ex1 = max(ex1, o1 + 0.05, o2 + 0.05)
        ey0 = min(ey0, a1 - 0.05, a2 - 0.05); ey1 = max(ey1, a1 + 0.05, a2 + 0.05)
    mlat = np.deg2rad(0.5 * (ey0 + ey1))
    fw, fh = fig.get_size_inches()
    height = width * ((ey1 - ey0) / ((ex1 - ex0) * np.cos(mlat))) * fw / fh
    pad = 0.006
    pos = {'ne': (1 - width - pad, 1 - height - pad),
           'nw': (pad, 1 - height - pad),
           'se': (1 - width - pad, pad),
           'sw': (pad, pad)}[anchor]
    ax = fig.add_axes([pos[0], pos[1], width, height])
    ax.set_in_layout(False)
    ax.set_facecolor('#eaf2fb')
    ax.contour(g['lon'], g['lat'], g['h'], levels=[200, 1000], colors='0.75',
               linewidths=0.3)
    draw_curacao(ax)
    if all_lines:
        for a1, o1, a2, o2 in all_lines.values():
            ax.plot([o1, o2], [a1, a2], '-', color='0.55', lw=0.8, zorder=6)
    for a1, o1, a2, o2 in lines:
        ax.plot([o1, o2], [a1, a2], 'r-', lw=1.7, zorder=7)
        ax.plot(o1, a1, 'r.', ms=4, zorder=7)          # dot = offshore end
    ax.set_xlim(ex0, ex1); ax.set_ylim(ey0, ey1)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color('0.4'); s.set_linewidth(0.6)
    return ax


def caption(fig, text):
    fig.text(0.5, -0.03, text, ha='center', va='top', fontsize=8, wrap=True,
             style='italic')


def coast_locations(dist_km, valid_along):
    from_coast = dist_km[-1] - dist_km
    ok = np.where(valid_along)[0]
    out = [('closest to coast', ok[np.argmin(from_coast[ok])])]
    for off in cf.DIST_OFFSETS:
        if off < dist_km[-1]:
            i = int(np.argmin(np.abs(from_coast - off)))
            out.append((f'{off} km offshore', i))
    return out


def hov_column(rows, time_labels, quantity, vlim, suptitle, savename,
               inset_line=None, all_lines=None, signed=True):
    nt = len(time_labels)
    cmap = cmocean.cm.balance if signed else cmocean.cm.ice_r
    vmin = -vlim if signed else 0
    fig, axes = plt.subplots(len(rows), 1, figsize=(11, 2.4 * len(rows)), sharex=True)
    for ax, (lab, z, vals) in zip(np.atleast_1d(axes), rows):
        pm = ax.pcolormesh(np.arange(nt), z, vals.T, cmap=cmap, vmin=vmin, vmax=vlim,
                           shading='auto')
        ax.set_ylabel('depth [m]', fontsize=8)
        ax.set_title(lab, fontsize=9, loc='left')
        plt.colorbar(pm, ax=ax, label=quantity, pad=0.01)
    step = max(1, nt // 9)
    axes[-1].set_xticks(np.arange(nt)[::step])
    axes[-1].set_xticklabels([time_labels[i][:10] for i in range(0, nt, step)],
                             rotation=30, fontsize=7)
    fig.suptitle(suptitle, fontsize=11)
    if inset_line is not None:
        add_inset(fig, inset_line, all_lines, anchor='ne', width=0.11)
    save(fig, savename)
    return fig


def spectra_column(loc_rows, fs_cpd, mean_lat, suptitle, savename,
                   inset_line=None, all_lines=None):
    from scipy.signal import welch
    f_in = (2 * 2 * np.pi / 86164 * np.sin(np.deg2rad(mean_lat))) / (2 * np.pi) * 86400
    fig, axes = plt.subplots(len(loc_rows), 1, figsize=(9, 2.6 * len(loc_rows)),
                             sharex=True)
    for ax, (lab, series) in zip(np.atleast_1d(axes), loc_rows):
        for nm, s in series.items():
            s = np.asarray(s, float); s = s[np.isfinite(s)]
            if s.size < 16: continue
            fq, P = welch(s - s.mean(), fs=fs_cpd, nperseg=min(128, s.size))
            ax.loglog(fq[1:], P[1:], lw=0.9, label=nm)
        for nm2, per_h in [('M2', 12.42), ('S2', 12.0), ('K1', 23.93), ('O1', 25.82)]:
            ax.axvline(24 / per_h, color='0.75', ls='--', lw=0.6)
        ax.axvline(f_in, color='tab:red', ls=':', lw=1)
        ax.set_title(lab, fontsize=9, loc='left')
        ax.set_ylabel('PSD', fontsize=8); ax.grid(alpha=0.25, which='both')
        if series: ax.legend(fontsize=6, ncol=2)
    axes[-1].set_xlabel('frequency [cycles/day]  (dashed = tides, red dotted = inertial)')
    fig.suptitle(suptitle, fontsize=11)
    if inset_line is not None:
        add_inset(fig, inset_line, all_lines, anchor='ne', width=0.11)
    save(fig, savename)
    return fig


def to_uniform(lon1d, lat1d, *fields):
    """Resample fields onto an exactly-uniform lon/lat grid (streamplot needs it).
    float64 forced: float32 linspace jitter fails matplotlib's spacing check."""
    lon1d = np.asarray(lon1d, dtype=np.float64)
    lat1d = np.asarray(lat1d, dtype=np.float64)
    xu = np.linspace(lon1d[0], lon1d[-1], lon1d.size)
    yu = np.linspace(lat1d[0], lat1d[-1], lat1d.size)
    xf = np.interp(xu, lon1d, np.arange(lon1d.size))
    yf = np.interp(yu, lat1d, np.arange(lat1d.size))
    x0 = np.clip(xf.astype(int), 0, lon1d.size - 2); wx = xf - x0
    y0 = np.clip(yf.astype(int), 0, lat1d.size - 2); wy = yf - y0
    out = []
    for F in fields:
        Fi = (F[np.ix_(y0, x0)] * (1-wx)*(1-wy)[:, None] +
              F[np.ix_(y0, x0+1)] * wx*(1-wy)[:, None] +
              F[np.ix_(y0+1, x0)] * (1-wx)*wy[:, None] +
              F[np.ix_(y0+1, x0+1)] * wx*wy[:, None])
        out.append(Fi)
    return (xu, yu, *out)


def band_mean(f3d, z3d, h2d, band):
    """OVERLAP-weighted mean of f3d (s_rho, ny, nx) over a depth band (a, b) m,
    or 'full'. Each sigma layer contributes the thickness of its overlap with
    the band -> defined EVERYWHERE the band intersects the water column.
    (The old version picked layers whose CENTER fell in the band, which left
    deep-ocean columns empty/white for thin near-surface bands, because there
    the top sigma layer is thicker than the whole band.)"""
    s_rho = sca_grid()['s_rho']; ns = s_rho.size
    e = np.empty(ns + 1)
    e[1:-1] = 0.5 * (s_rho[:-1] + s_rho[1:]); e[0] = -1.0; e[-1] = 0.0
    z_lo = h2d[None] * e[:-1, None, None]      # layer bottoms (negative)
    z_hi = h2d[None] * e[1:, None, None]       # layer tops
    if band == 'full':
        top, bot = 0.0, -np.inf
    else:
        top, bot = -band[0], -band[1]
    ov = np.clip(np.minimum(z_hi, top) - np.maximum(z_lo, bot), 0, None)
    ov = np.where(np.isfinite(f3d), ov, 0.0)
    s = ov.sum(axis=0)
    return (np.nan_to_num(f3d) * ov).sum(axis=0) / np.where(s > 0, s, np.nan)


class RegSampler:
    """Bilinear sampler on a regular (1D lon/lat) grid, any leading dims."""

    def __init__(self, glon, glat, lons_s, lats_s):
        xf = np.interp(lons_s, glon, np.arange(glon.size), left=np.nan, right=np.nan)
        yf = np.interp(lats_s, glat, np.arange(glat.size), left=np.nan, right=np.nan)
        self.ok = np.isfinite(xf) & np.isfinite(yf)
        xf = np.where(self.ok, xf, 0); yf = np.where(self.ok, yf, 0)
        self.x0 = np.clip(xf.astype(int), 0, glon.size - 2)
        self.y0 = np.clip(yf.astype(int), 0, glat.size - 2)
        self.wx = xf - self.x0; self.wy = yf - self.y0

    def __call__(self, F):
        F = np.asarray(F)
        out = (F[..., self.y0, self.x0]*(1-self.wx)*(1-self.wy) +
               F[..., self.y0, self.x0+1]*self.wx*(1-self.wy) +
               F[..., self.y0+1, self.x0]*(1-self.wx)*self.wy +
               F[..., self.y0+1, self.x0+1]*self.wx*self.wy)
        out[..., ~self.ok] = np.nan
        return out


def section_line(p1, p2, npoints=120):
    lat1, lon1 = p1; lat2, lon2 = p2
    lons = np.linspace(lon1, lon2, npoints); lats = np.linspace(lat1, lat2, npoints)
    mlat = np.deg2rad(0.5 * (lat1 + lat2))
    dx = (lons - lon1) * np.cos(mlat) * KM_PER_DEG
    dy = (lats - lat1) * KM_PER_DEG
    dist = np.hypot(dx, dy)
    ex, ey = dx[-1], dy[-1]; L = np.hypot(ex, ey)
    return lons, lats, dist, (-ey / L, ex / L)


class FixedGridInterp:
    """Scattered -> fixed targets, triangulation once (for period matching)."""

    def __init__(self, lon_src, lat_src, lon_t, lat_t):
        from scipy.spatial import Delaunay
        pts = np.column_stack([lon_src.ravel(), lat_src.ravel()])
        tgt = np.column_stack([lon_t.ravel(), lat_t.ravel()])
        self.shape_t = lon_t.shape
        tri = Delaunay(pts)
        s = tri.find_simplex(tgt); self.inside = s >= 0
        s_ = np.clip(s, 0, None)
        T = tri.transform[s_, :2]; r = tgt - tri.transform[s_, 2]
        b = np.einsum('nij,nj->ni', T, r)
        self.w = np.column_stack([b, 1 - b.sum(1)])
        self.verts = tri.simplices[s_]

    def __call__(self, v2d):
        vals = v2d.ravel()[self.verts]
        out = (vals * self.w).sum(1)
        out[~self.inside] = np.nan
        out[np.any(~np.isfinite(vals), 1)] = np.nan
        return out.reshape(self.shape_t)
