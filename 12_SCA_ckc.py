'''
CURACAO - KLEIN CURACAO channel (SCA_12_CKC_*). The SCA04ckc section spans the
channel between Curacao's SE tip and Klein Curacao (offshore/KC side -> Curacao).
Per period:
  - TIME-MEAN section of normal velocity (= flow THROUGH the channel) + speed
  - hovmoller column (speed): channel average + closest / offsets from Curacao
  - animation of the channel section (normal velocity)
  - time series of the channel-integrated transport (how much water passes
    through, in Sverdrup-like m^3/s) with its spectrum (tides/inertial marked)
Everything extracted with extract_period, cached in cache/. Inset shows the line.
'''
#%% imports
import hashlib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import cmocean
import config as cf
import tools as tl
import section_tools as st

NAME, LINE = list(cf.CKC_SECTION.items())[0]
NPOINTS = 120
g = tl.sca_grid()
ds0 = st.open_scaribos(g['first_file'])

def get(component, period):
    a1, o1, a2, o2 = LINE
    sec = st.SectionExtractor(ds0, a1, o1, a2, o2, npoints=NPOINTS, verbose=False)
    key = f'{LINE}_{NPOINTS}_{component}_{period}_{cf.STRIDE_HOURS}'
    tg = hashlib.md5(key.encode()).hexdigest()[:8]
    stack, labels = sec.extract_period(str(cf.SCARIBOS_DIR), None, period[0], period[1],
                                       stride_hours=cf.STRIDE_HOURS,
                                       component=component,
                                       cache_file=str(cf.CACHE / f'sec_{component}_{tg}.npz'))
    return sec, stack, labels

#%% loop periods
for period in cf.PERIODS:
    ptag = cf.tag(period)
    sec, sn, labels = get('normal', period)
    _, sp, _ = get('speed', period)
    nt = sn.shape[0]

    # ---- mean sections (normal + speed side by side)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    X = np.tile(sec.dist_km, (sec.ns, 1))
    ymin = -1.05 * np.nanmax(sec.h_sec)
    for ax, F, cmap, vmin, vmax, ttl in [
            (axes[0], np.nanmean(sn, 0), cmocean.cm.balance, -0.6, 0.6,
             'normal velocity (+ = left of KC->Curacao = NW-ward)'),
            (axes[1], np.nanmean(sp, 0), cmocean.cm.ice_r, 0, 0.8, 'speed')]:
        pm = ax.pcolormesh(X, sec.depth, F, cmap=cmap, vmin=vmin, vmax=vmax,
                           shading='auto', rasterized=True)
        ax.fill_between(sec.dist_km, -sec.h_sec, ymin, color='grey', alpha=0.7, zorder=3)
        ax.set_ylim([ymin, 0]); ax.set_xlim([sec.dist_km[0], sec.dist_km[-1]])
        ax.set_xlabel('Klein Curacao -> Curacao [km]'); ax.set_title(ttl, fontsize=9)
        plt.colorbar(pm, ax=ax, shrink=0.85, label='[m/s]')
    axes[0].set_ylabel('depth [m]')
    fig.suptitle(f'{NAME}: TIME-MEAN {labels[0]} to {labels[-1]} ({nt} steps)')
    tl.add_inset(fig, LINE, {**cf.SCA_SECTIONS, **cf.CKC_SECTION})
    tl.save(fig, f'SCA_12_CKC_meansection_{ptag}'); plt.show()

    # ---- hovmoller column (speed)
    valid = np.isfinite(sp[0, -1])
    locs = tl.coast_locations(sec.dist_km, valid)
    zavg = np.nanmean(sec.depth, axis=1)
    rows = [('AVERAGE across the channel', zavg, np.nanmean(sp, axis=2))]
    rows += [(lab.replace('coast', 'Curacao'), sec.depth[:, i], sp[:, :, i])
             for lab, i in locs]
    tl.hov_column(rows, labels, 'speed [m/s]', 0.8,
                  f'{NAME}: speed hovmollers (every {cf.STRIDE_HOURS} h), '
                  f'{labels[0]} to {labels[-1]}',
                  f'SCA_12_CKC_hovmoller_{ptag}', inset_line=LINE,
                  all_lines={**cf.SCA_SECTIONS, **cf.CKC_SECTION}, signed=False)
    plt.show()

    # ---- channel transport time series + spectrum
    dxs = np.gradient(sec.dist_km) * 1000                      # m
    dzs = np.gradient(sec.s_rho)[:, None] * sec.h_sec[None, :]  # m
    Q = np.nansum(sn * (dzs * dxs)[None], axis=(1, 2)) / 1e6    # Sv
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
    axes[0].plot(np.arange(nt), Q, lw=1)
    axes[0].axhline(0, color='k', lw=0.7)
    step = max(1, nt // 8)
    axes[0].set_xticks(np.arange(nt)[::step])
    axes[0].set_xticklabels([labels[i][:10] for i in range(0, nt, step)],
                            rotation=30, fontsize=7)
    axes[0].set_ylabel('transport through channel [Sv]'); axes[0].grid(alpha=0.3)
    axes[0].set_title(f'channel transport (+ = NW-ward), every {cf.STRIDE_HOURS} h',
                      fontsize=9)
    from scipy.signal import welch
    fq, P = welch(Q - np.nanmean(Q), fs=24.0 / cf.STRIDE_HOURS, nperseg=min(128, nt))
    axes[1].loglog(fq[1:], P[1:], lw=1)
    for nm2, per_h in [('M2', 12.42), ('S2', 12.0), ('K1', 23.93), ('O1', 25.82)]:
        axes[1].axvline(24/per_h, color='0.7', ls='--', lw=0.7)
    f_in = (2*2*np.pi/86164*np.sin(np.deg2rad(np.mean(sec.lats))))/(2*np.pi)*86400
    axes[1].axvline(f_in, color='tab:red', ls=':', lw=1)
    axes[1].set_xlabel('frequency [cpd]'); axes[1].set_ylabel('PSD')
    axes[1].set_title('transport spectrum (dashed = tides, red = inertial)', fontsize=9)
    axes[1].grid(alpha=0.25, which='both')
    fig.suptitle(f'{NAME}: water transport through the Curacao - Klein Curacao channel, '
                 f'{labels[0]} to {labels[-1]}')
    tl.save(fig, f'SCA_12_CKC_transport_{ptag}'); plt.show()

    # ---- animation
    fig, ax = plt.subplots(figsize=(9, 5.5))
    pm = ax.pcolormesh(X, sec.depth, sn[0], cmap=cmocean.cm.balance,
                       vmin=-0.6, vmax=0.6, shading='auto', rasterized=True)
    ax.fill_between(sec.dist_km, -sec.h_sec, ymin, color='grey', alpha=0.7, zorder=3)
    ax.set_ylim([ymin, 0]); ax.set_xlim([sec.dist_km[0], sec.dist_km[-1]])
    ax.set_xlabel('Klein Curacao -> Curacao [km]'); ax.set_ylabel('depth [m]')
    plt.colorbar(pm, ax=ax, label='normal velocity [m/s]')
    title = ax.set_title('')
    tl.add_inset(fig, LINE, {**cf.SCA_SECTIONS, **cf.CKC_SECTION})

    def upd(i):
        pm.set_array(sn[i].ravel())
        title.set_text(f'{NAME}: SNAPSHOT at {labels[i]} ({i+1}/{nt})')
        return pm, title

    upd(0)
    tl.save_anim(FuncAnimation(fig, upd, frames=nt, blit=False),
                 f'SCA_12_CKC_anim_{ptag}')
    plt.close(fig)
print('Done.')

# %%
