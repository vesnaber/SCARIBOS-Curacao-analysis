'''
SCARIBOS cross-section animation (SCA_09_*): the three SCA sections SIDE BY SIDE
(normal velocity vs distance and depth), one frame per extracted timestep, per
period. Reuses the 07 caches - if 07 ran, this starts instantly.
Titles state the exact snapshot time; inset shows the lines.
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

NPOINTS = 200
VLIM = 0.8
g = tl.sca_grid()
ds0 = st.open_scaribos(g['first_file'])

for period in cf.PERIODS:
    data = {}
    for nm, line in cf.SCA_SECTIONS.items():
        a1, o1, a2, o2 = line
        sec = st.SectionExtractor(ds0, a1, o1, a2, o2, npoints=NPOINTS, verbose=False)
        key = f'{line}_{NPOINTS}_normal_{period}_{cf.STRIDE_HOURS}'
        tg = hashlib.md5(key.encode()).hexdigest()[:8]
        stack, labels = sec.extract_period(str(cf.SCARIBOS_DIR), None,
                                           period[0], period[1],
                                           stride_hours=cf.STRIDE_HOURS,
                                           component='normal',
                                           cache_file=str(cf.CACHE / f'sec_normal_{tg}.npz'))
        data[nm] = (sec, stack)
    nt = min(s.shape[0] for _, s in data.values())

    fig, axes = plt.subplots(1, len(data), figsize=(6*len(data), 5), sharey=False)
    pms = {}
    for ax, (nm, (sec, stack)) in zip(np.atleast_1d(axes), data.items()):
        X = np.tile(sec.dist_km, (sec.ns, 1))
        pms[nm] = ax.pcolormesh(X, sec.depth, stack[0], cmap=cmocean.cm.balance,
                                vmin=-VLIM, vmax=VLIM, shading='auto', rasterized=True)
        ymin = -1.05 * np.nanmax(sec.h_sec)
        ax.fill_between(sec.dist_km, -sec.h_sec, ymin, color='grey', alpha=0.6, zorder=3)
        ax.set_ylim([ymin, 0]); ax.set_xlim([sec.dist_km[0], sec.dist_km[-1]])
        ax.set_xlabel('offshore -> coast [km]'); ax.set_title(nm, fontsize=10)
    np.atleast_1d(axes)[0].set_ylabel('depth [m]')
    plt.colorbar(pms[nm], ax=axes, shrink=0.85,
                 label='normal velocity [m/s] (+ = left of offshore->coast)')
    sup = fig.suptitle('')
    tl.add_inset(fig, list(cf.SCA_SECTIONS.values()), cf.SCA_SECTIONS,
                 anchor='nw', width=0.09)

    def upd(i):
        for nm2, (sec2, stack2) in data.items():
            pms[nm2].set_array(stack2[i].ravel())
        sup.set_text(f'SCARIBOS sections, SNAPSHOT at {labels[i]} '
                     f'({i+1}/{nt}, every {cf.STRIDE_HOURS} h)')
        return tuple(pms.values()) + (sup,)

    upd(0)
    tl.save_anim(FuncAnimation(fig, upd, frames=nt, blit=False),
                 f'SCA_09_sections_sidebyside_{cf.tag(period)}')
    plt.close(fig)
print('Done.')

# %%
