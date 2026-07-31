'''
SCARIBOS section analysis (SCA_07_*), for each period x each SCA section:
  - period-MEAN cross-section (normal velocity, full sigma resolution)
  - hovmoller column (config.SCA_HOV_QUANTITY, default SPEED): top = averaged
    across the section, below = at closest / 5 / 10 / 20 km from the coast
  - spectra column per location: depth-avg + nearest layers to 0/100/200/300/
    600/800 m (skipped where the water is shallower)
Sections are extracted with extract_period (multi-file safe) and CACHED in
cache/ per (section, period) - reruns are instant. Inset maps show the line.
'''
#%% imports
import hashlib
import numpy as np
import matplotlib.pyplot as plt
import cmocean
import config as cf
import tools as tl
import section_tools as st

NPOINTS = 200
QUANT = cf.SCA_HOV_QUANTITY

g = tl.sca_grid()
ds0 = st.open_scaribos(g['first_file'])

def get_stack(line, period, component):
    a1, o1, a2, o2 = line
    sec = st.SectionExtractor(ds0, a1, o1, a2, o2, npoints=NPOINTS, verbose=False)
    key = f'{line}_{NPOINTS}_{component}_{period}_{cf.STRIDE_HOURS}'
    tg = hashlib.md5(key.encode()).hexdigest()[:8]
    cache = str(cf.CACHE / f'sec_{component}_{tg}.npz')
    stack, labels = sec.extract_period(str(cf.SCARIBOS_DIR), None, period[0], period[1],
                                       stride_hours=cf.STRIDE_HOURS,
                                       component=component, cache_file=cache)
    return sec, stack, labels

#%% loop
for period in cf.PERIODS:
    for nm, line in cf.SCA_SECTIONS.items():
        # ---- mean section (normal velocity)
        sec, st_n, labels = get_stack(line, period, 'normal')
        fig, ax, pm = st.plot_section(
            sec, np.nanmean(st_n, 0), vlim=0.8,
            title=f'SCARIBOS {nm}: normal velocity (+ = left of offshore->coast)\n'
                  f'TIME-MEAN {labels[0]} to {labels[-1]} ({len(labels)} steps)',
            clabel='normal velocity [m/s]')
        tl.add_inset(fig, line, cf.SCA_SECTIONS)
        tl.save(fig, f'SCA_07_meansection_{nm}_{cf.tag(period)}'); plt.show()

        # ---- hovmoller column
        if QUANT == 'speed':
            sec, stack, labels = get_stack(line, period, 'speed')
            signed = False; qlab = 'speed [m/s]'; vlim = 0.8
        else:
            stack = st_n; signed = True
            qlab = 'normal velocity [m/s]'; vlim = 0.8
        valid_along = np.isfinite(stack[0, -1])
        locs = tl.coast_locations(sec.dist_km, valid_along)
        zavg = np.nanmean(sec.depth, axis=1)
        rows = [('AVERAGE across the whole section', zavg, np.nanmean(stack, axis=2))]
        rows += [(lab, sec.depth[:, i], stack[:, :, i]) for lab, i in locs]
        tl.hov_column(rows, labels, qlab, vlim,
                      f'SCARIBOS {nm}: {QUANT} hovmollers (every {cf.STRIDE_HOURS} h), '
                      f'{labels[0]} to {labels[-1]}',
                      f'SCA_07_hovmoller_{nm}_{cf.tag(period)}',
                      inset_line=line, all_lines=cf.SCA_SECTIONS, signed=signed)
        plt.show()

        # ---- spectra column (speed)
        sec, sp, labels = get_stack(line, period, 'speed')
        loc_rows = []
        for lab, i in locs:
            depth_loc = sec.depth[:, i]
            series = {'depth avg': np.nanmean(sp[:, :, i], axis=1)}
            for dtar in cf.SPEC_DEPTHS:
                if abs(depth_loc.min()) < dtar: continue    # water too shallow here
                k = int(np.argmin(np.abs(-depth_loc - dtar)))
                series[f'~{-depth_loc[k]:.0f} m'] = sp[:, k, i]
            loc_rows.append((lab, series))
        tl.spectra_column(loc_rows, fs_cpd=24.0 / cf.STRIDE_HOURS,
                          mean_lat=np.mean(sec.lats),
                          suptitle=f'SCARIBOS {nm}: speed spectra per location, '
                                   f'{labels[0]} to {labels[-1]}',
                          savename=f'SCA_07_spectra_{nm}_{cf.tag(period)}',
                          inset_line=line, all_lines=cf.SCA_SECTIONS)
        plt.show()
print('Done.')

# %%
