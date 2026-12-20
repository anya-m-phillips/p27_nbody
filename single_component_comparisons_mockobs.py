#--------------------------------------------------------------#
#  single-component dispersions of mock-observed GD-1 samples:  #
#  noise resampling + the Jarvis+26 thin-stream comparison.     #
#--------------------------------------------------------------#
# what's left here (GD-1, `survey` noise = gmm.py's noise case of that name; 'desi' in the file):
#   - NOISE RESAMPLING of the single-component widths: gmm.py's noisy sample for `survey`, both binary treatments,
#     50 fresh noise draws from the saved 1 sd errors, one gaussian per dimension with x_err.
#     -> data/noise_resampling/<survey>_noise_1comp_resampled_n<n_resample>.fits (also read by appendix.py's A5)
#   - the single-component comparison figure: Jarvis+26 thin-stream box + the resampled widths vs rvir0.
#     -> plots/jarvis_comparison_single_component[_with_errs].pdf
#
# moved to appendix.py (11 Dec 2026): the multi-epoch / sigma_binary experiment (likelihood, mock RVs, the
#   f_repeat scan and its plots: section B there), the mock catalogs for Jake Nibauer and every NUTS cell (section A
#   and the extras in D), and the version of the figure below with the Nibauer+26-like point and the Via
#   "rejecting variables" series (A5).
# %%
import sys
repo_path = "/n/home02/amphillips/p27_nbody"
script_path = repo_path+"/scripts"
sys.path.append(script_path)

import os
import pickle
import numpy as np
from scipy.optimize import minimize
import astropy.units as u
from astropy.table import Table
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.style.use(script_path+'/vedant.mplstyle')

from tqdm import tqdm
import PETAR_ANALYSIS_FUNCTIONS as paf
from gmm import pack_params, unpack_params, nll_flat, noisy_selection, jarvis_ontrack, random_n, N_jarvis_members

# %%
datapath = '/n/netscratch/conroy_lab/Lab/amphillips/p27_data_dicts/'
table_path = repo_path+"/data/gmm_tables/"
plot_path = repo_path+"/plots/"

rvirs = [0.75, 1.5, 3, 6] #<-- also the grid's rvir_index order (0-3)

### which survey: RV errors + RV selection, exactly as gmm.py's noise case of the same name
survey = 'desi'         #<-- 'desi':    rverr_desi (Jarvis+26 V_ERRs by rank to the 679 brightest in catalog G); Jarvis+26 on-track
                        #               cuts, then a random N_jarvis_members = 608 of those (gmm.noisy_selection).
                        #    'via':     rverr_via (viamock, 1 hr / 1 exposure); rverr < 5 (~1578 GD-1 stars, the whole catalog).
                        #    'via10hr': rverr_via10hr (10 hr / 10 exposures); rverr < 5. same stars as 'via' (see readme).
                        #    both: good Gaia PMs (pm_err < 0.5 mas/yr), catalog-matched.
                        #    (there's no via10hr gmm.py table, so the figure's check against it fails for 'via10hr'.)

# %%
def fit_one_component(x, xe, sb=None):
    """
    single gaussian, Powell on nll_flat (min_components=1), as in gmm.py's BIC_one fit.
    x  : (N, K) data; xe : (N, K) 1 sd errors or None
    sb : optional fixed sigma_binary array, broadcastable to x's shape (gmm.binary_excess_array)
    returns mu, sigma (K-vectors; sigma intrinsic, i.e. deconvolved with xe and sb)
    """
    theta0 = pack_params(np.array([]), np.zeros((1, x.shape[1])), x.std(axis=0)[None, :])
    res = minimize(nll_flat, x0=theta0, args=(x, 1, xe, sb), method='Powell',
                    options={'maxiter': 100000, 'maxfev': 100000})
    _, mu, sig = unpack_params(res.x, K=x.shape[1], min_components=1)
    return mu[0], sig[0]

# %%
#-------------------------------------------------------#
#   NOISE RESAMPLING of the single-component widths drawn in the Jarvis figure below
#-------------------------------------------------------#
# the <survey>_noise_{CoM,binaries} tables' S_1comp are ONE noise realization (the draw saved in the pickles).
#   here: for each GD-1 rvir0 and both binary treatments, the stars of gmm.py's `use` for noise=survey before its
#   on-track cut (that part depends only on the catalog photometry), with n_resample fresh noise draws from the
#   saved 1 sd errors:
#     v_gsr       ~ N(0, rverr_<survey>)
#     pm_phi1/2   ~ N(0, pm_err_gaia), -> v_phi1/2 with the CoM distances (as gmm.py)
#     phi2        ~ N(0, pygaia DR3 position error / sqrt 2 at the catalog mG) (as final_datasets.survey_noise)
#   then each draw makes its own on-track cut on its observed residuals, as gmm.noisy_selection does for the saved
#   draw (ontrack_keep): 'desi' the Jarvis+26 cuts (|phi2| < 6 deg, |pm_phi1|, |pm_phi2| < 2 mas/yr, |v_gsr| < 30 km/s)
#   and then a random N_jarvis_members = 608 of those (a fresh random pick each draw), so N_fit = 608 every draw
#   (N_ontrack = how many passed the cut);
#   'via' |v_gsr| < 30 km/s only, so N_fit varies a little between draws (N_pre = before the cut);
#   and each is fit with one gaussian, x_err = those same errors (phi2: the position error; gmm.py uses 0 there,
#   ~1e-5 deg, no difference). one diagonal gaussian is separable, so each dimension is fit on its own (1D Powell,
#   = gmm.py's 4D S_1comp, and more robust). check: the saved draw is refit too, with its own on-track cut
#   (S_1comp_saved, N_fit_saved), and should match the table's S_1comp.
# output: data/noise_resampling/<survey>_noise_1comp_resampled_n<n_resample>.fits, one row per
#   (Rvir0, include_binaries, draw): S_1comp / M_1comp (4-vectors in resamp_keys order), N_fit, N_ontrack, N_pre,
#   S_1comp_saved, N_fit_saved.
#   read by the Jarvis figure below (median and 5-95% over draws). ~1 min.
from pygaia.errors.astrometric import total_position_uncertainty
n_resample = 50
resamp_seed = 2027 #<-- default_rng([resamp_seed, rvir_index, include_binaries])
resamp_keys = ['phi2', 'v_phi1', 'v_phi2', 'v_gsr'] #<-- gmm.py's keys, same order as its S_1comp
resamp_dir = repo_path+"/data/noise_resampling/"
resamp_file = resamp_dir+"%s_noise_1comp_resampled_n%i.fits" % (survey, n_resample)
rerun_resampling = False #<-- True: redo it even if resamp_file exists

vgsr_ontrack_max = 30. #<-- km/s: the on-track cut on the OBSERVED v_gsr, as gmm.noisy_selection (Jarvis+26)

def gmm_noisy_selection(dd, survey, sfx, ontrack=True):
    """
    gmm.py's `use` for noise=survey (gmm.noisy_selection), full length. ontrack=False leaves out the
    on-track cut (and, for desi, the random-N_jarvis_members step), which depend on the noise draw:
    the pre-noise pool, to which each fresh draw applies its own cut (ontrack_keep).
    """
    return noisy_selection(dd, survey, sfx, ontrack=ontrack)

def ontrack_keep(x_obs, x_true, pm_true, pm_per_vphi, rng=None):
    """
    one draw's on-track cut on the pool's observed x (resamp_keys order), as gmm.noisy_selection:
    'desi' jarvis_ontrack and then a random N_jarvis_members (gmm.random_n with `rng`; None = its fixed
    default, which picks the same stars noisy_selection does); otherwise |v_gsr| < 30 km/s.
    the PM cut is on the true PM residuals pm_true (N, 2) [mas/yr] + this draw's PM noise, i.e. the
    v_phi noise (x_obs - x_true) times pm_per_vphi [(mas/yr) per (km/s)]. (not x_obs * pm_per_vphi: the
    straightened v_phi residual is (pm x d)_star - (pm x d)_orbit, not Δpm x d; they differ by the bulk pm x
    the star's distance offset from the track, up to ~0.4 mas/yr.)
    returns (keep, n passing the on-track cut).
    """
    if survey != 'desi':
        keep = np.abs(x_obs[:, -1]) < vgsr_ontrack_max
        return keep, int(keep.sum())
    pm_obs = pm_true + (x_obs[:, 1:3] - x_true[:, 1:3]) * pm_per_vphi[:, None]
    observed = {'phi2': x_obs[:, 0], 'pm_phi1': pm_obs[:, 0], 'pm_phi2': pm_obs[:, 1], 'v_gsr': x_obs[:, 3]}
    return random_n(jarvis_ontrack(observed), N_jarvis_members, rng)

def fit_widths_separable(x, xe):
    """one gaussian per column (fit_one_component in 1D); returns mu, sigma (K-vectors)."""
    out = [fit_one_component(x[:, [k]], xe[:, [k]]) for k in range(x.shape[1])]
    return np.array([o[0][0] for o in out]), np.array([o[1][0] for o in out])

if rerun_resampling or not os.path.exists(resamp_file):
    os.makedirs(resamp_dir, exist_ok=True)
    resamp_rows = []
    for rvir_index, rvir in enumerate(rvirs):
        with open(datapath+"gd1_%.2f.pickle" % rvir, 'rb') as handle:
            dd = pickle.load(handle)
        dist_km = dd['coords_obs'].distance.to(u.km).value
        mas_yr_to_rad_s = (1*u.mas/u.yr).to(u.radian/u.s).value
        for include_binaries in [False, True]:
            sfx = '_primaries' if include_binaries else ''
            use = gmm_noisy_selection(dd, survey, sfx, ontrack=False) #<-- pre-noise; the on-track cut is per draw
            use_saved = gmm_noisy_selection(dd, survey, sfx)[use]     #<-- gmm.py's sample = the saved draw's on-track cut
            sc = dd['sc_straighter'+sfx]
            nd = dd['noise_catalog_photometry'+sfx]
            x_true = np.column_stack([sc[k][use] for k in resamp_keys])

            # 1 sd errors, (n_fit, 4) in resamp_keys order
            pos_err_deg = ((total_position_uncertainty(dd['catalog_photometry'+sfx]['mG'][use], 'dr3') / np.sqrt(2))
                           * u.microarcsecond).to(u.deg).value
            pm_err_masyr = nd['pm_err_gaia'][use]*(u.microarcsecond/u.yr).to(u.mas/u.yr)
            vphi_err = dist_km[use] * pm_err_masyr * mas_yr_to_rad_s
            xe = np.column_stack([pos_err_deg, vphi_err, vphi_err, nd['rverr_'+survey][use]])
            if not np.all(np.isfinite(xe)):
                raise ValueError("gd1 %.2f %s: %i non-finite errors" % (rvir, sfx, np.sum(~np.isfinite(xe))))

            # the saved draw, as gmm.py adds it (check against the table's S_1comp)
            saved = np.column_stack([nd['phi2'][use],
                                     dist_km[use] * nd['pm_phi1'][use] * mas_yr_to_rad_s,
                                     dist_km[use] * nd['pm_phi2'][use] * mas_yr_to_rad_s,
                                     nd['v_gsr_'+survey][use]])
            x_saved = x_true + saved
            pm_per_vphi = 1. / (dist_km[use] * mas_yr_to_rad_s) #<-- mas/yr per km/s
            pm_true = np.column_stack([sc['pm_phi1'][use], sc['pm_phi2'][use]]) #<-- true PM residuals, mas/yr
            if not np.array_equal(use_saved, ontrack_keep(x_saved, x_true, pm_true, pm_per_vphi)[0]):
                raise ValueError("gd1 %.2f %s: gmm.noisy_selection's sample doesn't match this script's on-track cut on the saved draw"
                                 % (rvir, sfx))
            _, sig_saved = fit_widths_separable(x_saved[use_saved], xe[use_saved])
            n_fit_saved = int(use_saved.sum())

            rng_rs = np.random.default_rng([resamp_seed, rvir_index, int(include_binaries)])
            rng_sub = np.random.default_rng([resamp_seed, rvir_index, int(include_binaries), 1]) #<-- desi: which 608, per draw (own generator, so the noise draws don't depend on it)
            for d in tqdm(range(n_resample), desc='%.2f pc, %s' % (rvir, 'binaries' if include_binaries else 'CoM')):
                x_obs = x_true + rng_rs.normal(0., xe) #<-- fresh draw in every dimension (phi2, v_phi1, v_phi2, v_gsr)
                keep, n_ontrack = ontrack_keep(x_obs, x_true, pm_true, pm_per_vphi, rng_sub) #<-- this draw's own on-track cut (+ desi: a random 608)
                if survey == 'desi' and n_ontrack < N_jarvis_members:
                    print("gd1 %.2f %s draw %i: only %i stars pass the on-track cut (< %i)" % (rvir, sfx, d, n_ontrack, N_jarvis_members))
                mu_d, sig_d = fit_widths_separable(x_obs[keep], xe[keep])
                resamp_rows.append({'orbit': 'gd1', 'Rvir0': rvir, 'include_binaries': include_binaries,
                                    'draw': d, 'N_fit': int(keep.sum()), 'N_ontrack': n_ontrack, 'N_pre': len(keep), 'M_1comp': mu_d,
                                    'S_1comp': sig_d, 'S_1comp_saved': sig_saved, 'N_fit_saved': n_fit_saved})
    t_rs = Table(rows=resamp_rows)
    t_rs.meta['KEYS'] = ','.join(resamp_keys)
    t_rs.meta['SURVEY'] = survey
    t_rs.meta['NDRAW'] = n_resample
    t_rs.meta['SEED'] = resamp_seed
    t_rs.meta['SAMPLE'] = 'gmm.py noise=%s use mask, CoM (sfx="") or binaries (sfx="_primaries")' % survey
    t_rs.meta['VONTRACK'] = vgsr_ontrack_max
    t_rs.meta['NMEMBERS'] = N_jarvis_members if survey == 'desi' else -1
    t_rs.meta['COMMENTS'] = ['fresh noise draws from the saved 1 sd errors; one gaussian per dimension with x_err',
                             'phi2 error = pygaia DR3 position error / sqrt 2 at the catalog mG',
                             'on-track cut applied per draw, as gmm.noisy_selection: N_pre stars before, N_ontrack pass it, N_fit fit',
                             'desi: |phi2|<6 deg, |pm_phi1|,|pm_phi2|<2 mas/yr, |v_gsr|<VONTRACK, then a random NMEMBERS of those',
                             'via: |v_gsr| < VONTRACK only (N_ontrack = N_fit)']
    t_rs.write(resamp_file, overwrite=True)
    print("wrote", resamp_file)

t_rs = Table.read(resamp_file, format='fits')

def resampled_widths(include_binaries, q=(5, 50, 95)):
    """(rvirs, percentiles over draws (len(q), n_rvir, 4)) of S_1comp, for one binary treatment, rvir0 ascending."""
    t = t_rs[t_rs['include_binaries'] == include_binaries]
    rr = np.unique(t['Rvir0'])
    return rr, np.array([np.percentile(t['S_1comp'][t['Rvir0'] == r], q, axis=0) for r in rr]).transpose(1, 0, 2)

# check: the saved draw's refit vs the gmm.py table, and the resampled median / 5-95%
for include_binaries in [False, True]:
    t_chk = Table.read(table_path+"%s_noise_%s.fits" % (survey, 'binaries' if include_binaries else 'CoM'), format='fits')
    t_chk = t_chk[t_chk['orbit'] == 'gd1']
    rr, (lo, med, hi) = resampled_widths(include_binaries)
    for k, r in enumerate(rr):
        row = t_rs[(t_rs['include_binaries'] == include_binaries) & (t_rs['Rvir0'] == r)][0]
        S_tab = t_chk['S_1comp'][np.isclose(t_chk['Rvir0'], r)][0]
        n_draw = t_rs['N_fit'][(t_rs['include_binaries'] == include_binaries) & (t_rs['Rvir0'] == r)]
        print("%-8s %.2f pc N=%i (saved draw; %i-%i over draws, of %i) | phi2: table %.4f, saved refit %.4f, resampled %.4f [%.4f, %.4f] | "
              "v_gsr: table %.3f, saved refit %.3f, resampled %.3f [%.3f, %.3f]"
              % ('binaries' if include_binaries else 'CoM', r, row['N_fit_saved'], n_draw.min(), n_draw.max(), row['N_pre'],
                 S_tab[0], row['S_1comp_saved'][0],
                 med[k, 0], lo[k, 0], hi[k, 0], S_tab[-1], row['S_1comp_saved'][-1], med[k, -1], lo[k, -1], hi[k, -1]))

# %%
#-------------------------------------------------------#
#   A FINAL FIG THAT JUST HAS THE JARVIS BOX FOR THE THIN STREAM AND THE SINGLE COMPONENT FITS WITH `survey` NOISE
#   (moved here from results.py, 15 Nov). GD-1, <survey>_noise_binaries table, S_1comp = one gaussian fit
#   to the survey-selected stars (desi: a random 608 of those that pass the Jarvis+26 on-track cuts), with binary orbital motion in the RVs. joined in
#   rvir0 order, marker size = rvir0. (there's no via10hr gmm.py table, so survey='via10hr' fails here.)
#   (the version with the Nibauer+26-like point and the Via "rejecting variables" series is appendix.py's A5.)
show_CoM = True #<-- also draw <survey>_noise_CoM's S_1comp (same selection idea, CoM RVs, i.e. no binary motion)
add_errbars = False
show_noiseless_thin = False #<-- also draw the THIN component (S_ts) of the noiseless two-component fit, for comparison
noiseless_thin_case = "noiseless_CoM" #<-- or "noiseless_binaries" (thin sigma_vgsr ~0.05 km/s higher)

### jarvis+26 published thin stream (as hardcoded at the top of results.py's summary figure)
jarvis_svgsr_ts = 2.49
jarvis_svgsr_ts_err = 0.28
jarvis_sphi2_ts = 0.23
jarvis_sphi2_ts_err = 0.01

def size_from_rvir(r):
    return 60*(np.asarray(r, dtype=float)/0.75)**0.7 # 60 -> ~250 pt^2 from 0.75 -> 6 pc

def gd1_color_from_results():
    """
    results.py's gd1_color: its palette (ccc) is handed out to the orbits in order of orbital
    phase, (r_now - r_peri)/(r_apo - r_peri). same orbit integration, so the colour matches.
    """
    lm_colors, hm_colors, _ = paf.define_simcolors()
    ccc = (hm_colors[:-1] + lm_colors[::-1])[:-1][1:][::-1] #<-- reversed, as in results.py
    prog_tab = Table.read(repo_path+'/data/FINAL_ics_nolmc.csv')
    orbits = np.array(['gd1','aau','pa5','jet','c19'])
    phases = []
    for orbit in orbits:
        pr = prog_tab[prog_tab['name']==orbit]
        disp = [pr['x'][0], pr['y'][0], pr['z'][0], pr['vx'][0], pr['vy'][0], pr['vz'][0]]
        orbit_obj = paf.integrate_prog_orbit(disp, steps=10000, dt=1*u.Myr)
        peri = orbit_obj.pericenter().to(u.kpc).value
        apo = orbit_obj.apocenter().to(u.kpc).value
        phases.append((np.sqrt(np.sum(np.square(disp[:3]))) - peri) / (apo - peri))
    reordered = np.argsort(phases)
    return ccc[list(orbits[reordered]).index('gd1')]

gd1_color = gd1_color_from_results()

# the single-component widths: median over the n_resample noise draws of the cell above (needs t_rs / resampled_widths;
#   run that cell first), error bars = 5-95% over the draws. (until 11 Dec these were the one saved draw,
#   <survey>_noise_{binaries,CoM}.fits' S_1comp.) columns in resamp_keys order, so [:,0] = phi2, [:,-1] = v_gsr.
show_resample_errbars = True #<-- the 5-95% bars (in sigma_phi2 they're ~0: Gaia position errors are ~1e-5 deg)
rs_rvir_bin, (rs_lo_bin, rs_med_bin, rs_hi_bin) = resampled_widths(True)
rs_rvir_com, (rs_lo_com, rs_med_com, rs_hi_com) = resampled_widths(False)

def resample_errorbar(rr, lo, med, hi, **kw):
    if show_resample_errbars:
        ax.errorbar(med[:,0], med[:,-1], xerr=[med[:,0] - lo[:,0], hi[:,0] - med[:,0]],
                    yerr=[med[:,-1] - lo[:,-1], hi[:,-1] - med[:,-1]],
                    fmt='none', elinewidth=1.5, capsize=3, zorder=3, **kw)

fig, ax = plt.subplots()

# jarvis+26 published thin stream, and this model fit to their data (as in the panel above)
ax.add_patch(Rectangle((jarvis_sphi2_ts-jarvis_sphi2_ts_err, jarvis_svgsr_ts-jarvis_svgsr_ts_err),
                       2*jarvis_sphi2_ts_err, 2*jarvis_svgsr_ts_err,
                       color='k', alpha=0.1, lw=0, zorder=0, label='GD-1 thin stream\nfrom Jarvis+26'))
# ax.plot(t_jarvis_fit['S_ts'][0], t_jarvis_fit['S_ts'][-1], marker='x', ls='--', color='k', markersize=10,
#         lw=1, zorder=6, label='This model fit to Jarvis+26 data')

# noise, with binaries, one component: open grey circles, as they were on the panel above
resample_errorbar(rs_rvir_bin, rs_lo_bin, rs_med_bin, rs_hi_bin, ecolor='k', alpha=0.5)
ax.plot(rs_med_bin[:,0], rs_med_bin[:,-1], color='k', ls=':', lw=1, zorder=3, alpha=0.5)
ax.scatter(rs_med_bin[:,0], rs_med_bin[:,-1], marker='o',
           s=size_from_rvir(rs_rvir_bin),
           color='none', edgecolor='k', lw=1.5, zorder=4, alpha=0.5)#,
        #    label='DESI-like noise, with binaries;\nsingle component')

if show_CoM:
    resample_errorbar(rs_rvir_com, rs_lo_com, rs_med_com, rs_hi_com, ecolor='k', alpha=0.5)
    ax.plot(rs_med_com[:,0], rs_med_com[:,-1], color='k', ls=':', lw=1, zorder=3, alpha=0.5)
    ax.scatter(rs_med_com[:,0], rs_med_com[:,-1], marker='o',
               s=size_from_rvir(rs_rvir_com),
               color='k', edgecolor='w', lw=1.5, zorder=4, alpha=0.5)#,
            #    label='DESI-like noise, CMs;\nsingle component')

# noiseless, every unbound star (trim_new & unbound), two-component fit: just the thin component.
#   i.e. what's left once the mixture model has taken the strong ejections out into the wide component.
if show_noiseless_thin:
    t_ts = Table.read(table_path+noiseless_thin_case+".fits", format='fits')
    t_ts = t_ts[t_ts['orbit']=='gd1']
    t_ts = t_ts[np.argsort(t_ts['Rvir0'])]
    ts_is_bin = 'binaries' in noiseless_thin_case
    ax.plot(t_ts['S_ts'][:,0], t_ts['S_ts'][:,-1], color=gd1_color, ls='--', lw=1, zorder=3)
    ax.scatter(t_ts['S_ts'][:,0], t_ts['S_ts'][:,-1], marker='o',
               s=size_from_rvir(t_ts['Rvir0']),
               color='none', edgecolor=gd1_color, lw=1.5, zorder=4)

# annotations: text at the left edge of the panel, arrow to the leftmost (smallest sigma_phi2) point of each series.
#   text_dy = vertical nudge of the text relative to that point [km/s], to move labels off each other / the data.
#   rank = which point to point at, counting up in sigma_phi2 (0 = leftmost = most diffuse progenitor, 1 = second, ...).
#   offset_pts = (dx, dy) [points]: if given, put the text at that offset from the point instead, and ignore
#   text_x / text_dy. either way the text is CENTRED on its position (text_x / offset_pts = the text's centre).
def annotate_leftmost(xs, ys, text, text_dy=0.0, text_x=0.3, color='k', rank=0, offset_pts=None):
    xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    k = np.argsort(xs)[rank]
    if offset_pts is None:
        xytext, textcoords = (text_x, ys[k]+text_dy), ('axes fraction', 'data')
    else:
        xytext, textcoords = offset_pts, 'offset points'
    ax.annotate(text, xy=(xs[k], ys[k]), xycoords='data',
                xytext=xytext, textcoords=textcoords,
                ha='center', va='center', fontsize=13, zorder=7,
                arrowprops=dict(arrowstyle='->', color=color,
                                 lw=1, shrinkA=2, shrinkB=6))

annotate_leftmost(rs_med_bin[:,0],
                  rs_med_bin[:,-1],
                  'with binary orbits\n+ DESI-like\nobservations',
                  text_dy=-0.4, text_x=0.19, color='0.5') #<-- centre; was right edge at 0.3

if show_CoM:
    annotate_leftmost(rs_med_com[:,0],
                      rs_med_com[:,-1],
                      'binary CMs\n+ DESI-like\nobservations',
                      rank=0, offset_pts=(-50, 75), color='0.5') #<-- second most diffuse point; text above + right of it
if show_noiseless_thin:
    annotate_leftmost(t_ts['S_ts'][:,0], t_ts['S_ts'][:,-1],
                      'thin component only' + (' (binaries)' if ts_is_bin else ''),
                      text_dy=0.25, text_x=0.36, color=gd1_color) #<-- text_x was 0.3 (the default)

# marker-size key: grey circles at each rvir0's marker size, in their own legend (nothing else has a label)
show_rvir_size_key = True
rvir_key_y = 1.01 #<-- bottom of the key, just above the panel (axes fraction)
if show_rvir_size_key:
    # one row of four markers, with "R_vir,0 =" to their left; the two together are centred over the panel.
    #   the legend has no title slot on the left, so the label is a separate text, placed after measuring both.
    rvir_handles = [ax.scatter([], [], marker='o', s=size_from_rvir(r), color='0.6', edgecolor='k', lw=1,
                               label=r'%g pc' % r) for r in rvirs]
    rvir_leg = ax.legend(handles=rvir_handles, loc='lower left', bbox_to_anchor=(0, rvir_key_y), borderaxespad=0,
                         fontsize=13, ncol=4, columnspacing=1.0, handletextpad=0.3, frameon=False)
    rvir_key_txt = ax.text(0, 0, r'$R_{\rm vir,0}=$', transform=ax.transAxes, ha='right', va='center', fontsize=15)
    fig.canvas.draw()
    to_axes = ax.transAxes.inverted()
    lb = rvir_leg.get_window_extent().transformed(to_axes)
    tb = rvir_key_txt.get_window_extent().transformed(to_axes)
    x_split = 0.5 - 0.5*(tb.width + lb.width) + tb.width #<-- text's right edge = legend's left edge
    rvir_leg.set_bbox_to_anchor((x_split, rvir_key_y), transform=ax.transAxes)
    rvir_key_txt.set_position((x_split, 0.5*(lb.y0 + lb.y1)))

# ax.set_title('GD-1, DESI-like noise, %i brightest; single component, with binaries' % n_obs, fontsize=14)
ax.set_xlabel(r'$\sigma_{\phi_2}~[\degree]$')
ax.set_ylabel(r'$\sigma_{v_{\rm GSR}}~[\rm km~s^{-1}]$')
ax.set_xlim(left=0)#, 2*max(np.max(t_1c['S_1comp'][:,0]), np.max(t_rep['S_phi2']),
                        # jarvis_sphi2_ts+jarvis_sphi2_ts_err))
ax.set_ylim(bottom=0)
# ax.legend(loc='lower left',
#           bbox_to_anchor=[0.45, 0.75],#[1.02, 1],
#            fontsize=11,
#            labelspacing=1.2)
# (legend replaced by an annotation on the jarvis box, arrow to its bottom right corner)
ax.annotate('GD-1 thin stream\nfrom Jarvis+26',
            xy=(jarvis_sphi2_ts+jarvis_sphi2_ts_err, jarvis_svgsr_ts-jarvis_svgsr_ts_err), xycoords='data',
            xytext=(50, -40), textcoords='offset points', #<-- text (top centre) relative to the corner [points]
            ha='center', va='top', fontsize=13, zorder=7,
            arrowprops=dict(arrowstyle='->', color='0.7', lw=1, shrinkA=2, shrinkB=0))

fname = plot_path+"jarvis_comparison_single_component"
if add_errbars==True:
    fname+="_with_errs"

plt.savefig(fname+".pdf",
            dpi=300, bbox_inches='tight')

# %%
