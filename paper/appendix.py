#--------------------------------------------------------------#
#  APPENDIX FIGURES                                              #
#--------------------------------------------------------------#
# everything that goes in the paper's appendix, as a notebook (# %% cells). sections:
#
#   setup  imports, paths, gd1_color, load_present_day_binaries
#   A.  the analogous measurement to Nibauer+26: NUTS on mock GD-1 RV catalogs (160 stars, 35 with a second
#       epoch), Nibauer+26's priors and independent-epoch likelihood (their Eq. 1). the NUTS fits themselves are
#       run in nibauer26_measurement.py; this section builds its input catalogs and plots its output.
#         A1  the mock catalogs (for_jake/)                                   toggle: rebuild_jake_catalogs
#         A2  load the NUTS results (50 draws at rvir0 = 3 pc; every Via star repeated)
#         A3  FIGURE: joint posteriors (sigma_binary, sigma_stream) of a few single draws -> the degeneracy
#         A4  FIGURE: the resulting sigma_stream measurement, with an error bar, on the single-component
#             (sigma_phi2, sigma_v_gsr) comparison figure
#         A5  FIGURE: joint + marginal posterior with every Via star repeated (2 epochs)
#   B.  (moved to dispersion_summary.py on 21 Dec 2026 and cut down there to its cells R1-R2: the Via-like
#       two-epoch mock observations with the RV-variable stars removed. the f_repeat scan was removed.)
#   C.  the correlation between |phi2| and |v_gsr| offsets, coloured by wide-component membership
#         C1  load one pickle + the gmm.py membership helpers
#         C2  FIGURE: |phi2| vs |v_gsr|, CoM and with binary orbits
#
# every slow step has a toggle: False (the default) = just read what's saved in data/ (and raise if it isn't
#   there); True = run it again and overwrite the saved files.
# the setup cells always have to be run first; each section after that only needs its own earlier cells.
# (moved here on 11 Dec 2026 from single_component_comparisons_mockobs.py (A, B) and
#  galactocentric_dispersions.py (C); the NUTS runs moved on to nibauer26_measurement.py on 12 Dec 2026, and the
#  extras that were section D were deleted; section B moved on to dispersion_summary.py on 21 Dec 2026; see log.md.)

# %%
#=====================================================================#
#   setup: imports and paths                                           #
#=====================================================================#
import sys
repo_path = "/n/home02/amphillips/p27_nbody"
script_path = repo_path+"/scripts"
sys.path.append(script_path)
sys.path.append(repo_path) #<-- for gmm (this script is in paper/)

import os
import pickle
import numpy as np
import petar
from scipy.ndimage import gaussian_filter
import astropy.units as u
from astropy.table import Table
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
import cmasher as cmr
plt.style.use(script_path+'/vedant.mplstyle')

from pygaia.errors.astrometric import total_position_uncertainty
import PETAR_ANALYSIS_FUNCTIONS as paf
import gmm
from gmm import N_jarvis

datapath = '/n/holystore01/LABS/itc_lab/Users/amphillips/p27_data_dicts/' #<-- the pickles
table_path = repo_path+"/data/gmm_tables/"
plot_path = repo_path+"/paper/plots/"
nuts_samples_path = repo_path+"/data/nuts_samples/" #<-- raw NUTS samples from nibauer26_measurement.py, .npz (gitignored)
jake_path = repo_path+"/for_jake/"                  #<-- the mock catalogs (A1)
jake_truth_path = repo_path+"/data/for_jake_truth/" #<-- their per-star truth, not for sending
resamp_dir = repo_path+"/data/noise_resampling/"    #<-- single-component widths over noise draws (A4)

rvirs = [0.75, 1.5, 3, 6] #<-- also the grid's rvir_index order (0-3)

# %%
#=====================================================================#
#   setup: gd1_color (results.py's GD-1 colour)                        #
#=====================================================================#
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

# %%
#=====================================================================#
#   setup: load_present_day_binaries (used by A1)                      #
#=====================================================================#
# (the multi-epoch likelihood and the other section B functions moved to dispersion_summary.py, 21 Dec 2026)
def load_present_day_binaries(dd, rvir, orbit='gd1', stellar_pop='hm', copies=range(5)):
    """
    (dispersion_summary.py has a copy, for the Via mock observations: change both together.)
    the petar Binary object of the snapshot the pickle was built from, rows in the same order as the
    pickle's binaries (rows nsingles: of CoM/luminous). pickles built after 15 Nov 2026 carry it as
    dd['binaries']; for older ones, take the first grid copy whose present-day data.<age/10>.binary has
    the same binaries as the pickle (same number, same p1 ids in the same order). either way that's checked.
    """
    ns, nb = dd['nsingles'], dd['nbinaries']
    p1_ids = dd['IDs'][ns:ns+nb] #<-- top-level IDs are [singles, binary p1, binary p2]

    def matches(b):
        return len(b.mass) == nb and np.array_equal(b.p1.id, p1_ids)

    if 'binaries' in dd:
        if not matches(dd['binaries']):
            raise ValueError("dd['binaries'] doesn't line up with the pickle's binaries")
        return dd['binaries']

    grid = paf.extended_grid_info()
    for copy in copies:
        path, _, age, _ = grid.retrieve_sim_info(orbit, stellar_pop, rvirs.index(rvir), copy)
        binary_file = path + "data.%i.binary" % int(age/10)
        if not os.path.exists(binary_file):
            continue
        b = petar.Binary(member_particle_type=petar.Particle, G=petar.G_MSUN_PC_MYR,
                         interrupt_mode='bse', external_mode='galpy')
        b.loadtxt(binary_file)
        if matches(b):
            return b
    raise FileNotFoundError("no %s %s rvir %.2f copy has binaries matching the pickle" % (orbit, stellar_pop, rvir))


# %%
#=====================================================================#
#   A1. the mock GD-1 RV catalogs (the ones sent to Jake Nibauer)      #
#=====================================================================#
# the input to every NUTS fit in nibauer26_measurement.py: one catalog per rvir0 x survey, for_jake/rvir0<X>_<desi|via>.fits,
#   plus the per-star truth in data/for_jake_truth/<same>_truth.fits (not for sending). ~40 s to rebuild.
#   rebuild_jake_catalogs = False: just check the files are there. True: rebuild them (seeded, so they come out
#   identical unless something upstream changed). NB for_jake/ is what was sent to Jake.
#
# which stars: the catalog-matched stars of the binaries case (cut_for_catalog_photometry_primaries &
#   matched_to_catalog_photometry_primaries), i.e. the progenitor (2 rtid) and remnants removed, and the
#   1-99 percentile trim (trim_new_primaries, on the noiseless coords) applied. NO velocity cut (no |v_gsr| < 30
#   km/s: Jake makes his own, Nibauer+26-like, on these velocities) and NO error-based quality cuts:
#     'via':  every matched star = the length of the Bonaca & Price-Whelan catalog (1578 for GD-1). the
#             stars whose Via error is NaN (log_Teff outside the colour-Teff fit, 1 for GD-1) are kept,
#             with NaN vr_k and vr_k_err.
#     'desi': the N_jarvis = 679 brightest of those in catalog G, the stars that get the Jarvis+26 V_ERRs.
#             so the DESI stars are a subset of the Via stars.
# three RV epochs per star at t_0 = 0, t_1 ~ N(1 yr, 2 months), t_2 ~ N(5 yr, 6 months). singles sit at their
#   CoM v_gsr; binaries move on a Keplerian RV curve about it (paf.get_orbital_params_from_binaries +
#   paf.get_rvs). every epoch gets a fresh noise draw N(0, rverr_<survey>); the error is the same for all three
#   epochs. the binary orbits (inclination, periapsis argument, phase) are drawn once per rvir0 and shared by
#   the two surveys; epoch times and noise are drawn per survey.
# positions: phi1 and the luminous component's phi2, plus the saved Gaia DR3 position noise draw
#   (noise_catalog_photometry_primaries), with err = pygaia's total position uncertainty / sqrt 2, as in
#   final_datasets.survey_noise.
# proper motions: the CoM pm_phi1 (= pm_phi1 cos phi2) and pm_phi2 plus the saved Gaia DR3 PM noise draw (same
#   dict), with err = pygaia's total proper motion uncertainty / sqrt 2 (pm_err_gaia), one Gaia epoch.
# phi2, pm_phi1, pm_phi2 and vr_k are RESIDUALS about our stream track (orbit + degree-5 polynomial
#   straightening, as fit by gmm.py); the *_track columns are that track at each star's phi1, so e.g.
#   phi2 + phi2_track and vr_k + vr_track are the absolute GD1Koposov10 phi2 and v_gsr (reflex-corrected) of
#   the system's CoM track (PMs reflex-corrected too). phi1 is absolute.
rebuild_jake_catalogs = False #<-- True: rebuild for_jake/ + data/for_jake_truth/ (~40 s)

jake_surveys = ['desi', 'via']
jake_epochs_yr = [(0., 0.), (1., 2./12.), (5., 6./12.)] #<-- (mean, sd) of each epoch's time after epoch 0 [yr]
jake_seed = 2026

def jake_catalog(dd, survey, orb_params_all, rng):
    """
    one mock catalog (see the cell comment). dd = the gd1 pickle; orb_params_all = Keplerian params for
    every binary in the snapshot, row j = binary j (paf.get_orbital_params_from_binaries).
    returns (catalog Table, truth Table), both ordered by phi1.
    """
    sc_com, sc_pri = dd['sc_straighter'], dd['sc_straighter_primaries']
    coords_obs = dd['coords_obs']
    N_all, ns = len(sc_com['phi1']), dd['nsingles']
    is_binary = np.arange(N_all) >= ns

    cut_p = dd['cut_for_catalog_photometry_primaries']
    matched_p = np.zeros(N_all, dtype=bool)
    matched_p[cut_p] = dd['matched_to_catalog_photometry_primaries']
    mG = dd['catalog_photometry_primaries']['mG']
    nd = dd['noise_catalog_photometry_primaries']

    idx = np.flatnonzero(matched_p)
    if survey == 'desi':
        idx = idx[np.argsort(mG[idx])[:N_jarvis]] #<-- the N_jarvis brightest = the ones with Jarvis V_ERRs
        if not np.all(np.isfinite(nd['rverr_desi'][idx])):
            raise ValueError("non-finite DESI errors among the %i brightest matched stars" % N_jarvis)
    elif survey != 'via':
        raise ValueError("survey must be 'desi' or 'via', got %r" % (survey,))
    idx = idx[np.argsort(sc_com['phi1'][idx])]
    N = len(idx)
    b = is_binary[idx]

    rverr = nd['rverr_'+survey][idx]
    pos_err = ((total_position_uncertainty(mG[idx], 'dr3') / np.sqrt(2)) * u.microarcsecond).to(u.deg).value
    pm_err = (nd['pm_err_gaia'][idx] * u.microarcsecond/u.yr).to(u.mas/u.yr).value #<-- pygaia total PM error / sqrt 2

    # epoch times [yr] and noiseless velocities (residuals about the track)
    t_yr = np.column_stack([rng.normal(m, s, size=N) if s > 0 else np.full(N, m) for m, s in jake_epochs_yr])
    v_com = sc_com['v_gsr'][idx]
    v_true = np.repeat(v_com[:, None], len(jake_epochs_yr), axis=1)
    v_true[b] = paf.get_rvs(orb_params_all[idx[b] - ns], t_yr[b]*365.25, verbose=False) #<-- days, as P is
    v_obs = v_true + rng.normal(0., 1., size=v_true.shape) * rverr[:, None]

    # track at each star's phi1 = absolute (CoM) - residual
    phi2_track = coords_obs.phi2.deg[idx] - sc_com['phi2'][idx]
    vr_track = coords_obs.radial_velocity.to(u.km/u.s).value[idx] - sc_com['v_gsr'][idx]
    pm1_track = coords_obs.pm_phi1_cosphi2.to(u.mas/u.yr).value[idx] - sc_com['pm_phi1'][idx]
    pm2_track = coords_obs.pm_phi2.to(u.mas/u.yr).value[idx] - sc_com['pm_phi2'][idx]

    cat = Table()
    cat['phi1'] = (sc_com['phi1'][idx] + nd['phi1'][idx]) * u.deg
    cat['phi1_err'] = pos_err * u.deg
    cat['phi2'] = (sc_pri['phi2'][idx] + nd['phi2'][idx]) * u.deg
    cat['phi2_err'] = pos_err * u.deg
    cat['pm_phi1'] = (sc_com['pm_phi1'][idx] + nd['pm_phi1'][idx]) * u.mas/u.yr #<-- pm_phi1 cos(phi2), CoM
    cat['pm_phi1_err'] = pm_err * u.mas/u.yr
    cat['pm_phi2'] = (sc_com['pm_phi2'][idx] + nd['pm_phi2'][idx]) * u.mas/u.yr
    cat['pm_phi2_err'] = pm_err * u.mas/u.yr
    for k in range(len(jake_epochs_yr)):
        cat['vr_%i' % k] = v_obs[:, k] * u.km/u.s
        cat['vr_%i_err' % k] = rverr * u.km/u.s
    for k in range(len(jake_epochs_yr)):
        cat['t_%i' % k] = t_yr[:, k] * u.yr
    cat['phi2_track'] = phi2_track * u.deg
    cat['vr_track'] = vr_track * u.km/u.s
    cat['pm_phi1_track'] = pm1_track * u.mas/u.yr
    cat['pm_phi2_track'] = pm2_track * u.mas/u.yr

    truth = Table()
    truth['phi1'] = cat['phi1']
    truth['is_binary'] = b
    truth['phi2_true'] = sc_pri['phi2'][idx] * u.deg
    truth['pm_phi1_true'] = sc_com['pm_phi1'][idx] * u.mas/u.yr
    truth['pm_phi2_true'] = sc_com['pm_phi2'][idx] * u.mas/u.yr
    truth['v_com'] = v_com * u.km/u.s
    for k in range(len(jake_epochs_yr)):
        truth['v_true_%i' % k] = v_true[:, k] * u.km/u.s
    op = np.full((N, 6), np.nan)
    op[b] = orb_params_all[idx[b] - ns]
    truth['orb_params'] = op #<-- [v0, K, w, phi0, e, P (day)], NaN for singles
    truth['mG'] = mG[idx]
    return cat, truth

if rebuild_jake_catalogs:
    os.makedirs(jake_truth_path, exist_ok=True)
    for i_r, rvir in enumerate(rvirs):
        with open(datapath+"gd1_%.2f.pickle"%rvir, 'rb') as handle:
            dd = pickle.load(handle)
        rng_jake = np.random.default_rng(seed=[jake_seed, i_r]) #<-- one stream per rvir0, so files don't depend on run order
        ns = dd['nsingles']
        orb_params_all = paf.get_orbital_params_from_binaries(load_present_day_binaries(dd, rvir),
                                                              dd['sc_straighter']['v_gsr'][ns:], rng=rng_jake)
        for survey_j in jake_surveys:
            cat, truth = jake_catalog(dd, survey_j, orb_params_all, rng_jake)
            for t in (cat, truth):
                t.meta.update({'STREAM': 'GD-1 (mock)', 'RVIR0': rvir, 'SURVEY': survey_j,
                               'NEPOCH': len(jake_epochs_yr), 'SEED': jake_seed})
            for k, (m, s) in enumerate(jake_epochs_yr):
                cat.meta['T%iMEAN' % k], cat.meta['T%iSD' % k] = m, s
            cat.meta['COMMENTS'] = ['phi2, pm_phi1, pm_phi2, vr_k: residuals about the stream track; add the *_track columns for absolute',
                                    'phi1, phi2 in the GD1Koposov10 frame; vr = reflex-corrected v_gsr; PMs reflex-corrected, pm_phi1 = pm_phi1 cos(phi2)',
                                    'noise included (Gaia DR3 positions and PMs from pygaia); no velocity cuts; no error-based quality cuts']
            fname = "rvir0%g_%s" % (rvir, survey_j)
            cat.write(jake_path+fname+".fits", overwrite=True)
            truth.write(jake_truth_path+fname+"_truth.fits", overwrite=True)
            print("%s: N = %i, binaries %i, NaN vr_0 %i" % (fname, len(cat), truth['is_binary'].sum(),
                                                             np.sum(~np.isfinite(cat['vr_0']))))
else:
    for rvir in rvirs:
        for survey_j in jake_surveys:
            fname = "rvir0%g_%s" % (rvir, survey_j)
            for f in (jake_path+fname+".fits", jake_truth_path+fname+"_truth.fits"):
                if not os.path.exists(f):
                    raise FileNotFoundError("%s not found: set rebuild_jake_catalogs = True" % f)
    print("mock catalogs found in", jake_path)

# %%
#=====================================================================#
#   A2. load the NUTS results (made by nibauer26_measurement.py)       #
#=====================================================================#
# the fits are run in nibauer26_measurement.py (its sections 3 and 4); rerun them there. the names below have to
#   match that script's settings (nuts_draw_tag, nuts_allrep_name): 160 stars, 35 repeats, independent epochs
#   (Nibauer+26's Eq. 1), sigma_binary capped at std(dv)/sqrt 2.
#   - the draws run: 50 random draws of the 160 stars (from the full DESI catalog) and their 35 repeats, rvir0 =
#     3 pc, ~5 yr baseline. focus_* = the (survey, rvir0, baseline) of its samples (samp) that A3, A4 and the
#     summary figure show.
#   - every star repeated: the whole Via catalog at rvir0 = 3 pc, every star with a ~5 yr second epoch (A5).
nuts_draw_tag = "N160_rep35_indep_capstd_ndraw50_varystars" #<-- nibauer26_measurement.py's nuts_draw_tag
focus_survey, focus_rvir, focus_baseline = 'desi', 3, '5yr'
nuts_allrep_name = "jake_nuts_allrepeat_indep_capstd_via_rvir3_5yr" #<-- nibauer26_measurement.py's nuts_allrep_name

nuts_pooled_file = table_path+"jake_nuts_"+nuts_draw_tag+"_pooled.fits"
samp_file = nuts_samples_path+"jake_nuts_%s_%s_rvir%g_%s.npz" % (nuts_draw_tag, focus_survey, focus_rvir, focus_baseline)
allrep_file = nuts_samples_path+nuts_allrep_name+".npz"
for f in (nuts_pooled_file, samp_file, allrep_file):
    if not os.path.exists(f):
        raise FileNotFoundError("%s not found: run nibauer26_measurement.py" % f)

nuts_pooled_table = Table.read(nuts_pooled_file, format='fits')
samp = np.load(samp_file) #<-- the focus survey / rvir0 / baseline's raw samples, (n_draws, n_samples) per parameter
prow_ = nuts_pooled_table[(nuts_pooled_table['survey'] == focus_survey) & np.isclose(nuts_pooled_table['Rvir0'], focus_rvir)
                          & (nuts_pooled_table['baseline'] == focus_baseline)][0]
print("%s rvir0 %g %s, pooled over %i draws: sigma_stream %.2f [%.2f, %.2f] (truth %.2f) | sigma_binary %.2f [%.2f, %.2f]"
      " (true rms %.2f)" % (focus_survey, focus_rvir, focus_baseline, prow_['n_draws'], prow_['sigma_stream'],
                            prow_['sigma_stream_p16'], prow_['sigma_stream_p84'], prow_['S_true'],
                            prow_['sigma_binary'], prow_['sigma_binary_p16'], prow_['sigma_binary_p84'],
                            prow_['sigma_binary_rms']))

# %%
###### **** MOVED TO JAKE_SAMPLES.PY
# #=====================================================================#
# #   A3. FIGURE: joint posteriors of single draws -> the degeneracy     #
# #=====================================================================#
# # the joint posterior (sigma_binary, sigma_stream) of single NUTS fits, i.e. what one Nibauer+26-like measurement
# #   gives, one set of contours per draw. no new sampling: each draw in the A2 .npz is its own fit.
# # plot_draws: a list of draw indices (0 .. n_draws-1); an entry may also be 'median' = the draw whose median total
# #   width sqrt(sigma_stream^2 + sigma_binary^2) is the median over draws (a typical draw; totals range ~1-6 km/s).
# # each draw's 68% (thick) and 95% (thin) highest-density regions, filled at alpha 0.5 (so the 68% one, stacked on
# #   the 95%, is darker), on its 2D histogram smoothed by a gaussian of contour_smooth bins; x = its marginal
# #   medians. with independent epochs every draw is a quarter-circle arc, sigma_stream^2 + sigma_binary^2 ~ const.
# # truth (commented out, dashed in the draw's colour): that draw's noiseless CoM dispersion of its 160 stars and
# #   rms true binary motion, and the true total width sqrt(S_true^2 + rms^2) as an arc.
# # output: plots/gd1_jake_analog_resampled.pdf
# plot_draws = [0, 10, 20, 30, 40]
# n_bins_joint = 80
# contour_smooth = 2.5      #<-- [bins] gaussian smoothing before contouring

# def hpd_levels(H, fracs):
#     """density thresholds of a 2D histogram enclosing the given fractions of its mass, highest density first."""
#     h = np.sort(H.ravel())[::-1]
#     c = np.cumsum(h) / h.sum()
#     return [h[min(np.searchsorted(c, f), len(h) - 1)] for f in fracs]

# r_draws = np.median(np.hypot(samp['sigma_stream'], samp['sigma_binary']), axis=1)
# k_draws = [int(np.argsort(r_draws)[len(r_draws)//2]) if d == 'median' else int(d) for d in plot_draws]

# draw_colors = cmr.sapphire(np.linspace(0, 0.9, len(plot_draws)))
# # draw_colors = [gd1_color] if len(k_draws) == 1 else [plt.cm.tab10(i % 10) for i in range(len(k_draws))]

# lim_1 = 1.05*max(np.percentile(np.concatenate([samp['sigma_stream'][k], samp['sigma_binary'][k]]), 99.5)
#                  for k in k_draws)
# edges1 = np.linspace(0, lim_1, n_bins_joint + 1)
# centers1 = 0.5*(edges1[1:] + edges1[:-1])
# th = np.linspace(0, np.pi/2, 200)

# fig, ax_j = plt.subplots(figsize=(8, 8))
# handles = []
# for itr, (k1, col) in enumerate(zip(k_draws, draw_colors), start=1):
#     ss1, sb1 = samp['sigma_stream'][k1], samp['sigma_binary'][k1]
#     S_true1, sb_rms1 = samp['S_true'][k1], samp['sigma_binary_rms'][k1]
#     H1, _, _ = np.histogram2d(sb1, ss1, bins=[edges1, edges1])
#     H1s = gaussian_filter(H1, contour_smooth)
#     l95, l68 = hpd_levels(H1s, [0.95, 0.68])
#     for lev in (l95, l68): # each region filled at alpha 0.5, so the 68% one (on top of the 95%) comes out darker
#         ax_j.contourf(centers1, centers1, H1s.T, levels=[lev, 1.01*H1s.max()], colors=[col], alpha=0.5, zorder=2)
#     ax_j.contour(centers1, centers1, H1s.T, levels=[l95, l68], colors=[col], linewidths=[1.5, 2.5], zorder=3)
#     ax_j.plot(np.median(sb1), np.median(ss1), 'x', color=col, ms=12, mew=2.5, zorder=5) # marginal medians
#     # ax_j.plot(np.hypot(S_true1, sb_rms1)*np.cos(th), np.hypot(S_true1, sb_rms1)*np.sin(th), color=col, ls='--',
#     #           lw=1, zorder=4)
#     # ax_j.axhline(S_true1, color=col, ls='--', lw=1.2, zorder=4)
#     # ax_j.axvline(sb_rms1, color=col, ls='--', lw=1.2, zorder=4)
#     handles.append(plt.Line2D([], [], color=col, lw=2.5, label="draw %i" % itr))
#     print("draw %i (index %i; %i binaries, %i in repeats): sigma_stream %.2f [%.2f, %.2f], sigma_binary %.2f [%.2f, %.2f]"
#           % ((itr, k1, samp['n_bin'][k1], samp['n_bin_repeat'][k1]) + tuple(np.percentile(ss1, [50, 16, 84]))
#              + tuple(np.percentile(sb1, [50, 16, 84]))))
# # ax_j.plot([0, lim_1], [0, lim_1], color='k', ls=':', lw=1, zorder=1)
# ax_j.set_xlim(0, lim_1)
# ax_j.set_ylim(0, lim_1)
# ax_j.set_xlabel(r'$\sigma_{\rm binary}$ [km/s]')
# ax_j.set_ylabel(r'$\sigma_{v_r,\,\rm stream}$ [km/s]')
# ax_j.legend(handles=handles, loc='upper right', fontsize=15, frameon=False)

# plt.savefig(plot_path+"gd1_jake_analog_resampled.pdf", dpi=300, bbox_inches='tight')

# %%
#=====================================================================#
#   A4. FIGURE: the Nibauer+26-like sigma_stream, with an error bar     #
#=====================================================================#
# the single-component comparison figure (plots/jarvis_comparison_single_component.pdf, made in
#   single_component_comparisons_mockobs.py) with the NUTS measurement added:
#   - grey box: the GD-1 thin stream from Jarvis+26 (published sigma_phi2, sigma_v_gsr +- 1 sigma)
#   - circles: single-component (sigma_phi2, sigma_v_gsr) of the cmp_survey-observed GD-1 sample, median over the
#     50 noise draws of data/noise_resampling/ (5-95% bars); open = with binary orbits, filled = binary CMs
#     (show_CoM). marker size = rvir0.
#   - diamond: the Nibauer+26 method at rvir0 = focus_rvir (A2): the median of the pooled NUTS samples (all draws,
#     equal weight), error bar = the nib_err_q percentiles of the same samples. the NUTS fit has no stream width,
#     so x = the binary-CM single-component sigma_phi2 at that rvir0.
#   - (show_flag_series) the Via "rejecting variables" series from the old f_repeat scan (flag_table, at f_repeat =
#     flag_f_repeat; median and 16-84% over the draws of the repeats), joined in rvir0 order. the scan code was removed
#     on 21 Dec 2026 (dispersion_summary.py now makes only the f_repeat = 1 measurement); its tables are in
#     data/gmm_tables/old/, so point table_path there to use this.
# output: plots/jarvis_comparison_single_component_nibauer.pdf
cmp_survey = 'desi'          #<-- whose noise / selection the single-component points have (needs the resampling file)
cmp_n_resample = 50
nib_err_q = (5, 95)          #<-- percentiles of the pooled NUTS samples for the error bar; (16, 84) for 1 sigma
show_CoM = True              #<-- the binary-CM single-component points (filled)
show_resample_errbars = True #<-- 5-95% over the noise draws on the single-component points
show_flag_series = False     #<-- the Via flag measurement (the old f_repeat scan, see above)
flag_table = "via_noise_nominal_multiepoch_scan_flag_avg_dt5yr_sd0.17yr" #<-- an old scan table (data/gmm_tables/old/)
flag_f_repeat = 1.0
show_rvir_size_key = True
rvir_key_y = 1.01 #<-- bottom of the size key, just above the panel (axes fraction)

### jarvis+26 published thin stream (as hardcoded at the top of results.py's summary figure)
jarvis_svgsr_ts = 2.49
jarvis_svgsr_ts_err = 0.28
jarvis_sphi2_ts = 0.23
jarvis_sphi2_ts_err = 0.01

def size_from_rvir(r):
    return 60*(np.asarray(r, dtype=float)/0.75)**0.7 # 60 -> ~250 pt^2 from 0.75 -> 6 pc

resamp_file = resamp_dir+"%s_noise_1comp_resampled_n%i.fits" % (cmp_survey, cmp_n_resample)
if not os.path.exists(resamp_file):
    raise FileNotFoundError("%s not found: run the noise resampling cell of single_component_comparisons_mockobs.py"
                            " with survey = %r" % (resamp_file, cmp_survey))
t_rs = Table.read(resamp_file, format='fits')

def resampled_widths(include_binaries, q=(5, 50, 95)):
    """(rvirs, percentiles over draws (len(q), n_rvir, 4)) of S_1comp, for one binary treatment, rvir0 ascending.
    columns (phi2, v_phi1, v_phi2, v_gsr), so [..., 0] = phi2, [..., -1] = v_gsr."""
    t = t_rs[t_rs['include_binaries'] == include_binaries]
    rr = np.unique(t['Rvir0'])
    return rr, np.array([np.percentile(t['S_1comp'][t['Rvir0'] == r], q, axis=0) for r in rr]).transpose(1, 0, 2)

rs_rvir_bin, (rs_lo_bin, rs_med_bin, rs_hi_bin) = resampled_widths(True)
rs_rvir_com, (rs_lo_com, rs_med_com, rs_hi_com) = resampled_widths(False)

# the NUTS measurement: pooled samples (each draw has the same number, so ravel = equal weight)
ss_pool = samp['sigma_stream'].ravel()
nib_lo, nib_y, nib_hi = np.percentile(ss_pool, [nib_err_q[0], 50, nib_err_q[1]])
nib_x = rs_med_com[np.isclose(rs_rvir_com, focus_rvir), 0][0] #<-- resampled median binary-CM sigma_phi2
print("Nibauer+26 method, %s rvir0 %g %s, %i draws: sigma_stream = %.2f, %g-%g%% [%.2f, %.2f] km/s (truth %.2f)"
      % (focus_survey, focus_rvir, focus_baseline, samp['sigma_stream'].shape[0], nib_y, nib_err_q[0], nib_err_q[1],
         nib_lo, nib_hi, np.median(samp['S_true'])))

def resample_errorbar(lo, med, hi, **kw):
    if show_resample_errbars:
        ax.errorbar(med[:,0], med[:,-1], xerr=[med[:,0] - lo[:,0], hi[:,0] - med[:,0]],
                    yerr=[med[:,-1] - lo[:,-1], hi[:,-1] - med[:,-1]],
                    fmt='none', elinewidth=1.5, capsize=3, zorder=3, **kw)

# annotations: text at the left edge of the panel, arrow to the leftmost (smallest sigma_phi2) point of each series.
#   text_dy = vertical nudge of the text relative to that point [km/s], to move labels off each other / the data.
#   rank = which point to point at, counting up in sigma_phi2 (0 = leftmost = most diffuse progenitor, 1 = second, ...).
#   offset_pts = (dx, dy) [points]: if given, put the text at that offset from the point instead, and ignore
#   text_x / text_dy. either way the text is CENTRED on its position (text_x / offset_pts = the text's centre).
def annotate_leftmost(xs, ys, text, text_dy=0.0, text_x=0.3, color='k', rank=0, offset_pts=None):
    xs, ys = np.atleast_1d(np.asarray(xs, dtype=float)), np.atleast_1d(np.asarray(ys, dtype=float))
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

# fig, ax = plt.subplots()

# # jarvis+26 published thin stream
# ax.add_patch(Rectangle((jarvis_sphi2_ts-jarvis_sphi2_ts_err, jarvis_svgsr_ts-jarvis_svgsr_ts_err),
#                        2*jarvis_sphi2_ts_err, 2*jarvis_svgsr_ts_err,
#                        color='k', alpha=0.1, lw=0, zorder=0, label='GD-1 thin stream\nfrom Jarvis+26'))

# # cmp_survey noise, with binaries, one component: open grey circles
# resample_errorbar(rs_lo_bin, rs_med_bin, rs_hi_bin, ecolor='k', alpha=0.5)
# ax.plot(rs_med_bin[:,0], rs_med_bin[:,-1], color='k', ls=':', lw=1, zorder=3, alpha=0.5)
# ax.scatter(rs_med_bin[:,0], rs_med_bin[:,-1], marker='o', s=size_from_rvir(rs_rvir_bin),
#            color='none', edgecolor='k', lw=1.5, zorder=4, alpha=0.5)

# # cmp_survey noise, binary CMs, one component: filled grey circles
# if show_CoM:
#     resample_errorbar(rs_lo_com, rs_med_com, rs_hi_com, ecolor='k', alpha=0.5)
#     ax.plot(rs_med_com[:,0], rs_med_com[:,-1], color='k', ls=':', lw=1, zorder=3, alpha=0.5)
#     ax.scatter(rs_med_com[:,0], rs_med_com[:,-1], marker='o', s=size_from_rvir(rs_rvir_com),
#                color='k', edgecolor='w', lw=1.5, zorder=4, alpha=0.5)

# # the old f_repeat scan: Via, two epochs for a fraction flag_f_repeat of the stars, RV-variable repeats removed
# if show_flag_series:
#     t_rep = Table.read(table_path+flag_table+".fits", format='fits')
#     t_rep = t_rep[np.isclose(t_rep['f_repeat'], flag_f_repeat)]
#     t_rep = t_rep[np.argsort(t_rep['Rvir0'])]
#     ax.errorbar(t_rep['S_phi2'], t_rep['S_vgsr'],
#                 yerr=[t_rep['S_vgsr'] - t_rep['S_vgsr_p16'], t_rep['S_vgsr_p84'] - t_rep['S_vgsr']],
#                 fmt='none', ecolor=gd1_color, elinewidth=1.5, capsize=3, zorder=3)
#     ax.plot(t_rep['S_phi2'], t_rep['S_vgsr'], color=gd1_color, ls='-', lw=1, zorder=3)
#     ax.scatter(t_rep['S_phi2'], t_rep['S_vgsr'], marker='o', s=size_from_rvir(t_rep['Rvir0']),
#                color=gd1_color, edgecolor='k', lw=1.5, zorder=4)

# # the Nibauer+26 method (A2), one rvir0
# ax.errorbar([nib_x], [nib_y], yerr=[[nib_y - nib_lo], [nib_hi - nib_y]],
#             fmt='none', ecolor=gd1_color, elinewidth=1.5, capsize=3, zorder=3)
# ax.scatter([nib_x], [nib_y], marker='D', s=0.8*size_from_rvir(focus_rvir),
#            color=gd1_color, edgecolor='k', lw=1.5, zorder=4)

# annotate_leftmost(rs_med_bin[:,0], rs_med_bin[:,-1],
#                   'with binary orbits\n+ %s-like\nobservations' % {'desi': 'DESI', 'via': 'Via'}[cmp_survey],
#                   text_dy=-0.4, text_x=0.19, color='0.5')
# if show_CoM:
#     annotate_leftmost(rs_med_com[:,0], rs_med_com[:,-1],
#                       'binary CMs\n+ %s-like\nobservations' % {'desi': 'DESI', 'via': 'Via'}[cmp_survey],
#                       rank=0, offset_pts=(-50, 75), color='0.5')
# if show_flag_series:
#     annotate_leftmost(t_rep['S_phi2'], t_rep['S_vgsr'], 'Rejecting\nvariables', text_dy=0.4, color=gd1_color)
# annotate_leftmost(nib_x, nib_y, 'Nibauer+26 method', offset_pts=(50, 100), color=gd1_color)

# # marker-size key: grey circles at each rvir0's marker size, in their own legend (nothing else has a label)
# if show_rvir_size_key:
#     # one row of four markers, with "R_vir,0 =" to their left; the two together are centred over the panel.
#     #   the legend has no title slot on the left, so the label is a separate text, placed after measuring both.
#     rvir_handles = [ax.scatter([], [], marker='o', s=size_from_rvir(r), color='0.6', edgecolor='k', lw=1,
#                                label=r'%g pc' % r) for r in rvirs]
#     rvir_leg = ax.legend(handles=rvir_handles, loc='lower left', bbox_to_anchor=(0, rvir_key_y), borderaxespad=0,
#                          fontsize=13, ncol=4, columnspacing=1.0, handletextpad=0.3, frameon=False)
#     rvir_key_txt = ax.text(0, 0, r'$R_{\rm vir,0}=$', transform=ax.transAxes, ha='right', va='center', fontsize=15)
#     fig.canvas.draw()
#     to_axes = ax.transAxes.inverted()
#     lb = rvir_leg.get_window_extent().transformed(to_axes)
#     tb = rvir_key_txt.get_window_extent().transformed(to_axes)
#     x_split = 0.5 - 0.5*(tb.width + lb.width) + tb.width #<-- text's right edge = legend's left edge
#     rvir_leg.set_bbox_to_anchor((x_split, rvir_key_y), transform=ax.transAxes)
#     rvir_key_txt.set_position((x_split, 0.5*(lb.y0 + lb.y1)))

# ax.set_xlabel(r'$\sigma_{\phi_2}~[\degree]$')
# ax.set_ylabel(r'$\sigma_{v_{\rm GSR}}~[\rm km~s^{-1}]$')
# ax.set_xlim(left=0)
# ax.set_ylim(bottom=0)
# ax.annotate('GD-1 thin stream\nfrom Jarvis+26',
#             xy=(jarvis_sphi2_ts+jarvis_sphi2_ts_err, jarvis_svgsr_ts-jarvis_svgsr_ts_err), xycoords='data',
#             xytext=(50, -40), textcoords='offset points', #<-- text (top centre) relative to the corner [points]
#             ha='center', va='top', fontsize=13, zorder=7,
#             arrowprops=dict(arrowstyle='->', color='0.7', lw=1, shrinkA=2, shrinkB=0))

# # plt.savefig(plot_path+"jarvis_comparison_single_component_nibauer.pdf", dpi=300, bbox_inches='tight')

# %%
# #=====================================================================#
# #   A5. FIGURE: every Via star repeated, joint + marginal posterior    #
# #=====================================================================#
# # the fit of nibauer26_measurement.py's section 4 (allrep_file, A2): the same NUTS fit as the draws, but on every
# #   star of the Via catalog at rvir0 = 3 pc (1577), ALL of them with a ~5 yr second epoch. one fit.
# # main panel: 2D histogram of the samples, its 68% and 95% highest-density regions (on the histogram smoothed by
# #   contour_smooth bins, from A3), 1:1 dotted; side panels: the marginals, median (solid) and 16-84% (dotted).
# # show_truth_allrep: the truths (black dashed: noiseless CoM dispersion, rms true binary motion) and the true total
# #   width (grey dashed arc). output (commented out): plots/gd1_<nuts_allrep_name>_joint.pdf
# show_truth_allrep = False

# samp_ar = np.load(allrep_file)
# ss1, sb1 = samp_ar['sigma_stream'][0], samp_ar['sigma_binary'][0]
# S_true1, sb_rms1, sb_cap1 = samp_ar['S_true'][0], samp_ar['sigma_binary_rms'][0], samp_ar['sb_cap'][0]
# allrep_table = Table.read(table_path+nuts_allrep_name+".fits", format='fits') #<-- for the survey / rvir0 / baseline
# allrep_survey, allrep_rvir, allrep_baseline = allrep_table['survey'][0], allrep_table['Rvir0'][0], allrep_table['baseline'][0]

# lim_1 = 1.05*max(np.percentile(np.concatenate([ss1, sb1]), 99.5), np.hypot(S_true1, sb_rms1) if show_truth_allrep else 0)
# edges1 = np.linspace(0, lim_1, n_bins_joint + 1)
# centers1 = 0.5*(edges1[1:] + edges1[:-1])

# fig = plt.figure(figsize=(9, 9))
# gs = fig.add_gridspec(2, 2, width_ratios=[4, 1], height_ratios=[1, 4], wspace=0.04, hspace=0.04)
# ax_j = fig.add_subplot(gs[1, 0])
# ax_x = fig.add_subplot(gs[0, 0], sharex=ax_j)
# ax_y = fig.add_subplot(gs[1, 1], sharey=ax_j)

# H1, _, _ = np.histogram2d(sb1, ss1, bins=[edges1, edges1])
# ax_j.pcolormesh(edges1, edges1, H1.T, cmap='Greys', shading='flat', rasterized=True, zorder=0)
# H1s = gaussian_filter(H1, contour_smooth)
# l95, l68 = hpd_levels(H1s, [0.95, 0.68])
# for lev, a in [(l95, 0.15), (l68, 0.25)]:
#     ax_j.contourf(centers1, centers1, H1s.T, levels=[lev, 1.01*H1s.max()], colors=[gd1_color], alpha=a, zorder=1)
# ax_j.contour(centers1, centers1, H1s.T, levels=[l95, l68], colors=[gd1_color], linewidths=[1.5, 2.5], zorder=3)
# ax_j.plot([0, lim_1], [0, lim_1], color='k', ls=':', lw=1, zorder=1)
# if show_truth_allrep:
#     th = np.linspace(0, np.pi/2, 200)
#     ax_j.plot(np.hypot(S_true1, sb_rms1)*np.cos(th), np.hypot(S_true1, sb_rms1)*np.sin(th), color='0.4', ls='--',
#               lw=1, zorder=4)
#     ax_j.axhline(S_true1, color='k', ls='--', lw=1.2, zorder=4)
#     ax_j.axvline(sb_rms1, color='k', ls='--', lw=1.2, zorder=4)
# ax_j.set_xlim(0, lim_1)
# ax_j.set_ylim(0, lim_1)
# ax_j.set_xlabel(r'$\sigma_{\rm binary}$ [km/s]')
# ax_j.set_ylabel(r'$\sigma_{v_r,\,\rm stream}$ [km/s]')

# for ax_m, d1, truth_val, orient in [(ax_x, sb1, sb_rms1, 'vertical'), (ax_y, ss1, S_true1, 'horizontal')]:
#     ax_m.hist(d1, bins=edges1, density=True, orientation=orient, color=gd1_color, alpha=0.35, lw=0)
#     ax_m.hist(d1, bins=edges1, density=True, orientation=orient, histtype='step', color=gd1_color, lw=2)
#     p16, p50, p84 = np.percentile(d1, [16, 50, 84])
#     line = ax_m.axvline if orient == 'vertical' else ax_m.axhline
#     line(p50, color=gd1_color, ls='-', lw=1.5)
#     for q in (p16, p84):
#         line(q, color=gd1_color, ls=':', lw=1.5)
#     if show_truth_allrep:
#         line(truth_val, color='k', ls='--', lw=1.2)
# ax_x.set_ylim(bottom=0)
# ax_y.set_xlim(left=0)
# ax_x.tick_params(labelbottom=False, labelleft=False)
# ax_y.tick_params(labelleft=False, labelbottom=False)
# ss16, ss50, ss84 = np.percentile(ss1, [16, 50, 84])
# sb16, sb50, sb84 = np.percentile(sb1, [16, 50, 84])
# ax_x.set_title('%s-like, $r_{\\rm vir,0}$ = %g pc, %s, all %i stars repeated (%i binaries)\n'
#                % ({'desi': 'DESI', 'via': 'Via'}[allrep_survey], allrep_rvir,
#                   allrep_baseline.replace('yr', ' yr'), samp_ar['N_obs'][0], samp_ar['n_bin'][0])
#                + r'$\sigma_{\rm stream} = %.2f^{+%.2f}_{-%.2f}$, $\sigma_{\rm binary} = %.2f^{+%.2f}_{-%.2f}$ km/s'
#                % (ss50, ss84 - ss50, ss50 - ss16, sb50, sb84 - sb50, sb50 - sb16), fontsize=13)
# ax_c = fig.add_subplot(gs[0, 1])
# ax_c.axis('off')
# # plt.savefig(plot_path+"gd1_%s_joint.pdf" % nuts_allrep_name, dpi=300, bbox_inches='tight')

# %%
#=====================================================================#
#   C1. phi2 / v_gsr correlation: load one sim + gmm.py membership helpers
#=====================================================================#
# |phi2| vs |v_gsr| offsets of the stars in one gmm.py fit, coloured by the wide-component membership p_wide
#   under the mixture saved in that case's table (no refit). done for both binary treatments: binaries as their
#   CoM, and with the undetected binaries' orbital motion in the RVs.
# the helpers are copied from results.py (importing results runs the whole notebook). they rebuild exactly the
#   sample gmm.py fit for a case (noiseless: trim_new & unbound) and evaluate the table's mixture on it.
corr_orbit = 'gd1'
corr_rvir0 = 0.75
memb_noise = None #<-- None, 'via', 'desi' (noisy: gd1 only)

fit_keys = ['phi2','v_phi1','v_phi2','v_gsr'] #<-- gmm.py's keys; also the order of the M_*/S_* columns

with open(datapath+"%s_%.2f.pickle" % (corr_orbit, corr_rvir0), 'rb') as handle:
    corr_dd = pickle.load(handle)

def case_label(noise=None, include_binaries=False, constrain_widths=False):
    '''the gmm.py case_name for a set of flags, e.g. desi_noise_CoM'''
    cd0 = 'noiseless' if noise is None else noise+"_noise"
    cd1 = 'binaries' if include_binaries else 'CoM'
    cd2 = '_constrained' if constrain_widths else ''
    return cd0+"_"+cd1+cd2


def gmm_selection(data_dict, noise=None, include_binaries=False):
    '''
    the stars that went into the gmm.py fit for one case.

    returns use, sc_straighter, noise_dict:
      use           -- full-length bool mask (CoM/luminous ordering)
      sc_straighter -- the straightened coord dict that case fits
      noise_dict    -- the saved catalog-photometry noise draw, with v_gsr,
                       v_phi1, v_phi2 filled in for this survey (None if noiseless)
    '''
    sfx = '_primaries' if include_binaries else '' #<-- coords, trim, and catalog products all follow it
    sc_straighter = data_dict['sc_straighter'+sfx]
    unbound, nonrem = data_dict['unbound'], data_dict['nonrem']

    if noise is None:
        use = unbound & data_dict['trim_new'+sfx]
        return use, sc_straighter, None

    #### catalog-based photometry + noise, the selection is gmm.py's own (gmm.noisy_selection)
    noise_dict = dict(data_dict['noise_catalog_photometry'+sfx]) #<-- copy, so the survey keys don't leak back into data_dict
    noise_dict['v_gsr'] = noise_dict['v_gsr_'+noise]

    distances = data_dict['coords_obs'].distance
    noise_dict['v_phi1'] = distances.to(u.km).value * (noise_dict['pm_phi1']*u.mas/u.yr).to(u.radian/u.s).value # km/s
    noise_dict['v_phi2'] = distances.to(u.km).value * (noise_dict['pm_phi2']*u.mas/u.yr).to(u.radian/u.s).value # km/s

    use = gmm.noisy_selection(data_dict, noise, sfx) #<-- desi: Jarvis+26 on-track cuts on the observed residuals, then a random N_jarvis_members
    return use, sc_straighter, noise_dict


def observed(key, sc_straighter, noise_dict, use):
    '''one coordinate for the `use` stars, with the saved noise draw added if there is one'''
    y = sc_straighter[key][use]
    if noise_dict is not None:
        y = y + noise_dict[key][use]
    return y


def observed_errors(data_dict, noise_dict, noise, use):
    '''(N, K) per-star errors for the `use` stars, exactly as gmm.py passes them to the fit (None if noiseless)'''
    if noise_dict is None:
        return None
    return gmm.measurement_errors(noise_dict, noise, data_dict['coords_obs'].distance, fit_keys)[use]


def p_cocoon_from_table(x_data, row, x_err=None):
    '''
    p_cocoon per star under the mixture model saved in one row of a gmm table.
    the table's sigmas are INTRINSIC widths for noisy cases, so pass the same
    x_err the fit used (observed_errors) or the memberships come out wrong.
    '''
    means_fit = np.array([row['M_ts'][0], row['M_c'][0]])
    sigmas_fit = np.array([row['S_ts'][0], row['S_c'][0]])
    fracs_fit = np.array([1-row['f_cocoon'][0], row['f_cocoon'][0]])
    p_thin = gmm.component_membership_probability(x_data, fracs_fit[:-1], means_fit, sigmas_fit, component=0, x_err=x_err)
    return 1-p_thin


def case_membership(data_dict, orbit, rvir0, memb_noise, memb_include_binaries):
    '''the table row, p_wide and the plotted |phi2|, |v_gsr| for one gmm.py case'''
    memb_case = case_label(memb_noise, memb_include_binaries)
    tt_memb = Table.read(table_path+memb_case+".fits")
    memb_row = tt_memb[(tt_memb['orbit'] == orbit) & np.isclose(tt_memb['Rvir0'], rvir0)]
    if 'sim' in tt_memb.colnames: #<-- grid tables: sim == orbit
        memb_row = memb_row[memb_row['sim'] == orbit]
    assert len(memb_row) == 1, "expected one %s row for %s %.2f, got %i" % (memb_case, orbit, rvir0, len(memb_row))

    memb_use, memb_sc, memb_nd = gmm_selection(data_dict, noise=memb_noise, include_binaries=memb_include_binaries)
    x_memb = np.column_stack([observed(k, memb_sc, memb_nd, memb_use) for k in fit_keys])
    xe_memb = observed_errors(data_dict, memb_nd, memb_noise, memb_use)
    p_wide = p_cocoon_from_table(x_memb, memb_row, xe_memb)
    print("%s, %s %.2f pc: N = %i, f_wide (table) = %.3f, mean p_wide = %.3f, N(p_wide > 0.5) = %i"
          % (memb_case, orbit, rvir0, len(p_wide), memb_row['f_cocoon'][0], p_wide.mean(), (p_wide > 0.5).sum()))
    is_binary = (np.arange(len(memb_use)) >= data_dict['nsingles'])[memb_use] #<-- rows [nsingles:] are binaries
    return dict(case=memb_case, row=memb_row, p_wide=p_wide, is_binary=is_binary,
                phi2=observed('phi2', memb_sc, memb_nd, memb_use),
                vgsr=observed('v_gsr', memb_sc, memb_nd, memb_use))

memb = {ib: case_membership(corr_dd, corr_orbit, corr_rvir0, memb_noise, ib) for ib in [False, True]} #<-- key = include_binaries


#=====================================================================#
#   C2. FIGURE: |phi2| vs |v_gsr|, coloured by p_wide                   #
#=====================================================================#
# left: binaries as their CoM; right: with the undetected binaries' orbital motion in the RVs.
# show_widths: dashed lines at each component's 1 sigma (intrinsic widths from the table) in phi2 (vertical) and
#   v_gsr (horizontal), black dashed at the single-component fit's sigma, with a legend above each panel.
# output: plots/vr_phi2_correlation.pdf
show_widths = False    #<-- the component-width crosshairs (two-component + single-component fits)
mark_binaries = False  #<-- small black x over the binaries, right (with binaries) panel only

c_labels = [ "#F6D4BA",gd1_color,] #<-- results.py's demo-panel colormap: thin = red, wide = peach
cocoon_cmap = LinearSegmentedColormap.from_list('cocoon_cmap', c_labels)
norm_pc = Normalize(vmin=0, vmax=1)

### layout: both panels square (set_box_aspect) and the same size; the one colorbar is an inset
# hung off the right edge of the right panel, so it doesn't take any width away from that panel.
cbar_pad = 0.03  #<-- gap between the right panel and the colorbar [fraction of the panel width]
cbar_w   = 0.05  #<-- colorbar width [fraction of the panel width]

fig, axes = plt.subplots(1, 2, figsize=[16,8], sharex=True, sharey=True)
fig.subplots_adjust(wspace=0.08)

axes[0].text(0.05, 0.9, "Center of mass data", transform=axes[0].transAxes)
axes[1].text(0.05, 0.9, "With binaries", transform=axes[1].transAxes)

for ax, ib in zip(axes, [False, True]):
    m = memb[ib]
    order = np.argsort(m['p_wide']) #<-- wide component on top
    ax.scatter(np.abs(m['phi2'])[order], np.abs(m['vgsr'])[order], c=m['p_wide'][order],
               cmap=cocoon_cmap, norm=norm_pc,
               s=10, edgecolor='k', lw=0.1, rasterized=True)
    if mark_binaries and ib:
        b = m['is_binary']
        ax.scatter(np.abs(m['phi2'])[b], np.abs(m['vgsr'])[b], marker='x', c='k',
                   s=20, lw=0.5, rasterized=True)

    if show_widths:
        f_w = m['row']['f_cocoon'][0]
        for comp, col, lab, frac in [('S_ts', c_labels[0], 'thin', 1-f_w), ('S_c', c_labels[1], 'wide', f_w)]:
            s = np.array(m['row'][comp][0])
            ax.axvline(s[0], c='k', ls='-', lw=4)
            ax.axhline(s[-1], c='k', ls='-', lw=4)
            ax.axvline(s[0], c=col, ls='--', lw=1.5, label=r'%s ($f=%.2f$): $\sigma_{\phi_2}=%.2f^\circ$, $\sigma_{v}=%.2f$ km/s' % (lab, frac, s[0], s[-1]))
            ax.axhline(s[-1], c=col, ls='--', lw=1.5)

        ### the single-component fit to the same sample (gmm.py's BIC_one fit, S_1comp in the same table row)
        s1 = np.array(m['row']['S_1comp'][0])
        ax.axvline(s1[0], c='k', ls='--', lw=1, label=r'1 comp. ($f=1$): $\sigma_{\phi_2}=%.2f^\circ$, $\sigma_{v}=%.2f$ km/s' % (s1[0], s1[-1]))
        ax.axhline(s1[-1], c='k', ls='--', lw=1)
        ax.legend(loc='upper left', bbox_to_anchor=[-0.0,1.25],
                  fontsize=15, framealpha=0.5)

    ax.set_box_aspect(1)
    ax.set_xlim(1e-3, 10)
    ax.set_ylim(1e-3, 100)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'$|\Delta \phi_2|~[\degree]$')


axes[0].set_ylabel(r'$|\Delta v_{\rm GSR}|~[\rm km~s^{-1}]$')

cax = axes[1].inset_axes([1+cbar_pad, 0, cbar_w, 1])
cb = fig.colorbar(ScalarMappable(norm=norm_pc, cmap=cocoon_cmap), cax=cax)
cb.set_label(r'$p_{\rm wide}$')

plt.savefig(plot_path+'vr_phi2_correlation.pdf')

# %%
