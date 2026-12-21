#===================================================================================#
#   SUMMARY OF GD-1 VELOCITY DISPERSIONS: the literature vs what we measure on the  #
#   N-body GD-1 stream. (was the summary-of-dispersions cell of appendix.py)        #
#===================================================================================#
# x = the cases, y = a velocity dispersion [km/s]. every error bar is 16-84%, as in Nibauer+26.
#   literature (black):
#     - Jarvis+26 thin-stream sigma_v_gsr (2.49 +/- 0.28)
#     - Gialluca+21 GD-1 velocity dispersion (2.1 +/- 0.3)
#     - Nibauer+26 (nibauer_gd1.pdf, Sec. 2): sigma_Delta_vr in their three phi1 bins (circles, clumped and labelled
#       by bin) and their one global sigma_binary (open square)
#   ours, the rvir0 = sum_rvir GD-1 stream (gd1_color):
#     - one epoch, binary orbits included (sum_1ep_survey = DESI noise and selection: 679 stars with DESI errors,
#       a random 608 of those that pass the Jarvis+26 on-track cuts are fit): the single-component sigma_v_gsr of gmm.py's noisy binaries sample, median and sum_q over the 50 noise
#       draws of single_component_comparisons_mockobs.py's resampling table (the open circle at 3 pc in its figure,
#       the paper's Fig. 7)
#     - the Nibauer+26 method on the mock catalogs: NUTS samples made externally with exactly the Nibauer+26
#       codebase (data/jake_samples/sigma_binary_rvir<X>_post.fits, read as in jake_samples.py). one
#       sigma_dvr per phi1 bin (sigma_dvr_L / _M / _R = (-60,-40], (-40,-20], (-20,0] deg) and one shared
#       sigma_binary, for each of several draws ('draw' column). pooled = every draw's samples concatenated (each
#       draw has the same number, so equal weight), and the median and sum_q percentiles of that.
#     - rejecting RV-variable stars: Via-like mock observations, every star with two RV epochs ~5 yr apart, made
#       here in cells R1-R2. the median and sum_q percentiles over R2's RV-noise draws.
#     - the truth: std of the noiseless CoM v_gsr of that same Via sample (R2's S_true; one number for the whole
#       stream, not per phi1 bin).
# with rerun_via = False (the default) it reads only saved tables, no pickles (it still imports gmm / paf / petar,
#   so it needs petar_env). output: plots/dispersion_summary.pdf

# %%
import sys
repo_path = "/n/home02/amphillips/p27_nbody"
script_path = repo_path+"/scripts"
sys.path.append(script_path)
sys.path.append(repo_path) #<-- for gmm (this script is in paper/)

import os
import pickle
import numpy as np
import petar
from scipy.optimize import minimize
import astropy.units as u
from astropy.table import Table
import matplotlib.pyplot as plt
from tqdm import tqdm
plt.style.use(script_path+'/vedant.mplstyle')

import PETAR_ANALYSIS_FUNCTIONS as paf
import gmm
from gmm import pack_params, unpack_params, nll_flat

datapath = '/n/holystore01/LABS/itc_lab/Users/amphillips/p27_data_dicts/' #<-- the pickles (only read when rerun_via = True)
table_path = repo_path+"/data/gmm_tables/"
plot_path = repo_path+"/paper/plots/"
jake_samples_path = repo_path+"/data/jake_samples/"
resamp_dir = repo_path+"/data/noise_resampling/" #<------- THIS IS OK FOR DESI-LIKE STUFF BUT NOT NECESSARILY VIA YET

rvirs = [0.75, 1.5, 3, 6] #<-- also the grid's rvir_index order (0-3)

# %%
#=====================================================================#
#   settings + literature values                                     #
#=====================================================================#
sum_rvir = 3                 #<-- [pc] the samples exist for 0.75 and 3
sum_q = (16, 84)             #<-- percentiles for our error bars (pooled NUTS samples; R2's noise draws)
show_truth_line = True       #<-- dotted horizontal line at the truth across our cases
nuts_file = jake_samples_path+"sigma_binary_rvir%g_post.fits" % sum_rvir
sum_1ep_survey = 'desi'      #<-- whose noise draws the one-epoch point uses
rs_1ep_file = resamp_dir+"%s_noise_1comp_resampled_n50.fits" % sum_1ep_survey #<-- single_component_comparisons_mockobs.py
gd1_color = '#246569'        #<-- results.py's gd1_color (appendix.py recomputes it with gd1_color_from_results)

phi1_bins = [r"$(-60,-40]$", r"$(-40,-20]$", r"$(-20,0]$"]   #<-- [deg], Nibauer+26's bins
phi1_keys = ['sigma_dvr_L', 'sigma_dvr_M', 'sigma_dvr_R']    #<-- the same bins in the samples table

# literature values [km/s]: (median, -err, +err)
nib26_bins = [(1.7, 1.2, 1.2), (4.8, 1.2, 0.7), (3.7, 1.8, 1.2)] #<-- sigma_Delta_vr in phi1_bins
nib26_sb = (2.6, 1.4, 1.2)                                       #<-- sigma_binary
jarvis26_ts = (2.49, 0.28, 0.28)                                 #<-- thin-stream sigma_v_gsr
gialluca21 = (2.1, 0.3, 0.3)                                     #<-- velocity dispersion

# %%
#=====================================================================#
#   R1. VIA MOCK OBSERVATIONS, rejecting RV variables: settings + functions
#=====================================================================#
# the "rejecting RV variables" point:
#   1. the sample: every star gmm.py's via case fits with binary orbits (gmm.noisy_selection(dd, 'via', '_primaries'):
#      catalog-matched, good Gaia PMs, Via 1 hr rverr < 5 km/s, |v_gsr| < 30 km/s on the saved single-epoch draw).
#      a binary is one source.
#   2. two RV epochs per star, t = 0 and t ~ N(dt_mean_yr, dt_sd_yr). singles sit at their noiseless CoM v_gsr;
#      binaries move on a Keplerian RV curve about it, from their petar orbit (semi, ecc, masses; random
#      inclination, periapsis argument and phase: paf.get_orbital_params_from_binaries + paf.get_rvs).
#   3. each epoch gets a noise draw, N(0, rverr_via).
#   4. stars whose two epochs disagree are flagged as RV variable and removed: chi^2 of the epochs about their
#      mean, p < 0.1 (paf.get_detections, as in the science book).
#   5. one gaussian (with errors, so the width is intrinsic) on the rest's two-epoch means, error rverr/sqrt(2).
# steps 2-5 are repeated n_draws times on the same stars: every draw has new binary orientations and orbital phases,
#   epoch times and noise (each binary's petar orbit, i.e. semi-major axis, eccentricity and masses, is the sim's).
#   the figure plots the median and sum_q percentiles of the width over those draws. so the error bar includes
#   which fast binaries the chi^2 test happens to catch, which moves the answer by more than the noise alone does.
dt_mean_yr = 5.0   # [yr] the second epoch, ~ N(dt_mean_yr, dt_sd_yr)
dt_sd_yr = 6./12.  #<-- 6 months: the same as the for_jake/ catalogs' ~5 yr epoch (appendix.py's jake_epochs_yr)
n_draws = 50       # draws of the mock observations (steps 2-5)
via_seed = 2028    #<-- default_rng([via_seed, rvir_index]) makes every draw at that rvir0
rerun_via = False  #<-- True: remake the table below (a few min; reads every GD-1 pickle + the petar binaries)
via_file = resamp_dir+"via_rejecting_variables_n%i_dt%gyr_sd%gyr.fits" % (n_draws, round(dt_mean_yr, 2), round(dt_sd_yr, 2))


def fit_one_gaussian(v, e):
    """
    one gaussian in v with per-star 1 sd errors e (Powell on gmm.nll_flat, min_components=1).
    returns mu, sigma (sigma intrinsic, i.e. deconvolved with e).
    """
    theta0 = pack_params(np.array([]), np.zeros((1, 1)), np.array([[np.std(v)]]))
    res = minimize(nll_flat, x0=theta0, args=(v[:, None], 1, e[:, None]), method='Powell',
                   options={'maxiter': 100000, 'maxfev': 100000})
    _, mu, sig = unpack_params(res.x, K=1, min_components=1)
    return mu[0, 0], sig[0, 0]


def load_present_day_binaries(dd, rvir, orbit='gd1', stellar_pop='hm', copies=range(5)):
    """
    (a copy of appendix.py's, which A1 uses: change both together.)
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


def load_via_sample(rvir):
    """
    step 1 above for the GD-1 sim at rvir: the stars, and what step 2 needs from the sim. returns a dict:
        is_binary  (N_obs,)   bool
        v_com      (N_obs,)   noiseless CoM v_gsr [km/s] (residual about the track)
        rverr      (N_obs,)   Via 1 hr RV error [km/s]
        binaries   the petar Binary object of every binary in the snapshot
        v_com_bin  noiseless CoM v_gsr of every binary in the snapshot (the RV curves' v0)
        bin_row    (n_bin,)   the sample's binaries' rows in those two (pickle row j = binary j - nsingles)
    """
    with open(datapath+"gd1_%.2f.pickle"%rvir, 'rb') as handle:
        dd = pickle.load(handle)
    ns = dd['nsingles']
    v_com_all = dd['sc_straighter']['v_gsr']

    idx = np.flatnonzero(gmm.noisy_selection(dd, 'via', '_primaries'))
    is_binary = idx >= ns #<-- CoM/luminous ordering is [singles, binaries]
    rverr = dd['noise_catalog_photometry_primaries']['rverr_via'][idx]
    if not np.all(np.isfinite(rverr)):
        raise ValueError("rvir %.2f: non-finite Via errors in the sample" % rvir)
    return {'is_binary': is_binary, 'v_com': v_com_all[idx], 'rverr': rverr,
            'binaries': load_present_day_binaries(dd, rvir), 'v_com_bin': v_com_all[ns:],
            'bin_row': idx[is_binary] - ns}


def observe_two_epochs(s, rng):
    """
    steps 2-3 above for the sample s (load_via_sample): (N_obs, 2) observed v_gsr [km/s]. new binary orientations
    and phases, epoch times and noise from rng every call.
    """
    N_obs, b = len(s['rverr']), s['is_binary']
    orb_params = paf.get_orbital_params_from_binaries(s['binaries'], s['v_com_bin'], rng=rng) #<-- [v0, K, w, phi0, e, P/day]
    t_obs = np.column_stack([np.zeros(N_obs), rng.normal(dt_mean_yr, dt_sd_yr, size=N_obs) * 365.25]) # [day]
    v_true = np.repeat(s['v_com'][:, None], 2, axis=1)
    v_true[b] = paf.get_rvs(orb_params[s['bin_row']], t_obs[b], verbose=False)
    return v_true + rng.normal(0., 1., size=(N_obs, 2)) * s['rverr'][:, None]


def reject_variables(v_epochs, rverr):
    """
    steps 4-5 above. v_epochs (N, 2) observed v_gsr, rverr (N,) the error of each epoch.
    returns mu, sigma_v_gsr (intrinsic), flagged ((N,) bool, True = RV variable, removed).
    """
    # get_detections' third argument only feeds its second output (unused here)
    undet, _ = paf.get_detections(rverr[:, None], v_epochs, np.zeros(len(rverr))*u.km/u.s, bool_arr='undet')
    flagged = ~undet
    v_mean, e_mean = v_epochs.mean(axis=1), rverr/np.sqrt(2)
    mu, sig = fit_one_gaussian(v_mean[~flagged], e_mean[~flagged])
    return mu, sig, flagged

# %%
#=====================================================================#
#   R2. VIA MOCK OBSERVATIONS: make (rerun_via) or load the table     #
#=====================================================================#
# output: via_file = data/noise_resampling/via_rejecting_variables_n<n_draws>_dt<..>yr_sd<..>yr.fits, one row per
#   (Rvir0, draw): N_obs, N_fit (stars kept), n_flagged, n_flagged_bin (of which true binaries), M_vgsr, S_vgsr (the
#   measurement), S_true (std of the noiseless CoM v_gsr of the N_obs stars: the truth).
if rerun_via:
    os.makedirs(resamp_dir, exist_ok=True)
    via_rows = []
    for rvir_index, rvir in enumerate(rvirs):
        rng = np.random.default_rng([via_seed, rvir_index])
        s = load_via_sample(rvir)
        N_obs = len(s['rverr'])
        for d in tqdm(range(n_draws), desc='%.2f pc' % rvir):
            mu, sig, flagged = reject_variables(observe_two_epochs(s, rng), s['rverr'])
            via_rows.append({'orbit': 'gd1', 'Rvir0': rvir, 'draw': d, 'N_obs': N_obs, 'N_fit': int((~flagged).sum()),
                             'n_flagged': int(flagged.sum()), 'n_flagged_bin': int((flagged & s['is_binary']).sum()),
                             'M_vgsr': mu, 'S_vgsr': sig, 'S_true': np.std(s['v_com'])})
    t_via = Table(rows=via_rows)
    t_via.meta['SURVEY'] = 'via'
    t_via.meta['DTMEANYR'] = dt_mean_yr
    t_via.meta['DTSDYR'] = dt_sd_yr
    t_via.meta['NDRAW'] = n_draws
    t_via.meta['SEED'] = via_seed
    t_via.meta['COMMENTS'] = ['gmm.py via binaries sample, every star with two epochs on mock Keplerian RV curves',
                              'RV variables (paf.get_detections, p < 0.1) removed, one gaussian on the two-epoch means']
    t_via.write(via_file, overwrite=True)
    print("wrote", via_file)
elif not os.path.exists(via_file):
    raise FileNotFoundError("%s not found: set rerun_via = True" % via_file)

t_via = Table.read(via_file, format='fits')

# %%
#=====================================================================#
#   ours: load + summarize                                           #
#=====================================================================#
def summary(x, q=sum_q):
    """(median, median - p_lo, p_hi - median) of the samples x."""
    lo, med, hi = np.percentile(np.ravel(x), [q[0], 50, q[1]])
    return med, med - lo, hi - med

# the Nibauer+26 method, pooled over draws
samp = Table.read(nuts_file, format='fits')
draws, n_per_draw = np.unique(samp['draw'], return_counts=True)
assert np.all(n_per_draw == n_per_draw[0]), "draws have different numbers of samples: pooling wouldn't be equal weight"
nib_ours_bins = [summary(samp[k]) for k in phi1_keys]
nib_ours_sb = summary(samp['sigma_binary'])

# rejecting variables (Via, every star 2 epochs) and the truth: R2's table
t_flag = t_via[np.isclose(t_via['Rvir0'], sum_rvir)]
assert len(t_flag) > 0, "no rvir0 = %g rows in %s" % (sum_rvir, via_file)
flag_ours = summary(t_flag['S_vgsr'])
truth_ours = t_flag['S_true'][0]

# one epoch, binary orbits included, single gaussian
t_1ep = Table.read(rs_1ep_file, format='fits')
assert t_1ep.meta['SURVEY'] == sum_1ep_survey, "%s is for survey %s" % (rs_1ep_file, t_1ep.meta['SURVEY'])
sel_1ep = (t_1ep['include_binaries'] == True) & np.isclose(t_1ep['Rvir0'], sum_rvir)
assert sel_1ep.sum() > 0, "no binaries, rvir0 = %g rows in %s" % (sum_rvir, rs_1ep_file)
s_1ep = t_1ep['S_1comp'][sel_1ep][:, -1] #<-- (phi2, v_phi1, v_phi2, v_gsr) order
n_1ep = int(np.median(t_1ep['N_fit'][sel_1ep]))
onee_ours = summary(s_1ep)

print("one epoch, binary orbits included (%s, median %i stars): %.3f -%.3f +%.3f km/s over %i noise draws;"
      " saved draw %.3f" % (sum_1ep_survey, n_1ep, *onee_ours, len(s_1ep), t_1ep['S_1comp_saved'][sel_1ep][0, -1]))
print("Nibauer+26 method, rvir0 = %g pc, pooled over %i draws of %i samples (median, -/+ to the %i-%i%%, km/s):"
      % (sum_rvir, len(draws), n_per_draw[0], *sum_q))
for lab, k, v in zip(phi1_bins, phi1_keys, nib_ours_bins):
    print("  %-8s phi1 %-12s %.2f -%.2f +%.2f   (per-draw medians %s)"
          % (k[-1], lab.strip('$'), *v, np.round([np.median(samp[k][samp['draw'] == d]) for d in draws], 2)))
print("  sigma_binary           %.2f -%.2f +%.2f   (per-draw medians %s)"
      % (*nib_ours_sb, np.round([np.median(samp['sigma_binary'][samp['draw'] == d]) for d in draws], 2)))
print("rejecting variables (Via, every star 2 epochs): %.3f -%.3f +%.3f km/s over %i draws; %i stars, %i-%i kept"
      % (*flag_ours, len(t_flag), t_flag['N_obs'][0], t_flag['N_fit'].min(), t_flag['N_fit'].max()))
print("truth (noiseless CoM std, Via sample of %i): %.3f km/s" % (t_flag['N_obs'][0], truth_ours))

# %%
#=====================================================================#
#   FIGURE                                                           #
#=====================================================================#
lit_color = 'k'
ss_kw = dict(marker='o', ms=11, capsize=4, elinewidth=2, ls='none')                       #<-- stream dispersions
sb_kw = dict(marker='s', ms=11, capsize=4, elinewidth=2, ls='none', mfc='white', mew=2)   #<-- sigma_binary
ss_small_kw = dict(ss_kw, ms=4) #<-- smaller marker for the one-epoch and rejecting-variables points (tight bars)
def errpt(ax, x, v, color, **kw):
    yerr = None if (v[1] == 0 and v[2] == 0) else [[v[1]], [v[2]]]
    ax.errorbar([x], [v[0]], yerr=yerr, color=color, mec=color, **kw)

def binned_group(ax, x0, bins, sb, color):
    """three phi1-bin dispersions clumped around x0 - 0.15 (labelled by bin), and sigma_binary at x0 + 0.4."""
    for k, (lab, v) in enumerate(zip(phi1_bins, bins)):
        xk = x0 + (k - 1)*d_ss - 0.15
        errpt(ax, xk, v, color, **ss_kw)
        ax.text(xk, v[0] + v[2] + 0.12, lab, rotation=90, ha='center', va='bottom', fontsize=12, color=color)
    errpt(ax, x0 + 0.4, sb, color, **sb_kw)

x_jar, x_gia, x_nib, x_1ep, x_nibo, x_flag, x_true = 0, 1.1, 2.35, 3.75, 5.15, 6.5, 7.6
d_ss = 0.17                  #<-- spacing of the clumped phi1 bins
x_div = 0.5*(x_nib + 0.4 + x_1ep) #<-- literature | ours

fig, ax = plt.subplots(figsize=(18, 6))

errpt(ax, x_jar, jarvis26_ts, lit_color, **ss_kw)
errpt(ax, x_gia, gialluca21, lit_color, **ss_kw)
binned_group(ax, x_nib, nib26_bins, nib26_sb, lit_color)

errpt(ax, x_1ep, onee_ours, gd1_color, **ss_small_kw)
binned_group(ax, x_nibo, nib_ours_bins, nib_ours_sb, gd1_color)
errpt(ax, x_flag, flag_ours, gd1_color, **ss_small_kw)
ax.plot([x_true], [truth_ours], marker='x', ms=11, color=gd1_color, ls='none')
if show_truth_line:
    ax.axhline(truth_ours, color=gd1_color, lw=1.2, ls=':', zorder=0)

ax.axvline(x_div, color='0.6', lw=1, ls='--')
ax.set_xlim(x_jar - 0.6, x_true + 0.6)
ax.text(0.025, 0.95, "literature GD-1 dispersions", ha='left', va='top', fontsize=16, color=lit_color,
        transform=ax.transAxes)
ax.text(x_div + 0.12, 0.95, r"this work: $R_{\rm vir,0}$ = %g pc mock GD-1" % sum_rvir, #<-- x in data coords
        ha='left', va='top', fontsize=16, color=gd1_color, transform=ax.get_xaxis_transform())

ax.set_xticks([x_jar, x_gia, x_nib, x_1ep, x_nibo, x_flag, x_true])
ax.set_xticklabels(["Jarvis+26\nthin stream", "Gialluca+21", "Nibauer+26",
                    "From Fig. 7\nsingle epoch,\nbinaries included\n(%s noise,\n%i stars)"
                    % ({'desi': 'DESI', 'via': 'Via'}[sum_1ep_survey], n_1ep),
                    "Nibauer+26 method\n(pooled over\n%i draws)" % len(draws),
                    "rejecting\nRV variables\n(Via noise, all stars\n2 epochs)", "truth\n(noiseless\nstd)"],
                   fontsize=14)
ax.tick_params(axis='x', which='both', length=0)
ax.set_ylim(0, 7)
ax.set_ylabel("velocity dispersion [km/s]")
ax.legend(handles=[plt.Line2D([], [], color='0.3', marker='o', ms=11, ls='none'),
                   plt.Line2D([], [], color='0.3', marker='s', ms=11, ls='none', mfc='white', mew=2)],
          labels=[r"$\sigma_{v_r}$", r"$\sigma_{\rm binary}$"], loc='upper right', fontsize=20,
          bbox_to_anchor=(1, 0.9))

plt.savefig(plot_path+"dispersion_summary.pdf", dpi=300, bbox_inches='tight')
# %%
