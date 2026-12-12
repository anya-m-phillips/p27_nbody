#--------------------------------------------------------------#
#  APPENDIX FIGURES                                              #
#--------------------------------------------------------------#
# everything that goes in the paper's appendix, as a notebook (# %% cells). sections:
#
#   setup  imports, paths, gd1_color, functions shared by A and B (the multi-epoch likelihood, ...)
#   A.  the analogous measurement to Nibauer+26: NUTS on mock GD-1 RV catalogs (160 stars, 35 with a second
#       epoch), Nibauer+26's priors and independent-epoch likelihood (their Eq. 1).
#         A1  the mock catalogs (for_jake/)                                   toggle: rebuild_jake_catalogs
#         A2  NUTS model + settings (no sampling)
#         A3  NUTS over 50 random draws of the stars + repeats, rvir0 = 3 pc  toggle: rerun_nuts_draws (~9 min)
#         A4  FIGURE: joint posteriors (sigma_binary, sigma_stream) of a few single draws -> the degeneracy
#         A5  FIGURE: the resulting sigma_stream measurement, with an error bar, on the single-component
#             (sigma_phi2, sigma_v_gsr) comparison figure
#   B.  Via-like observations, two epochs, stars flagged as RV variable (chi^2 test) removed
#         B1  settings + functions
#         B2  the f_repeat scan                                                toggle: run_scan (a few min)
#         B3  FIGURE: sigma_v_gsr vs f_repeat, one panel per rvir0
#   C.  the correlation between |phi2| and |v_gsr| offsets, coloured by wide-component membership
#         C1  load one pickle + the gmm.py membership helpers
#         C2  FIGURE: |phi2| vs |v_gsr|, CoM and with binary orbits
#   D.  extras, NOT in the paper (kept so the readme's NUTS / scan results can be reproduced)
#         D1  NUTS, one draw of the repeats, every rvir0 x survey x baseline   toggle: rerun_nuts_grid (~2.5 min)
#         D2  NUTS draws summary vs rvir0
#         D3  per-draw NUTS medians
#         D4  pooled joint + marginal posterior (corner)
#         D5  NUTS with every Via star repeated                               toggle: rerun_nuts_allrep (~1 min)
#         D6  sigma_binary vs f_repeat (B's scan; only meaningful for sb_mode 'fit' / 'dv')
#
# every slow step has a toggle: False (the default) = just read what's saved in data/ (and raise if it isn't
#   there); True = run it again and overwrite the saved files.
# the setup cells always have to be run first; each section after that only needs its own earlier cells
#   (D needs A2/A3, D6 needs B1).
# (moved here on 11 Dec 2026 from single_component_comparisons_mockobs.py (A, B, D) and
#  galactocentric_dispersions.py (C); see log.md.)

# %%
#=====================================================================#
#   setup: imports and paths                                           #
#=====================================================================#
import sys
repo_path = "/n/home02/amphillips/p27_nbody"
script_path = repo_path+"/scripts"
sys.path.append(script_path)

import os
import pickle
import numpy as np
import petar
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter
import astropy.units as u
from astropy.table import Table
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
import cmasher as cmr
plt.style.use(script_path+'/vedant.mplstyle')

from tqdm import tqdm
from pygaia.errors.astrometric import total_position_uncertainty
import PETAR_ANALYSIS_FUNCTIONS as paf
import gmm
from gmm import (measurement_errors, binary_excess_array,
                 pack_params, unpack_params, nll_flat, N_jarvis)

datapath = '/n/netscratch/conroy_lab/Lab/amphillips/p27_data_dicts/' #<-- the pickles
table_path = repo_path+"/data/gmm_tables/"
plot_path = repo_path+"/plots/"
nuts_samples_path = repo_path+"/data/nuts_samples/" #<-- raw NUTS samples, .npz (gitignored)
jake_path = repo_path+"/for_jake/"                  #<-- the mock catalogs (A1)
jake_truth_path = repo_path+"/data/for_jake_truth/" #<-- their per-star truth, not for sending
resamp_dir = repo_path+"/data/noise_resampling/"    #<-- single-component widths over noise draws (A5)

rvirs = [0.75, 1.5, 3, 6] #<-- also the grid's rvir_index order (0-3)
missing_epoch_err = 1e4   # km/s: the "error" on an epoch a star doesn't have, so it drops out of the likelihood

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
    ccc = (hm_colors[:-1] + lm_colors[::-1])[:-1][1:]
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
#   setup: functions shared by sections A and B                         #
#=====================================================================#
def fit_one_component(x, xe, sb=None):
    """
    single gaussian, Powell on nll_flat (min_components=1), as in gmm.py's BIC_one fit. single epoch.
    x  : (N, K) data; xe : (N, K) 1 sd errors or None
    sb : optional fixed sigma_binary array, broadcastable to x's shape (gmm.binary_excess_array)
    returns mu, sigma (K-vectors; sigma intrinsic, i.e. deconvolved with xe and sb)
    """
    theta0 = pack_params(np.array([]), np.zeros((1, x.shape[1])), x.std(axis=0)[None, :])
    res = minimize(nll_flat, x0=theta0, args=(x, 1, xe, sb), method='Powell',
                    options={'maxiter': 100000, 'maxfev': 100000})
    _, mu, sig = unpack_params(res.x, K=x.shape[1], min_components=1)
    return mu[0], sig[0]


#---------------------------------------------------------------------#
#   multi-epoch likelihood (derivation: memos/multiepoch_likelihood/)    #
#---------------------------------------------------------------------#
def multiepoch_nll_per_star(v, v_err, mu, sigma_stream, sigma_binary, shared_stream=True, xp=np):
    """
    -ln L for each star's epochs, (N,).
    v, v_err : (N, n_epochs) measured v_gsr and 1 sd errors [km/s]; a missing epoch is any finite v
               with v_err = missing_epoch_err (it then contributes ~nothing).
    xp : the array module, np (default) or jax.numpy (so NUTS can differentiate it; needs x64,
         since missing_epoch_err^2 = 1e8).

    shared_stream=True (default):
        v_i ~ MVN(mu 1, C_i),  C_i = D_i + sigma_stream^2 1 1^T,  D_i = diag(v_err_ik^2 + sigma_binary^2)
        i.e. the star's systemic velocity is ONE draw from the stream, shared by its epochs, and the
        binary motion + noise are independent from epoch to epoch. with Sherman-Morrison
        (A = sum_k 1/d_k, B = sum_k r_k/d_k, r = v - mu):
            ln det C = sum_k ln d_k + ln(1 + sigma_stream^2 A)
            r C^-1 r = sum_k r_k^2/d_k - sigma_stream^2 B^2 / (1 + sigma_stream^2 A)
        one epoch reduces to N(v | mu, err^2 + sigma_binary^2 + sigma_stream^2).
    shared_stream=False (Nibauer+26's Eq. 1):
        prod_k N(v_ik | mu, err_ik^2 + sigma_binary^2 + sigma_stream^2), every epoch independent.
        sigma_binary and sigma_stream only enter as a sum of squares, so they're degenerate.
    """
    v, v_err = xp.atleast_2d(v), xp.atleast_2d(v_err)
    s2 = sigma_stream**2
    d = v_err**2 + sigma_binary**2
    if not shared_stream:
        d, s2 = d + s2, 0.0
    r = v - mu
    A = xp.sum(1.0/d, axis=1)
    B = xp.sum(r/d, axis=1)
    denom = 1.0 + s2*A
    logdet = xp.sum(xp.log(d), axis=1) + xp.log(denom)
    chi2 = xp.sum(r**2/d, axis=1) - s2*B**2/denom
    return 0.5*(chi2 + logdet + v.shape[1]*np.log(2*np.pi))


def nll_multiepoch(theta, v, v_err, sigma_binary=None, shared_stream=True):
    """
    total -ln L = sum over stars of multiepoch_nll_per_star.
    theta = [mu, ln sigma_stream, ln sigma_binary]   if sigma_binary is None (fit it), or
            [mu, ln sigma_stream]                    if sigma_binary is a number (held fixed, e.g. 0).
    """
    mu, sigma_stream = theta[0], np.exp(theta[1])
    sb = np.exp(theta[2]) if sigma_binary is None else sigma_binary
    nll = np.sum(multiepoch_nll_per_star(v, v_err, mu, sigma_stream, sb, shared_stream=shared_stream))
    return nll if np.isfinite(nll) else np.inf


def fit_multiepoch(v, v_err, sigma_binary=None, shared_stream=True):
    """
    maximum likelihood of nll_multiepoch. sigma_binary=None fits it; a number holds it fixed.
    ln sigma is bounded to [-10, 6] (4.5e-5 to 400 km/s), so a width at ~0 = unresolved (see readme).
    NOT Powell: its first line search throws ln sigma_stream onto the lower bound, where the likelihood
    is flat (sigma^2 -> 0), and it stays there (on synthetic data: nll 8 worse than the truth). so
    L-BFGS-B and Nelder-Mead from the same start, keeping the lower nll (they agree on synthetic data).
    returns mu, sigma_stream, sigma_binary, result
    """
    v1 = v[:, 0]
    sd = np.std(v1)
    theta0 = [np.median(v1), np.log(sd/np.sqrt(2))]
    bounds = [(None, None), (-10., 6.)]
    if sigma_binary is None:
        theta0.append(np.log(sd/np.sqrt(2)))
        bounds.append((-10., 6.))
    fits = [minimize(nll_multiepoch, x0=np.array(theta0), args=(v, v_err, sigma_binary, shared_stream),
                     method=method, bounds=bounds, options={'maxiter': 100000})
            for method in ['L-BFGS-B', 'Nelder-Mead']]
    res = min(fits, key=lambda r: r.fun)
    sb = np.exp(res.x[2]) if sigma_binary is None else sigma_binary
    return res.x[0], np.exp(res.x[1]), sb, res


def epoch_arrays(v_epochs, rverr, repeat):
    """
    (N, 2) v and v_err for the likelihood: stars in `repeat` keep both epochs; the rest keep epoch 0
    and get missing_epoch_err on epoch 1 (its v set to epoch 0's, any finite value would do).
    """
    v = v_epochs.copy()
    v_err = np.repeat(rverr[:, None], v_epochs.shape[1], axis=1)
    v[~repeat, 1:] = v[~repeat, :1]
    v_err[~repeat, 1:] = missing_epoch_err
    return v, v_err


def load_present_day_binaries(dd, rvir, orbit='gd1', stellar_pop='hm', copies=range(5)):
    """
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
# the input to every NUTS fit in A and D: one catalog per rvir0 x survey, for_jake/rvir0<X>_<desi|via>.fits,
#   plus the per-star truth in data/for_jake_truth/<same>_truth.fits (not for sending). ~40 s to rebuild.
#   rebuild_jake_catalogs = False: just check the files are there. True: rebuild them (seeded, so they come out
#   identical unless something upstream changed). NB for_jake/ is what was sent to Jake.
#
# which stars: the catalog-matched stars of the binaries case (cut_for_catalog_photometry_primaries &
#   matched_to_catalog_photometry_primaries), i.e. the progenitor (2 rtid) and remnants removed, and the
#   1-99 percentile trim + |v_gsr,primary| < 30 km/s outlier cuts applied. NO error-based quality cuts:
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
# phi2 and vr_k are RESIDUALS about our stream track (orbit + degree-5 polynomial straightening, as fit by
#   gmm.py); phi2_track / vr_track are that track at each star's phi1, so phi2 + phi2_track and
#   vr_k + vr_track are the absolute GD1Koposov10 phi2 and v_gsr (reflex-corrected) of the system's CoM track.
#   phi1 is absolute.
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

    # epoch times [yr] and noiseless velocities (residuals about the track)
    t_yr = np.column_stack([rng.normal(m, s, size=N) if s > 0 else np.full(N, m) for m, s in jake_epochs_yr])
    v_com = sc_com['v_gsr'][idx]
    v_true = np.repeat(v_com[:, None], len(jake_epochs_yr), axis=1)
    v_true[b] = paf.get_rvs(orb_params_all[idx[b] - ns], t_yr[b]*365.25, verbose=False) #<-- days, as P is
    v_obs = v_true + rng.normal(0., 1., size=v_true.shape) * rverr[:, None]

    # track at each star's phi1 = absolute (CoM) - residual
    phi2_track = coords_obs.phi2.deg[idx] - sc_com['phi2'][idx]
    vr_track = coords_obs.radial_velocity.to(u.km/u.s).value[idx] - sc_com['v_gsr'][idx]

    cat = Table()
    cat['phi1'] = (sc_com['phi1'][idx] + nd['phi1'][idx]) * u.deg
    cat['phi1_err'] = pos_err * u.deg
    cat['phi2'] = (sc_pri['phi2'][idx] + nd['phi2'][idx]) * u.deg
    cat['phi2_err'] = pos_err * u.deg
    for k in range(len(jake_epochs_yr)):
        cat['vr_%i' % k] = v_obs[:, k] * u.km/u.s
        cat['vr_%i_err' % k] = rverr * u.km/u.s
    for k in range(len(jake_epochs_yr)):
        cat['t_%i' % k] = t_yr[:, k] * u.yr
    cat['phi2_track'] = phi2_track * u.deg
    cat['vr_track'] = vr_track * u.km/u.s

    truth = Table()
    truth['phi1'] = cat['phi1']
    truth['is_binary'] = b
    truth['phi2_true'] = sc_pri['phi2'][idx] * u.deg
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
            cat.meta['COMMENTS'] = ['phi2, vr_k: residuals about the stream track; add phi2_track, vr_track for absolute',
                                    'phi1, phi2 in the GD1Koposov10 frame; vr = reflex-corrected v_gsr',
                                    'noise included; no error-based quality cuts']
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
#   A2. NUTS: model, sample selection, settings (no sampling here)     #
#=====================================================================#
# posteriors for the stream's v_gsr dispersion and a global sigma_binary from the A1 catalogs, sampled with
#   numpyro's NUTS as Nibauer+26 do. no phi2 / stream width.
# the sample: nuts_n_obs = 160 stars (Nibauer+26: 160 GD-1 stars), of which nuts_n_repeat = 35 random ones have
#   a second epoch (Nibauer+26: 35). every star has vr_0; a repeat's second epoch is vr_1 (~1 yr later) or vr_2
#   (~5 yr later), per nuts_baselines.
# the likelihood: multiepoch_nll_per_star (with xp = jax.numpy), on the (N, 2) arrays from epoch_arrays, i.e.
#   exactly the ML fits' likelihood. nuts_shared_stream = True is the shared stream term; False is the
#   independent-epoch form of Nibauer+26's Eq. 1 (sigma_binary and sigma_stream degenerate, see the readme).
# the priors: sigma_stream ~ HalfNormal(10 km/s), sigma_binary ~ HalfNormal(10 km/s) TRUNCATED at sb_cap, the
#   repeats' epoch-to-epoch scatter: 'std' = std(dv)/sqrt 2 (dv = second epoch - vr_0; the per-epoch scatter a
#   difference of two epochs implies, noise included, so an upper bound on the binary term), or 'max' =
#   max |dv|/sqrt 2 (the largest single star's). mu ~ N(0, 10 km/s) (velocities are residuals about the track;
#   Nibauer+26's zero-point prior).
# the truth columns (from data/for_jake_truth/): S_true = std of the noiseless CoM v_gsr over the sample;
#   sigma_binary_rms = rms of the true binary motion (v_true_k - v_com) over the sample at both epochs used.
import jax
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from numpyro.diagnostics import summary as numpyro_summary
numpyro.enable_x64() #<-- missing epochs have err^2 = missing_epoch_err^2 = 1e8: float32 isn't enough
jnp = jax.numpy

nuts_n_obs = 160          # stars per fit (Nibauer+26: 160)
nuts_n_repeat = 35        # of which this many (random) have a second epoch (Nibauer+26: 35)
nuts_baselines = {'1yr': 1, '5yr': 2} #<-- name -> which of the catalog's epochs is the repeats' second one (D1)
nuts_surveys = ['desi', 'via']        #<-- (D1)
nuts_prior_scale = 10.    # km/s, half-normal scale on sigma_stream and sigma_binary (Nibauer+26)
nuts_mu_prior_scale = 10. # km/s, N(0, .) on mu
nuts_shared_stream = False # True: shared stream term; False: Nibauer+26's Eq. 1 (independent epochs)
nuts_sb_cap = 'std'       # 'std': sigma_binary <= std(dv)/sqrt 2 over the repeats; 'max': <= max |dv|/sqrt 2
nuts_seed = 7
nuts_mcmc_kwargs = dict(num_warmup=1000, num_samples=2000, num_chains=4, chain_method='sequential',
                        progress_bar=False)
nuts_tag = "N%i_rep%i_%s_cap%s" % (nuts_n_obs, nuts_n_repeat, 'shared' if nuts_shared_stream else 'indep',
                                   nuts_sb_cap)
nuts_meta = {'STREAM': 'GD-1 (mock)', 'SOURCE': 'for_jake/ catalogs', 'PRIOR': nuts_prior_scale,
             'MUPRIOR': nuts_mu_prior_scale, 'SBCAP': nuts_sb_cap,
             'LIKELIHD': 'shared' if nuts_shared_stream else 'indep', 'SEED': nuts_seed,
             'NWARMUP': nuts_mcmc_kwargs['num_warmup'], 'NSAMPLE': nuts_mcmc_kwargs['num_samples'],
             'NCHAIN': nuts_mcmc_kwargs['num_chains']} #<-- header of every NUTS table

def jake_nuts_pool(rvir, survey):
    """
    every star of the A1 catalog for (rvir, survey) with finite errors and velocities (the pool the 160 are
    drawn from when nuts_draw_vary_stars). returns (cat, truth), rows in catalog order.
    """
    fname = "rvir0%g_%s" % (rvir, survey)
    cat = Table.read(jake_path+fname+".fits")
    truth = Table.read(jake_truth_path+fname+"_truth.fits")
    if not np.array_equal(np.asarray(cat['phi1']), np.asarray(truth['phi1'])):
        raise ValueError(fname+": catalog and truth rows don't line up")
    v3 = np.column_stack([np.asarray(cat['vr_%i' % k]) for k in range(cat.meta['NEPOCH'])])
    ok = np.isfinite(np.asarray(cat['vr_0_err'])) & np.all(np.isfinite(v3), axis=1)
    return cat[ok], truth[ok]

def jake_nuts_sample(rvir, survey, n_obs, n_repeat, rng):
    """
    the brightest n_obs stars (finite errors and velocities) of the A1 catalog for (rvir, survey), and a random
    n_repeat of them flagged as repeats. returns (cat, truth, repeat), rows in catalog order.
    """
    fname = "rvir0%g_%s" % (rvir, survey)
    cat = Table.read(jake_path+fname+".fits")
    truth = Table.read(jake_truth_path+fname+"_truth.fits")
    if not np.array_equal(np.asarray(cat['phi1']), np.asarray(truth['phi1'])):
        raise ValueError(fname+": catalog and truth rows don't line up")
    v3 = np.column_stack([np.asarray(cat['vr_%i' % k]) for k in range(cat.meta['NEPOCH'])])
    ok = np.isfinite(np.asarray(cat['vr_0_err'])) & np.all(np.isfinite(v3), axis=1)
    idx = np.flatnonzero(ok)
    idx = np.sort(idx[np.argsort(np.asarray(truth['mG'])[idx])[:n_obs]])
    repeat = np.zeros(len(idx), dtype=bool)
    repeat[rng.choice(len(idx), size=n_repeat, replace=False)] = True
    return cat[idx], truth[idx], repeat

def sigma_binary_cap(v_epochs, repeat, how='std'):
    """upper bound on sigma_binary from the repeats' dv = v_1 - v_0 (observed): std(dv)/sqrt 2 or max|dv|/sqrt 2."""
    dv = v_epochs[repeat, 1] - v_epochs[repeat, 0]
    if how == 'std':
        return np.std(dv, ddof=1)/np.sqrt(2)
    if how == 'max':
        return np.max(np.abs(dv))/np.sqrt(2)
    raise ValueError("how must be 'std' or 'max', got %r" % (how,))

def nuts_model(v, v_err, sb_cap, shared_stream=True):
    """numpyro model: Nibauer+26's half-normal priors, sigma_binary truncated at sb_cap; the multi-epoch likelihood."""
    mu = numpyro.sample('mu', dist.Normal(0., nuts_mu_prior_scale))
    sigma_stream = numpyro.sample('sigma_stream', dist.HalfNormal(nuts_prior_scale))
    sigma_binary = numpyro.sample('sigma_binary', dist.TruncatedNormal(0., nuts_prior_scale, low=0., high=sb_cap))
    numpyro.factor('lnL', -jnp.sum(multiepoch_nll_per_star(v, v_err, mu, sigma_stream, sigma_binary,
                                                            shared_stream=shared_stream, xp=jnp)))

def nuts_fit_row(cat, truth, repeat, k2, key_seed):
    """one NUTS fit (nuts_model) with the repeats' second epoch = vr_<k2>. returns (row dict, samples dict)."""
    rverr = np.asarray(cat['vr_0_err'])
    is_bin = np.asarray(truth['is_binary'])
    v_com = np.asarray(truth['v_com'])
    v_epochs = np.column_stack([np.asarray(cat['vr_0']), np.asarray(cat['vr_%i' % k2])])
    v, v_err = epoch_arrays(v_epochs, rverr, repeat)
    sb_cap = sigma_binary_cap(v_epochs, repeat, nuts_sb_cap)
    mcmc = MCMC(NUTS(nuts_model), **nuts_mcmc_kwargs)
    mcmc.run(jax.random.PRNGKey(key_seed), #<-- FITS columns are big-endian (>f8), which jax refuses
             v=jnp.asarray(v.astype(np.float64)), v_err=jnp.asarray(v_err.astype(np.float64)), sb_cap=sb_cap,
             shared_stream=nuts_shared_stream)
    s = {key: np.asarray(val) for key, val in mcmc.get_samples().items()}
    diag = numpyro_summary(mcmc.get_samples(group_by_chain=True))
    v_true2 = np.column_stack([np.asarray(truth['v_true_0']), np.asarray(truth['v_true_%i' % k2])])
    row = {'epoch2': k2, 'dt_mean_yr': cat.meta['T%iMEAN' % k2], 'dt_sd_yr': cat.meta['T%iSD' % k2],
           'N_obs': len(cat), 'N_repeat': int(repeat.sum()), 'n_bin': int(is_bin.sum()),
           'n_bin_repeat': int((is_bin & repeat).sum()), 'sb_cap': sb_cap,
           'S_true': np.std(v_com), 'sigma_binary_rms': np.sqrt(np.mean((v_true2 - v_com[:, None])**2))}
    for p in ['sigma_stream', 'sigma_binary', 'mu']:
        p16, p50, p84 = np.percentile(s[p], [16, 50, 84])
        row.update({p: p50, p+'_p16': p16, p+'_p84': p84, p+'_err': 0.5*(p84 - p16),
                    p+'_mean': np.mean(s[p]), p+'_std': np.std(s[p])})
    row['rhat_max'] = max(float(np.max(d['r_hat'])) for d in diag.values())
    row['n_divergent'] = int(np.sum(mcmc.get_extra_fields()['diverging']))
    return row, s

# %%
#=====================================================================#
#   A3. NUTS over random draws of the 160 stars and the 35 repeats      #
#=====================================================================#
# one Nibauer+26-like measurement is one draw: 160 stars, 35 of them with a second epoch. which binaries land
#   among the 35 repeats moves the posterior by more than its width, so: the same NUTS fit for nuts_n_draws
#   random draws, per rvir0 in nuts_draw_rvirs, for nuts_draw_surveys x nuts_draw_baselines.
# nuts_draw_vary_stars = True (the paper): each draw picks its 160 stars at random (uniformly, without
#   replacement) from the FULL catalog of the survey (jake_nuts_pool: every star with finite errors; desi 679,
#   the Jarvis-error stars; via 1577 of the 1578), then 35 of those 160 at random as the repeats.
# nuts_draw_vary_stars = False: every draw has the same 160 BRIGHTEST stars and only the 35 repeats change; draw
#   0 is then D1's choice of repeats.
# draw d uses jax key nuts_seed + d.
# pooled = all draws' posterior samples concatenated with equal weight, i.e. the posterior marginalized over the
#   draws.
# rerun_nuts_draws = False: read the saved tables + samples. True: run it again (~9 min for 50 draws) and
#   overwrite them.
# outputs: data/gmm_tables/jake_nuts_<nuts_draw_tag>.fits (one row per survey x rvir0 x baseline x draw),
#   ..._pooled.fits (one row per survey x rvir0 x baseline), nuts_draw_tag = <nuts_tag>_ndraw<n>[_varystars];
#   the raw samples data/nuts_samples/jake_nuts_<nuts_draw_tag>_<survey>_rvir<X>_<baseline>.npz ((n_draws,
#   n_samples) per parameter, plus per-draw truths / counts; gitignored).
rerun_nuts_draws = False #<-- True: rerun NUTS for every draw (~9 min) and overwrite the tables + .npz

nuts_n_draws = 50
nuts_draw_rvirs = [3] #<-- rvir0 = 3 pc only: its one-component width best matches the GD-1 thin stream
nuts_draw_surveys = ['desi']
nuts_draw_baselines = {'5yr': 2}
nuts_draw_vary_stars = True #<-- True: redraw the 160 stars too, from the full catalog; False: always the 160 brightest
nuts_draw_tag = nuts_tag + "_ndraw%i" % nuts_n_draws + ("_varystars" if nuts_draw_vary_stars else "")

# the one (survey, rvir0, baseline) the A4 / A5 / D3 / D4 figures show
focus_survey, focus_rvir, focus_baseline = 'desi', 3, '5yr'
assert (focus_survey in nuts_draw_surveys) and (focus_rvir in nuts_draw_rvirs) and (focus_baseline in nuts_draw_baselines)

nuts_draw_file = table_path+"jake_nuts_"+nuts_draw_tag+".fits"
nuts_pooled_file = table_path+"jake_nuts_"+nuts_draw_tag+"_pooled.fits"
def nuts_draw_samples_file(survey, rvir, baseline):
    return nuts_samples_path+"jake_nuts_%s_%s_rvir%g_%s.npz" % (nuts_draw_tag, survey, rvir, baseline)
samp_file = nuts_draw_samples_file(focus_survey, focus_rvir, focus_baseline)

if rerun_nuts_draws:
    nuts_draw_rows, nuts_pooled_rows = [], []
    for i_r, rvir in enumerate(rvirs):
        if rvir not in nuts_draw_rvirs:
            continue
        for survey_n in nuts_draw_surveys:
            rng_nuts = np.random.default_rng(seed=[nuts_seed, i_r]) #<-- as in D1: draw 0 = its repeats
            # draws = list of (cat, truth, repeat), one per draw
            if nuts_draw_vary_stars:
                cat_pool, truth_pool = jake_nuts_pool(rvir, survey_n)
                if len(cat_pool) < nuts_n_obs:
                    raise ValueError("pool of %i stars < nuts_n_obs = %i" % (len(cat_pool), nuts_n_obs))
                S_true_pool = np.std(np.asarray(truth_pool['v_com']))
                draws = []
                for _ in range(nuts_n_draws):
                    sel = np.sort(rng_nuts.choice(len(cat_pool), size=nuts_n_obs, replace=False))
                    r = np.zeros(nuts_n_obs, dtype=bool)
                    r[rng_nuts.choice(nuts_n_obs, size=nuts_n_repeat, replace=False)] = True
                    draws.append((cat_pool[sel], truth_pool[sel], r))
            else:
                cat, truth, repeat0 = jake_nuts_sample(rvir, survey_n, nuts_n_obs, nuts_n_repeat, rng_nuts)
                S_true_pool = np.std(np.asarray(truth['v_com']))
                draws = [(cat, truth, repeat0)]
                for _ in range(nuts_n_draws - 1):
                    r = np.zeros(len(cat), dtype=bool)
                    r[rng_nuts.choice(len(cat), size=nuts_n_repeat, replace=False)] = True
                    draws.append((cat, truth, r))
            for bl, k2 in nuts_draw_baselines.items():
                draw_samples = []
                for i_d, (cat, truth, repeat) in enumerate(draws):
                    row, s = nuts_fit_row(cat, truth, repeat, k2, nuts_seed + i_d)
                    row = {'survey': survey_n, 'Rvir0': rvir, 'baseline': bl, 'draw': i_d, **row}
                    nuts_draw_rows.append(row)
                    draw_samples.append(s)
                    print("%-4s rvir0 %4g %s draw %i: sigma_stream %.2f [%.2f, %.2f] (true %.2f) | sigma_binary %.2f"
                          " [%.2f, %.2f] (cap %.2f, true rms %.2f) | %2i binaries in repeats | r_hat %.3f, %i div"
                          % (survey_n, rvir, bl, i_d, row['sigma_stream'], row['sigma_stream_p16'],
                             row['sigma_stream_p84'], row['S_true'], row['sigma_binary'], row['sigma_binary_p16'],
                             row['sigma_binary_p84'], row['sb_cap'], row['sigma_binary_rms'], row['n_bin_repeat'],
                             row['rhat_max'], row['n_divergent']))
                # pooled over draws, and the spread of the per-draw medians
                rows_d = nuts_draw_rows[-nuts_n_draws:]
                # S_true, sigma_binary_rms: median over draws (constant over draws unless the stars vary);
                #   S_true_pool: the noiseless CoM dispersion of the whole pool (= S_true if the stars don't vary)
                prow = {'survey': survey_n, 'Rvir0': rvir, 'baseline': bl, 'epoch2': k2, 'n_draws': nuts_n_draws,
                        'vary_stars': nuts_draw_vary_stars,
                        'N_pool': len(cat_pool) if nuts_draw_vary_stars else len(cat),
                        'N_obs': len(cat), 'N_repeat': nuts_n_repeat,
                        'n_bin_min': min(r['n_bin'] for r in rows_d), 'n_bin_max': max(r['n_bin'] for r in rows_d),
                        'n_bin_repeat_min': min(r['n_bin_repeat'] for r in rows_d),
                        'n_bin_repeat_max': max(r['n_bin_repeat'] for r in rows_d),
                        'S_true': np.median([r['S_true'] for r in rows_d]), 'S_true_pool': S_true_pool,
                        'sigma_binary_rms': np.median([r['sigma_binary_rms'] for r in rows_d])}
                for p in ['sigma_stream', 'sigma_binary', 'mu']:
                    pooled = np.concatenate([s[p] for s in draw_samples])
                    p16, p50, p84 = np.percentile(pooled, [16, 50, 84])
                    m16, m50, m84 = np.percentile([r[p] for r in rows_d], [16, 50, 84])
                    prow.update({p: p50, p+'_p16': p16, p+'_p84': p84, p+'_err': 0.5*(p84 - p16),
                                 p+'_draw_med': m50, p+'_draw_p16': m16, p+'_draw_p84': m84})
                prow['rhat_max'] = max(r['rhat_max'] for r in rows_d)
                prow['n_divergent'] = sum(r['n_divergent'] for r in rows_d)
                nuts_pooled_rows.append(prow)
                # the raw posterior samples, (n_draws, n_samples) per parameter (float32), plus per-draw truths/counts.
                os.makedirs(nuts_samples_path, exist_ok=True)
                np.savez_compressed(nuts_draw_samples_file(survey_n, rvir, bl),
                                    **{p: np.stack([s[p] for s in draw_samples]).astype(np.float32)
                                       for p in ['sigma_stream', 'sigma_binary', 'mu']},
                                    **{c: np.array([r[c] for r in rows_d])
                                       for c in ['S_true', 'sigma_binary_rms', 'sb_cap', 'n_bin', 'n_bin_repeat']})
                print("  POOLED: sigma_stream %.2f [%.2f, %.2f] | sigma_binary %.2f [%.2f, %.2f]"
                      % (prow['sigma_stream'], prow['sigma_stream_p16'], prow['sigma_stream_p84'],
                         prow['sigma_binary'], prow['sigma_binary_p16'], prow['sigma_binary_p84']))

    for rows_, file_ in [(nuts_draw_rows, nuts_draw_file), (nuts_pooled_rows, nuts_pooled_file)]:
        t_ = Table(rows=rows_)
        t_.meta.update({**nuts_meta, 'NOBS': nuts_n_obs, 'NREPEAT': nuts_n_repeat, 'NDRAWS': nuts_n_draws})
        t_.write(file_, overwrite=True)
        print("wrote", file_)
else:
    for f in (nuts_draw_file, nuts_pooled_file, samp_file):
        if not os.path.exists(f):
            raise FileNotFoundError("%s not found: set rerun_nuts_draws = True" % f)

nuts_draw_table = Table.read(nuts_draw_file, format='fits')
nuts_pooled_table = Table.read(nuts_pooled_file, format='fits')
samp = np.load(samp_file) #<-- the focus survey / rvir0 / baseline's raw samples, for the figures
prow_ = nuts_pooled_table[(nuts_pooled_table['survey'] == focus_survey) & np.isclose(nuts_pooled_table['Rvir0'], focus_rvir)
                          & (nuts_pooled_table['baseline'] == focus_baseline)][0]
print("%s rvir0 %g %s, pooled over %i draws: sigma_stream %.2f [%.2f, %.2f] (truth %.2f) | sigma_binary %.2f [%.2f, %.2f]"
      " (true rms %.2f)" % (focus_survey, focus_rvir, focus_baseline, prow_['n_draws'], prow_['sigma_stream'],
                            prow_['sigma_stream_p16'], prow_['sigma_stream_p84'], prow_['S_true'],
                            prow_['sigma_binary'], prow_['sigma_binary_p16'], prow_['sigma_binary_p84'],
                            prow_['sigma_binary_rms']))

# %%
#=====================================================================#
#   A4. FIGURE: joint posteriors of single draws -> the degeneracy     #
#=====================================================================#
# the joint posterior (sigma_binary, sigma_stream) of single NUTS fits, i.e. what one Nibauer+26-like measurement
#   gives, one set of contours per draw. no new sampling: each draw in the A3 .npz is its own fit.
# plot_draws: a list of draw indices (0 .. n_draws-1); an entry may also be 'median' = the draw whose median total
#   width sqrt(sigma_stream^2 + sigma_binary^2) is the median over draws (a typical draw; totals range ~1-6 km/s).
# each draw's 68% (thick) and 95% (thin) highest-density regions, filled at alpha 0.5 (so the 68% one, stacked on
#   the 95%, is darker), on its 2D histogram smoothed by a gaussian of contour_smooth bins; x = its marginal
#   medians. with independent epochs every draw is a quarter-circle arc, sigma_stream^2 + sigma_binary^2 ~ const.
# truth (commented out, dashed in the draw's colour): that draw's noiseless CoM dispersion of its 160 stars and
#   rms true binary motion, and the true total width sqrt(S_true^2 + rms^2) as an arc.
# output: plots/gd1_jake_analog_resampled.pdf
plot_draws = [0, 10, 20, 30, 40]
n_bins_joint = 80
contour_smooth = 2.5      #<-- [bins] gaussian smoothing before contouring

def hpd_levels(H, fracs):
    """density thresholds of a 2D histogram enclosing the given fractions of its mass, highest density first."""
    h = np.sort(H.ravel())[::-1]
    c = np.cumsum(h) / h.sum()
    return [h[min(np.searchsorted(c, f), len(h) - 1)] for f in fracs]

r_draws = np.median(np.hypot(samp['sigma_stream'], samp['sigma_binary']), axis=1)
k_draws = [int(np.argsort(r_draws)[len(r_draws)//2]) if d == 'median' else int(d) for d in plot_draws]

draw_colors = cmr.sapphire(np.linspace(0, 0.9, len(plot_draws)))
# draw_colors = [gd1_color] if len(k_draws) == 1 else [plt.cm.tab10(i % 10) for i in range(len(k_draws))]

lim_1 = 1.05*max(np.percentile(np.concatenate([samp['sigma_stream'][k], samp['sigma_binary'][k]]), 99.5)
                 for k in k_draws)
edges1 = np.linspace(0, lim_1, n_bins_joint + 1)
centers1 = 0.5*(edges1[1:] + edges1[:-1])
th = np.linspace(0, np.pi/2, 200)

fig, ax_j = plt.subplots(figsize=(8, 8))
handles = []
for itr, (k1, col) in enumerate(zip(k_draws, draw_colors), start=1):
    ss1, sb1 = samp['sigma_stream'][k1], samp['sigma_binary'][k1]
    S_true1, sb_rms1 = samp['S_true'][k1], samp['sigma_binary_rms'][k1]
    H1, _, _ = np.histogram2d(sb1, ss1, bins=[edges1, edges1])
    H1s = gaussian_filter(H1, contour_smooth)
    l95, l68 = hpd_levels(H1s, [0.95, 0.68])
    for lev in (l95, l68): # each region filled at alpha 0.5, so the 68% one (on top of the 95%) comes out darker
        ax_j.contourf(centers1, centers1, H1s.T, levels=[lev, 1.01*H1s.max()], colors=[col], alpha=0.5, zorder=2)
    ax_j.contour(centers1, centers1, H1s.T, levels=[l95, l68], colors=[col], linewidths=[1.5, 2.5], zorder=3)
    ax_j.plot(np.median(sb1), np.median(ss1), 'x', color=col, ms=12, mew=2.5, zorder=5) # marginal medians
    # ax_j.plot(np.hypot(S_true1, sb_rms1)*np.cos(th), np.hypot(S_true1, sb_rms1)*np.sin(th), color=col, ls='--',
    #           lw=1, zorder=4)
    # ax_j.axhline(S_true1, color=col, ls='--', lw=1.2, zorder=4)
    # ax_j.axvline(sb_rms1, color=col, ls='--', lw=1.2, zorder=4)
    handles.append(plt.Line2D([], [], color=col, lw=2.5, label="draw %i" % itr))
    print("draw %i (index %i; %i binaries, %i in repeats): sigma_stream %.2f [%.2f, %.2f], sigma_binary %.2f [%.2f, %.2f]"
          % ((itr, k1, samp['n_bin'][k1], samp['n_bin_repeat'][k1]) + tuple(np.percentile(ss1, [50, 16, 84]))
             + tuple(np.percentile(sb1, [50, 16, 84]))))
# ax_j.plot([0, lim_1], [0, lim_1], color='k', ls=':', lw=1, zorder=1)
ax_j.set_xlim(0, lim_1)
ax_j.set_ylim(0, lim_1)
ax_j.set_xlabel(r'$\sigma_{\rm binary}$ [km/s]')
ax_j.set_ylabel(r'$\sigma_{v_r,\,\rm stream}$ [km/s]')
ax_j.legend(handles=handles, loc='upper right', fontsize=15, frameon=False)

# plt.savefig(plot_path+"gd1_jake_analog_resampled.pdf", dpi=300, bbox_inches='tight')

# %%
#=====================================================================#
#   A5. FIGURE: the Nibauer+26-like sigma_stream, with an error bar     #
#=====================================================================#
# the single-component comparison figure (plots/jarvis_comparison_single_component.pdf, made in
#   single_component_comparisons_mockobs.py) with the NUTS measurement added:
#   - grey box: the GD-1 thin stream from Jarvis+26 (published sigma_phi2, sigma_v_gsr +- 1 sigma)
#   - circles: single-component (sigma_phi2, sigma_v_gsr) of the cmp_survey-observed GD-1 sample, median over the
#     50 noise draws of data/noise_resampling/ (5-95% bars); open = with binary orbits, filled = binary CMs
#     (show_CoM). marker size = rvir0.
#   - diamond: the Nibauer+26 method at rvir0 = focus_rvir (A3): the median of the pooled NUTS samples (all draws,
#     equal weight), error bar = the nib_err_q percentiles of the same samples. the NUTS fit has no stream width,
#     so x = the binary-CM single-component sigma_phi2 at that rvir0.
#   - (show_flag_series) the Via "rejecting variables" series from section B (flag_table, at f_repeat =
#     flag_f_repeat; median and 16-84% over the draws of the repeats), joined in rvir0 order.
# output: plots/jarvis_comparison_single_component_nibauer.pdf
cmp_survey = 'desi'          #<-- whose noise / selection the single-component points have (needs the resampling file)
cmp_n_resample = 50
nib_err_q = (5, 95)          #<-- percentiles of the pooled NUTS samples for the error bar; (16, 84) for 1 sigma
show_CoM = True              #<-- the binary-CM single-component points (filled)
show_resample_errbars = True #<-- 5-95% over the noise draws on the single-component points
show_flag_series = False     #<-- the section B Via flag measurement
flag_table = "via_noise_nominal_multiepoch_scan_flag_avg_dt5yr_sd0.17yr" #<-- section B's table (scan_name there)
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

fig, ax = plt.subplots()

# jarvis+26 published thin stream
ax.add_patch(Rectangle((jarvis_sphi2_ts-jarvis_sphi2_ts_err, jarvis_svgsr_ts-jarvis_svgsr_ts_err),
                       2*jarvis_sphi2_ts_err, 2*jarvis_svgsr_ts_err,
                       color='k', alpha=0.1, lw=0, zorder=0, label='GD-1 thin stream\nfrom Jarvis+26'))

# cmp_survey noise, with binaries, one component: open grey circles
resample_errorbar(rs_lo_bin, rs_med_bin, rs_hi_bin, ecolor='k', alpha=0.5)
ax.plot(rs_med_bin[:,0], rs_med_bin[:,-1], color='k', ls=':', lw=1, zorder=3, alpha=0.5)
ax.scatter(rs_med_bin[:,0], rs_med_bin[:,-1], marker='o', s=size_from_rvir(rs_rvir_bin),
           color='none', edgecolor='k', lw=1.5, zorder=4, alpha=0.5)

# cmp_survey noise, binary CMs, one component: filled grey circles
if show_CoM:
    resample_errorbar(rs_lo_com, rs_med_com, rs_hi_com, ecolor='k', alpha=0.5)
    ax.plot(rs_med_com[:,0], rs_med_com[:,-1], color='k', ls=':', lw=1, zorder=3, alpha=0.5)
    ax.scatter(rs_med_com[:,0], rs_med_com[:,-1], marker='o', s=size_from_rvir(rs_rvir_com),
               color='k', edgecolor='w', lw=1.5, zorder=4, alpha=0.5)

# section B: Via, two epochs for a fraction flag_f_repeat of the stars, RV-variable repeats removed
if show_flag_series:
    t_rep = Table.read(table_path+flag_table+".fits", format='fits')
    t_rep = t_rep[np.isclose(t_rep['f_repeat'], flag_f_repeat)]
    t_rep = t_rep[np.argsort(t_rep['Rvir0'])]
    ax.errorbar(t_rep['S_phi2'], t_rep['S_vgsr'],
                yerr=[t_rep['S_vgsr'] - t_rep['S_vgsr_p16'], t_rep['S_vgsr_p84'] - t_rep['S_vgsr']],
                fmt='none', ecolor=gd1_color, elinewidth=1.5, capsize=3, zorder=3)
    ax.plot(t_rep['S_phi2'], t_rep['S_vgsr'], color=gd1_color, ls='-', lw=1, zorder=3)
    ax.scatter(t_rep['S_phi2'], t_rep['S_vgsr'], marker='o', s=size_from_rvir(t_rep['Rvir0']),
               color=gd1_color, edgecolor='k', lw=1.5, zorder=4)

# the Nibauer+26 method (A3), one rvir0
ax.errorbar([nib_x], [nib_y], yerr=[[nib_y - nib_lo], [nib_hi - nib_y]],
            fmt='none', ecolor=gd1_color, elinewidth=1.5, capsize=3, zorder=3)
ax.scatter([nib_x], [nib_y], marker='D', s=0.8*size_from_rvir(focus_rvir),
           color=gd1_color, edgecolor='k', lw=1.5, zorder=4)

annotate_leftmost(rs_med_bin[:,0], rs_med_bin[:,-1],
                  'with binary orbits\n+ %s-like\nobservations' % {'desi': 'DESI', 'via': 'Via'}[cmp_survey],
                  text_dy=-0.4, text_x=0.19, color='0.5')
if show_CoM:
    annotate_leftmost(rs_med_com[:,0], rs_med_com[:,-1],
                      'binary CMs\n+ %s-like\nobservations' % {'desi': 'DESI', 'via': 'Via'}[cmp_survey],
                      rank=0, offset_pts=(-50, 75), color='0.5')
if show_flag_series:
    annotate_leftmost(t_rep['S_phi2'], t_rep['S_vgsr'], 'Rejecting\nvariables', text_dy=0.4, color=gd1_color)
annotate_leftmost(nib_x, nib_y, 'Nibauer+26 method', offset_pts=(50, 100), color=gd1_color)

# marker-size key: grey circles at each rvir0's marker size, in their own legend (nothing else has a label)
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

ax.set_xlabel(r'$\sigma_{\phi_2}~[\degree]$')
ax.set_ylabel(r'$\sigma_{v_{\rm GSR}}~[\rm km~s^{-1}]$')
ax.set_xlim(left=0)
ax.set_ylim(bottom=0)
ax.annotate('GD-1 thin stream\nfrom Jarvis+26',
            xy=(jarvis_sphi2_ts+jarvis_sphi2_ts_err, jarvis_svgsr_ts-jarvis_svgsr_ts_err), xycoords='data',
            xytext=(50, -40), textcoords='offset points', #<-- text (top centre) relative to the corner [points]
            ha='center', va='top', fontsize=13, zorder=7,
            arrowprops=dict(arrowstyle='->', color='0.7', lw=1, shrinkA=2, shrinkB=0))

plt.savefig(plot_path+"jarvis_comparison_single_component_nibauer.pdf", dpi=300, bbox_inches='tight')

# %%
#=====================================================================#
#   B1. Via-like observations, rejecting RV variables: settings + functions
#=====================================================================#
# assume you observe every star that passes the nominal selection of a survey (scan_survey = gmm.py's noise case
#   of the same name: 'via' / 'via10hr' = rverr < 5 with the Via 1 hr / 10 hr errors; 'desi' = the N_jarvis = 679
#   brightest in catalog G, rverr < 10; good Gaia PMs either way; a binary is one source), and a random fraction
#   f_repeat of them get a SECOND RV epoch, ~dt_mean_yr after the first. sb_mode = 'flag' (the paper): repeat
#   stars that paf.get_detections calls RV variable (chi^2 of the two epochs about their mean, p < 0.1) are
#   removed, and the rest are fit with one gaussian. the other modes (sigma_binary fit as a free parameter, or
#   estimated from the repeats' dv, or the epochs just averaged) are the readme's other results.
#
# the mock RVs (load_mock_sample, multi_epoch=True): each binary gets a Keplerian RV curve from its petar orbit
#   (semi, ecc, masses; random inclination, periapsis argument and phase), about its NOISELESS CoM v_gsr; singles
#   sit at their CoM v_gsr. two epochs, Delta t ~ N(dt_mean_yr, dt_sd_yr); each epoch gets a fresh noise draw
#   with the star's rverr_<scan_survey>.
# the scan: f_repeat = 0.2, 0.3, ..., 1.0. for each random draw the repeat stars are the first
#   round(f_repeat * N_obs) of ONE random permutation of the sample, so each step really is "add 10% more stars
#   to the repeat sample" (nested). the RV curves and noise are drawn once per rvir0 (in load_mock_sample).
scan_survey = 'via'     #<-- 'via':     rverr_via (viamock, 1 hr / 1 exposure); rverr < 5 (~1577 GD-1 stars).
                        #    'via10hr': rverr_via10hr (10 hr / 10 exposures); rverr < 5. same stars as 'via'.
                        #    'desi':    rverr_desi (Jarvis+26 V_ERRs by rank); the 679 brightest, rverr < 10.
                        #    all: good Gaia PMs (pm_err < 0.5 mas/yr), catalog-matched, binaries case (primaries trim).
scan_survey_label = {'desi': 'DESI', 'via': 'Via', 'via10hr': 'Via 10 hr'}[scan_survey]

f_repeat_nominal = 0.2 # ~ Nibauer+26 (35/160): fraction of sources with a second RV epoch
f_repeats = np.round(np.arange(f_repeat_nominal, 1.0 + 1e-9, 0.1), 2) # 0.2, 0.3, ..., 1.0
scan_n_draws = 10      # random choices of the repeat stars, to see how much the choice matters

### the mock second epoch (load_mock_sample)
multi_epoch = True     #<-- True: two mock epochs on Keplerian RV curves. False: one observed epoch, the sim's
                       #    instantaneous primary v_gsr + the saved noise draw; only sb_mode='dv' works then.
dt_mean_yr = 5.0       # time between the two epochs ~ N(dt_mean_yr, dt_sd_yr) [yr]
dt_sd_yr = 2./12.

### which measurement the scan makes
sb_mode = 'flag'        #<-- 'flag': no sigma_binary. repeat stars flagged as RV variable by paf.get_detections (chi^2
                        #           of the epochs about their mean, flagged if its p-value < 0.1, hardcoded there) are
                        #           REMOVED; the rest are fit with one gaussian (unflagged repeats: their two-epoch mean
                        #           if flag_average, else epoch 0; non-repeats: epoch 0). needs multi_epoch=True.
                        #    'avg': no sigma_binary. a repeat star's velocity is the MEAN of its two epochs (error
                        #           rverr/sqrt 2), a non-repeat star's is epoch 0; one gaussian. needs multi_epoch=True.
                        #    'fit': sigma_binary a FREE parameter of the two-epoch likelihood (fit_multiepoch),
                        #           jointly with sigma_stream. uses shared_stream.
                        #    'dv':  sigma_binary ESTIMATED from the repeats' epoch-to-epoch dv, then one gaussian on
                        #           epoch 0 with it in quadrature on every star. uses sb_dv_method.
flag_average = True     #<-- (sb_mode='flag') unflagged repeat stars: True = two-epoch mean, False = epoch 0
                        #    (epoch 0 is biased low, see the readme)
shared_stream = True    #<-- (sb_mode='fit') True: the stream term is shared by a star's epochs. False: every epoch
                        #    independent (the Nibauer+26 form; sigma_binary and sigma_stream degenerate).
sb_dv_method = 'deconvolved' #<-- (sb_mode='dv') 'deconvolved' or 'raw'; with multi_epoch=False also 'noiseless'

if sb_mode == 'fit':
    if not multi_epoch:
        raise ValueError("sb_mode='fit' needs a second epoch to fit sigma_binary from: set multi_epoch=True")
    scan_tag = 'fit_shared' if shared_stream else 'fit_indep'
elif sb_mode == 'dv':
    if sb_dv_method == 'noiseless' and multi_epoch:
        raise ValueError("sb_dv_method='noiseless' is only set up for multi_epoch=False (dv vs the true CoM v)")
    scan_tag = ('dv_' if multi_epoch else 'dvcom_') + sb_dv_method #<-- dvcom: one epoch, dv against the true CoM v
elif sb_mode in ('avg', 'flag'):
    if not multi_epoch:
        raise ValueError("sb_mode=%r needs the second epoch: set multi_epoch=True" % (sb_mode,))
    scan_tag = 'avg' if sb_mode == 'avg' else 'flag_' + ('avg' if flag_average else 'ep0')
else:
    raise ValueError("sb_mode must be 'fit', 'dv', 'avg' or 'flag', got %r" % (sb_mode,))
# the epoch baseline goes in the file name (two-epoch modes only). e.g. dt_mean_yr = 5, dt_sd_yr = 2/12 ->
#   '_dt5yr_sd0.17yr'; the exact values are in the DTMEANYR / DTSDYR header keys.
dt_tag = ('_dt%gyr_sd%gyr' % (round(dt_mean_yr, 2), round(dt_sd_yr, 2))) if multi_epoch else ''
scan_name = scan_survey + "_noise_nominal_multiepoch_scan_" + scan_tag + dt_tag #<-- one table per survey x measurement x baseline
# one diagonal gaussian is separable, so fitting v_phi1/v_phi2 as well wouldn't change these two
exp_keys = ['phi2', 'v_gsr']
i_phi2, i_vgsr = exp_keys.index('phi2'), exp_keys.index('v_gsr')


def estimate_sigma_binary_dv(v_epochs, rverr, repeat, method='deconvolved'):
    """
    sigma_binary from the repeat stars' epoch-to-epoch differences, dv = v_1 - v_0 (observed, so
    binaries: two noised points on the RV curve; singles: two noise draws).
    method = 'deconvolved' (default): sqrt( (var(dv) - mean(2 rverr^2)) / 2 ), clipped at 0.
                the noise (variance 2 rverr^2 per star, same error both epochs) is subtracted, and /2
                turns the variance of a difference of two independent epochs into a per-epoch one.
             'raw': std(dv), as is. includes sqrt(2) x the noise, so it double counts the errors
                when added on top of x_err.
    """
    dv = v_epochs[repeat, 1] - v_epochs[repeat, 0]
    if method == 'raw':
        return np.std(dv)
    if method == 'deconvolved':
        return np.sqrt(max(0.0, (np.var(dv) - np.mean(2.*rverr[repeat]**2)) / 2.))
    raise ValueError("method must be 'deconvolved' or 'raw', got %r" % (method,))


def estimate_sigma_binary_com(v_obs, v_com, rverr, repeat, method='deconvolved', v_true=None):
    """
    single-epoch version (multi_epoch=False): sigma_binary from the repeat stars' dv = v_obs - v_com, the
    observed epoch (with binary motion and noise) minus the TRUE, noiseless CoM v_gsr, i.e. as if the
    repeats had pinned down each star's CoM velocity exactly. binaries: orbital motion + noise; singles: noise.
    method = 'deconvolved' (default): sqrt( var(dv) - mean(rverr^2) ), clipped at 0.
             'raw': std(dv), as is (includes the noise).
             'noiseless': std(v_true - v_com) over the repeats, with v_true the epoch's velocity WITHOUT
                noise (the sim's primary v_gsr), i.e. the true binary motion (0 for singles). needs v_true.
    """
    if method == 'noiseless':
        if v_true is None:
            raise ValueError("method='noiseless' needs v_true (the observed epoch without noise)")
        return np.std(v_true[repeat] - v_com[repeat])
    dv = v_obs[repeat] - v_com[repeat]
    if method == 'raw':
        return np.std(dv)
    if method == 'deconvolved':
        return np.sqrt(max(0.0, np.var(dv) - np.mean(rverr[repeat]**2)))
    raise ValueError("method must be 'deconvolved', 'raw' or 'noiseless', got %r" % (method,))


def average_epochs(v_epochs, rverr, repeat):
    """
    (N,) velocity and error the 'avg' / 'flag' fits see: repeat stars get the mean of their epochs, with
    error rverr/sqrt(n_epochs) (same error every epoch); the rest keep epoch 0 and rverr.
    """
    n_ep = v_epochs.shape[1]
    v = np.where(repeat, v_epochs.mean(axis=1), v_epochs[:, 0])
    e = np.where(repeat, rverr/np.sqrt(n_ep), rverr)
    return v, e


def flag_rv_variable(v_epochs, rverr, repeat, v_com):
    """
    (N,) bool: repeat stars that paf.get_detections calls RV variable (chi^2 of the epochs about their mean
    with each star's rverr, flagged if its p-value < 0.1). non-repeat stars are never flagged.
    v_com only feeds get_detections' delta_vsys output, which isn't used here.
    """
    flagged = np.zeros(len(repeat), dtype=bool)
    undet, _ = paf.get_detections(rverr[repeat][:, None], v_epochs[repeat],
                                  v_com[repeat]*u.km/u.s, bool_arr='undet')
    flagged[repeat] = ~undet
    return flagged


def load_mock_sample(rvir, survey=scan_survey, multi_epoch=multi_epoch, rng=None,
                     dt_mean_yr=dt_mean_yr, dt_sd_yr=dt_sd_yr):
    """
    GD-1, `survey` noise ('desi', 'via' or 'via10hr'), binaries case (primary RVs): every system gmm.py's
    case with noise=survey would fit (include_binaries=True). returns a dict of everything the experiment
    needs, all length N_obs. always: v_com (true CoM v_gsr), v_pri (the sim's instantaneous primary v_gsr),
    v_noise (the saved noise draw for that survey), x_err, phi2, mG, is_binary. with multi_epoch=False the
    scan's one observed epoch is v_pri + v_noise.

    multi_epoch=True also builds two mock RV epochs per star:
        t_obs         (N_obs, 2) [day]: 0 and Delta t ~ N(dt_mean_yr, dt_sd_yr) yr
        v_epochs_true (N_obs, 2) noiseless: singles at their CoM v_gsr; binaries on a Keplerian RV curve
                      about their CoM v_gsr (paf.get_orbital_params_from_binaries + paf.get_rvs)
        v_epochs_noise(N_obs, 2) fresh draws, N(0, rverr_<survey>) per epoch (NOT the saved draw)
        v_epochs_obs  = v_epochs_true + v_epochs_noise
        rverr         (N_obs,) rverr_<survey> [km/s]
    the random inclinations/phases, Delta t and noise all come from `rng`.
    (the selection is still the primaries one, i.e. made with the sim's instantaneous primary v_gsr.)
    """
    with open(datapath+"gd1_%.2f.pickle"%rvir, 'rb') as handle:
        dd = pickle.load(handle)

    sc_com, sc_pri = dd['sc_straighter'], dd['sc_straighter_primaries']
    distances = dd['coords_obs'].distance
    N_all = len(sc_com['phi1'])
    is_binary = np.arange(N_all) >= dd['nsingles'] #<-- CoM/luminous ordering is [singles, binaries]

    ### the binaries-case catalog products (primaries trim), as in gmm.py with include_binaries=True
    cut_p = dd['cut_for_catalog_photometry_primaries']
    matched_p = np.zeros(N_all, dtype=bool)
    matched_p[cut_p] = dd['matched_to_catalog_photometry_primaries']
    mG = dd['catalog_photometry_primaries']['mG']
    nd = dd['noise_catalog_photometry_primaries']

    ### the nominal selection, exactly as gmm.py's `use` for noise=survey:
    #   cut & matched & good_pm & good_RV & nonrem, with good_RV =
    #     'desi':           (N_jarvis brightest in catalog mG, NaNs last) & rverr_desi < 10
    #     'via', 'via10hr': rverr_<survey> < 5 (NaN rverr, i.e. NaN log_Teff, fails it)
    #   matched_p is inside cut_for_catalog_photometry_primaries (unbound & trim_new_primaries
    #   & nonrem & |v_gsr| < 30), so the cut/nonrem terms are already implied.
    if survey not in ('desi', 'via', 'via10hr'):
        raise ValueError("survey must be 'desi', 'via' or 'via10hr', got %r" % (survey,))
    rverr_all = nd['rverr_'+survey]
    good_pm = nd['pm_err_gaia']*(u.microarcsecond/u.yr).to(u.mas/u.yr) < 0.5
    if survey == 'desi':
        top_N_jarvis = np.zeros(N_all, dtype=bool)
        top_N_jarvis[np.argsort(mG)[:N_jarvis]] = True #<-- argsort puts NaNs last
        good_RV = top_N_jarvis & (rverr_all < 10.)
    else:
        good_RV = rverr_all < 5.
    use = cut_p & matched_p & good_pm & good_RV & dd['nonrem']
    idx = np.flatnonzero(use)
    idx = idx[np.argsort(mG[idx])] #<-- brightest first (order doesn't matter to the fits)
    x_err = measurement_errors(nd, survey, distances, exp_keys)[idx]
    if not np.all(np.isfinite(x_err)):
        raise ValueError("rvir %.2f: non-finite %s errors in the nominal %s sample" % (rvir, survey, survey))

    sample = {
        'mG': mG[idx],
        'is_binary': is_binary[idx],
        'x_err': x_err,
        'phi2_true': sc_com['phi2'][idx],
        'phi2_obs': sc_pri['phi2'][idx] + nd['phi2'][idx],
        'v_com': sc_com['v_gsr'][idx],    # true, no noise
        'v_pri': sc_pri['v_gsr'][idx],    # true, no noise, with binary motion (the sim's instantaneous one)
        'v_noise': nd['v_gsr_'+survey][idx], # the saved noise draw for this survey
    }
    if not multi_epoch:
        return sample

    if rng is None:
        rng = np.random.default_rng()
    ns = dd['nsingles']
    N_obs = len(idx)
    b = is_binary[idx]

    ### Keplerian parameters for every binary in the snapshot, v0 = its noiseless CoM v_gsr (residual about the track)
    binaries = load_present_day_binaries(dd, rvir)
    orb_params = paf.get_orbital_params_from_binaries(binaries, sc_com['v_gsr'][ns:], rng=rng)

    dt = rng.normal(dt_mean_yr, dt_sd_yr, size=N_obs) * 365.25 # days
    t_obs = np.column_stack([np.zeros(N_obs), dt])

    v_epochs_true = np.repeat(sample['v_com'][:, None], 2, axis=1)
    v_epochs_true[b] = paf.get_rvs(orb_params[idx[b] - ns], t_obs[b], verbose=False) #<-- binary row j of the pickle is binaries[j - nsingles]
    rverr = rverr_all[idx]
    v_epochs_noise = rng.normal(0., 1., size=v_epochs_true.shape) * rverr[:, None]

    sample.update({
        't_obs': t_obs,
        'v_epochs_true': v_epochs_true,
        'v_epochs_noise': v_epochs_noise,
        'v_epochs_obs': v_epochs_true + v_epochs_noise,
        'rverr': rverr,
        'orb_params': orb_params[idx[b] - ns], # [v0, K, w, phi0, e, P (day)] for the binaries in the sample, in sample order
    })
    return sample

# %%
#=====================================================================#
#   B2. the f_repeat scan                                               #
#=====================================================================#
# run_scan = False: just read data/gmm_tables/<scan_name>.fits. True: run it (a few min; loads every GD-1 pickle
#   and the present-day petar binaries) and overwrite that table.
# output: data/gmm_tables/<scan_survey>_noise_nominal_multiepoch_scan_<scan_tag><dt_tag>.fits, one row per
#   (rvir, f_repeat). sigmas are INTRINSIC (deconvolved with the RV errors), except S_true (noiseless).
#   S_true / S_none / S_all are 2-vectors in exp_keys order: (phi2 [deg], v_gsr [km/s]). S_vgsr / sigma_binary are
#   the sb_mode measurement (median and 16-84% over the draws; sigma_binary NaN for 'avg' / 'flag').
run_scan = False #<-- True: rerun the scan (a few min) and overwrite the table

if run_scan:
    rng_exp = np.random.default_rng(seed=1)
    scan_rows = [] #<-- one dict per (rvir, f_repeat)

    for rvir in rvirs:
        s = load_mock_sample(rvir, survey=scan_survey, multi_epoch=multi_epoch, rng=rng_exp)
        bin_s, x_err = s['is_binary'], s['x_err']
        N_obs = len(bin_s) #<-- unique sources (a binary is one source)
        all_epochs = np.ones(N_obs, dtype=bool)
        if multi_epoch:
            rverr = s['rverr']
            v_obs = s['v_epochs_obs']                          # (N, 2) mock epochs on the RV curves
            v_com_obs0 = s['v_com'] + s['v_epochs_noise'][:, 0] # CoM v + epoch 0's noise
            dv_bin = s['v_epochs_true'] - s['v_com'][:, None]   #<-- binary orbital motion per epoch (0 for singles)
        else:
            rverr = x_err[:, i_vgsr]                            # rverr_<survey>
            v_obs = (s['v_pri'] + s['v_noise'])[:, None]        # (N, 1): the one observed epoch, sim primary v + saved noise
            v_com_obs0 = s['v_com'] + s['v_noise']              # CoM v + the same noise
            dv_bin = (s['v_pri'] - s['v_com'])[:, None]         #<-- the sim's instantaneous binary motion (0 for singles)

        ### references
        #   truth: noiseless CoM v_gsr of these stars, one gaussian.
        #   none:  epoch 0 only, binary motion in, sigma_binary fixed at 0 (one epoch can't separate it).
        #   all:   the noise-limited best case, binary motion removed (CoM v + the same noise draws), sigma_binary = 0.
        #          sb_mode 'fit':         both epochs of every star, the fit's likelihood (shared_stream);
        #          sb_mode 'dv':          epoch 0 of every star, one gaussian (the data the dv-mode fit sees);
        #          sb_mode 'avg'/'flag':  the two-epoch mean of every star (error rverr/sqrt 2), one gaussian.
        #   phi2:  one gaussian on the observed phi2 (no position errors), the same for every case.
        _, sig_true = fit_one_component(np.column_stack([s['phi2_true'], s['v_com']]), None)
        _, sig_phi2 = fit_one_component(s['phi2_obs'][:, None], None)
        sig_phi2 = sig_phi2[0]
        _, ss_none, _, _ = fit_multiepoch(v_obs[:, :1], rverr[:, None], sigma_binary=0.)
        if sb_mode == 'fit':
            v_com_epochs = s['v_com'][:, None] + s['v_epochs_noise']
            _, ss_all, _, _ = fit_multiepoch(*epoch_arrays(v_com_epochs, rverr, all_epochs), sigma_binary=0.,
                                             shared_stream=shared_stream)
        elif sb_mode in ('avg', 'flag'):
            v_com_avg, e_avg = average_epochs(s['v_com'][:, None] + s['v_epochs_noise'], rverr, all_epochs)
            _, ss_all, _, _ = fit_multiepoch(v_com_avg[:, None], e_avg[:, None], sigma_binary=0.)
        else:
            _, ss_all, _, _ = fit_multiepoch(v_com_obs0[:, None], rverr[:, None], sigma_binary=0.)
        sig_none = np.array([sig_phi2, ss_none])
        sig_all = np.array([sig_phi2, ss_all])
        ### what a gaussian sigma_binary "should" be for this sample: rms binary motion over every star and
        #   epoch (singles count as 0, as in the model); and the part that changes between the two epochs,
        #   rms(dv_1 - dv_0)/sqrt(2), which is all a second epoch can see (slow binaries look like stream).
        #   (one epoch: NaN.)
        sb_rms = np.sqrt(np.mean(dv_bin**2))
        sb_rms_diff = np.sqrt(np.mean((dv_bin[:, 1] - dv_bin[:, 0])**2) / 2.) if multi_epoch else np.nan

        ### the "old way": one gaussian in (phi2, v_gsr) on EPOCH 0 for every star, with x_err, and a fixed
        #   sigma_binary in quadrature on every star. oracle = sigma_binary set to the true rms binary motion
        #   at epoch 0 over the sample, i.e. the best a single gaussian sigma_binary can do.
        x_ep0 = np.column_stack([s['phi2_obs'], v_obs[:, 0]])
        x_err_ep0 = np.column_stack([np.zeros(N_obs), rverr])
        sb_oracle = np.sqrt(np.mean(dv_bin[:, 0]**2))
        _, sig_oracle = fit_one_component(x_ep0, x_err_ep0, binary_excess_array(sb_oracle, exp_keys, N_obs))

        ### one permutation per draw, shared by every f_repeat -> nested repeat samples
        perms = np.array([rng_exp.permutation(N_obs) for _ in range(scan_n_draws)])

        print("\nGD-1 rvir0 = %.2f pc: %i in the nominal %s sample (mG %.1f-%.1f), %i binaries (f_bin %.2f), median %s rverr %.2f km/s"
                % (rvir, N_obs, scan_survey_label, s['mG'].min(), s['mG'].max(), bin_s.sum(), bin_s.mean(),
                   scan_survey_label, np.median(rverr)))
        print("  sigma_phi2 = %.3f deg  (noiseless CoM: %.3f)" % (sig_phi2, sig_true[i_phi2]))
        print("  sigma_v_gsr [km/s]: truth (noiseless CoM) %.2f | %s 1 epoch, binaries in %.2f | %s, CoM (%s) %.2f"
                % (sig_true[i_vgsr], scan_survey_label, ss_none, scan_survey_label,
                   {'fit': '2 epochs', 'dv': 'epoch 0'}.get(sb_mode, '2-epoch mean'), ss_all))
        print("  rms binary motion per epoch %.2f km/s; epoch-to-epoch part %.2f km/s" % (sb_rms, sb_rms_diff))
        print("  old way, epoch 0, sigma_binary = true rms at epoch 0 (%.2f): sigma_v_gsr %.2f" % (sb_oracle, sig_oracle[i_vgsr]))
        print("  sb_mode = %r (%s)" % (sb_mode, scan_tag))
        print("  %8s %8s %8s | %-22s | %-22s%s" % ('f_repeat', 'N_repeat', 'n_bin', 'sigma_v_gsr (stream)',
              {'fit': 'sigma_binary (fit)', 'dv': 'sigma_binary (from dv)'}.get(sb_mode, '(no sigma_binary)'),
              {'fit': ' | %-22s' % 'sigma_stream (sb = 0)',
               'flag': ' | flagged: all / binaries / singles, N fit'}.get(sb_mode, '')))

        for f_repeat in f_repeats:
            N_repeat = int(round(f_repeat * N_obs))
            ### the experiment: N_repeat random sources have both epochs, the rest only epoch 0. then
            #   sb_mode 'fit':  fit (mu, sigma_stream, sigma_binary) with nll_multiepoch; and, for comparison,
            #                   the same with sigma_binary held at 0.
            #   sb_mode 'dv':   estimate sigma_binary from the repeats' dv, then fit one gaussian to epoch 0 of
            #                   every star with it in quadrature on every star.
            #   sb_mode 'avg':  one gaussian on the repeats' two-epoch means + the rest's epoch 0.
            #   sb_mode 'flag': drop the repeats paf.get_detections flags as RV variable, one gaussian on the rest.
            ss_draws, sb_draws, ss_nosb_draws, n_bin_repeat = [], [], [], []
            n_flag, n_flag_bin, n_fit = [], [], []
            for perm in perms:
                repeat = np.zeros(N_obs, dtype=bool)
                repeat[perm[:N_repeat]] = True

                if sb_mode == 'fit':
                    v, v_err = epoch_arrays(v_obs, rverr, repeat)
                    _, ss, sb, _ = fit_multiepoch(v, v_err, shared_stream=shared_stream)
                    _, ss_nosb, _, _ = fit_multiepoch(v, v_err, sigma_binary=0., shared_stream=shared_stream)
                    ss_nosb_draws.append(ss_nosb)
                elif sb_mode == 'dv':
                    if multi_epoch:  # dv = epoch 1 - epoch 0 of the repeats
                        sb = estimate_sigma_binary_dv(v_obs, rverr, repeat, method=sb_dv_method)
                    else:            # dv = the observed epoch - the true CoM v of the repeats
                        sb = estimate_sigma_binary_com(v_obs[:, 0], s['v_com'], rverr, repeat, method=sb_dv_method,
                                                       v_true=s['v_pri'])
                    _, sig_dv = fit_one_component(x_ep0, x_err_ep0, binary_excess_array(sb, exp_keys, N_obs))
                    ss = sig_dv[i_vgsr]
                else:  # 'avg' / 'flag': no sigma_binary
                    if sb_mode == 'avg' or flag_average:
                        v_use, e_use = average_epochs(v_obs, rverr, repeat)
                    else:
                        v_use, e_use = v_obs[:, 0], rverr
                    keep = np.ones(N_obs, dtype=bool)
                    if sb_mode == 'flag':
                        flagged = flag_rv_variable(v_obs, rverr, repeat, s['v_com'])
                        keep = ~flagged
                        n_flag.append(flagged.sum())
                        n_flag_bin.append((flagged & bin_s).sum())
                    _, sig_k = fit_one_component(np.column_stack([s['phi2_obs'][keep], v_use[keep]]),
                                                 np.column_stack([np.zeros(keep.sum()), e_use[keep]]))
                    ss, sb = sig_k[i_vgsr], np.nan
                    n_fit.append(keep.sum())

                ss_draws.append(ss)
                sb_draws.append(sb)
                n_bin_repeat.append((repeat & bin_s).sum())

            ss16, ss50, ss84 = np.percentile(ss_draws, [16, 50, 84])
            sb16, sb50, sb84 = np.percentile(sb_draws, [16, 50, 84])
            line = ("  %8.1f %8i %8.1f | %5.2f [%5.2f-%5.2f]    | %5.2f [%5.2f-%5.2f]   "
                    % (f_repeat, N_repeat, np.mean(n_bin_repeat), ss50, ss16, ss84, sb50, sb16, sb84))
            mode_cols = {}
            if sb_mode == 'fit':
                ns16, ns50, ns84 = np.percentile(ss_nosb_draws, [16, 50, 84])
                line += " | %5.2f [%5.2f-%5.2f]" % (ns50, ns16, ns84)
                mode_cols = {'S_vgsr_nosb': ns50,            # two-epoch fit, sigma_binary held at 0
                             'S_vgsr_nosb_p16': ns16,
                             'S_vgsr_nosb_p84': ns84}
            if sb_mode in ('avg', 'flag'):
                mode_cols['N_fit_mean'] = np.mean(n_fit)     # stars in the fit, on average
            if sb_mode == 'flag':
                line += " | %6.1f / %6.1f / %6.1f, %6.1f" % (np.mean(n_flag), np.mean(n_flag_bin),
                                                            np.mean(n_flag) - np.mean(n_flag_bin), np.mean(n_fit))
                mode_cols.update({
                    'n_flagged_mean': np.mean(n_flag),                               # repeats flagged RV variable, on average
                    'n_flagged_bin_mean': np.mean(n_flag_bin),                       # ... of which true binaries
                    'n_flagged_single_mean': np.mean(n_flag) - np.mean(n_flag_bin),  # ... of which singles (false positives)
                })
            print(line)

            scan_rows.append({
                'sim': 'gd1', 'orbit': 'gd1', 'Rvir0': rvir,
                'N_obs': N_obs, 'f_repeat': f_repeat, 'N_repeat': N_repeat, 'n_draws': scan_n_draws,
                'f_bin': bin_s.mean(),                       # binary fraction among the N_obs
                'n_bin_repeat_mean': np.mean(n_bin_repeat),  # binaries landing in the repeat sample, on average
                'S_true': sig_true,                          # noiseless, CoM RVs
                'S_none': sig_none,                          # survey noise, epoch 0 only, binary motion in, sigma_binary = 0
                'S_all': sig_all,                            # survey noise, CoM v, sigma_binary = 0 (see the references comment)
                'S_phi2': sig_phi2,                          # same in every sb_mode for a given survey (only v_gsr changes)
                'S_vgsr': ss50,                              # the stream sigma_v_gsr: median over draws
                'S_vgsr_p16': ss16,
                'S_vgsr_p84': ss84,
                'sigma_binary': sb50,                        # fitted ('fit') or estimated from dv ('dv'): median over draws
                'sigma_binary_p16': sb16,
                'sigma_binary_p84': sb84,
                **mode_cols,
                'sigma_binary_rms': sb_rms,                  # rms binary motion over all stars and epochs (reference)
                'sigma_binary_rms_diff': sb_rms_diff,        # rms(dv_1 - dv_0)/sqrt(2) (reference)
                'sigma_binary_oracle': sb_oracle,            # true rms binary motion at epoch 0 over the sample
                'S_vgsr_sboracle': sig_oracle[i_vgsr],       # old way with sigma_binary = sigma_binary_oracle
            })

    t_scan = Table(rows=scan_rows)
    t_scan.meta['KEYS'] = ','.join(exp_keys) #<-- order of the S_true/S_none/S_all columns
    t_scan.meta['NESTED'] = True #<-- repeat samples nested across f_repeat within a draw
    t_scan.meta['SURVEY'] = scan_survey
    t_scan.meta['SAMPLE'] = '%s nominal (gmm.py %s, binaries case)' % (scan_survey, scan_survey)
    t_scan.meta['DTMEANYR'] = dt_mean_yr
    t_scan.meta['DTSDYR'] = dt_sd_yr
    t_scan.meta['MISSERR'] = missing_epoch_err
    t_scan.meta['SBMODE'] = sb_mode
    t_scan.meta['MULTIEP'] = multi_epoch #<-- False: one observed epoch (sim primary v + saved noise), dv vs the true CoM v
    if sb_mode == 'fit':
        t_scan.meta['LIKELIHD'] = ('multiepoch, stream term shared by a star\'s epochs' if shared_stream
                                   else 'multiepoch, every epoch independent (Nibauer+26 form)')
    elif sb_mode == 'dv':
        t_scan.meta['SBDVMETH'] = sb_dv_method #<-- epoch 0, sigma_binary from the repeats' dv, on every star
    elif sb_mode == 'flag':
        t_scan.meta['FLAGTEST'] = 'paf.get_detections, p < 0.1'
        t_scan.meta['FLAGAVG'] = flag_average #<-- unflagged repeats: two-epoch mean (True) or epoch 0
    t_scan.write(table_path+scan_name+".fits", overwrite=True)
    print("wrote", table_path+scan_name+".fits")
elif not os.path.exists(table_path+scan_name+".fits"):
    raise FileNotFoundError("%s not found: set run_scan = True" % (table_path+scan_name+".fits"))

t_scan = Table.read(table_path+scan_name+".fits", format='fits')

# %%
#=====================================================================#
#   B3. FIGURE: sigma_v_gsr vs f_repeat, one panel per rvir0            #
#=====================================================================#
# for the table of the current B1 settings. solid + band = the sb_mode measurement (median, 16-84% over draws);
#   'fit' also: dashed = the same fit with sigma_binary = 0. horizontal lines = truth (noiseless CoM), scan_survey
#   one epoch with binary motion, scan_survey at CoM v, the old way with the true rms sigma_binary.
# output (commented out): plots/gd1_<scan_survey>_nominal_multiepoch_scan_<scan_tag><dt_tag>.pdf
mode_label = {'fit_shared': '2 epochs, $\\sigma_{\\rm binary}$ free',
              'fit_indep': '2 epochs (independent), $\\sigma_{\\rm binary}$ free',
              'dv_deconvolved': '1 epoch + $\\sigma_{\\rm binary}$ from repeats',
              'dv_raw': '1 epoch + raw std($\\Delta v$) as $\\sigma_{\\rm binary}$',
              'dvcom_deconvolved': '1 epoch + $\\sigma_{\\rm binary}$ from repeats (vs CoM)',
              'dvcom_raw': '1 epoch + raw std($v - v_{\\rm CoM}$) as $\\sigma_{\\rm binary}$',
              'dvcom_noiseless': '1 epoch + noiseless std($v - v_{\\rm CoM}$) as $\\sigma_{\\rm binary}$',
              'avg': 'repeats: 2-epoch mean, no $\\sigma_{\\rm binary}$',
              'flag_avg': 'RV-variable repeats removed (rest: 2-epoch mean)',
              'flag_ep0': 'RV-variable repeats removed (rest: epoch 0)'}[scan_tag]

fig, axs = plt.subplots(2, 2, figsize=(14, 14), sharex=True)
for ax, rvir in zip(axs.flat, rvirs):
    t = t_scan[t_scan['Rvir0']==rvir]
    t = t[np.argsort(t['f_repeat'])]
    ax.fill_between(t['f_repeat'], t['S_vgsr_p16'], t['S_vgsr_p84'], color='C0', alpha=0.25, lw=0)
    ax.plot(t['f_repeat'], t['S_vgsr'], marker='o', color='C0', label=mode_label)
    ymax = t['S_none'][0][i_vgsr]
    if 'S_vgsr_nosb' in t.colnames:
        ax.plot(t['f_repeat'], t['S_vgsr_nosb'], marker='s', color='C1', ls='--', label='2 epochs, $\\sigma_{\\rm binary}$ = 0')
        ymax = max(ymax, t['S_vgsr_nosb'].max())
    ax.axhline(t['S_vgsr_sboracle'][0], color='C2', lw=1, ls=':', label='1 epoch + true rms $\\sigma_{\\rm binary}$')
    ax.axhline(t['S_true'][0][i_vgsr], color='k', lw=1.5, label='truth (noiseless CoM)')
    ax.axhline(t['S_all'][0][i_vgsr], color='k', lw=1, ls=':',
               label='%s, CoM (%s)' % (scan_survey_label, '2 epochs' if t_scan.meta['SBMODE'] == 'fit' else 'epoch 0'))
    ax.axhline(t['S_none'][0][i_vgsr], color='0.5', lw=1, ls='-.', label='%s, 1 epoch, binaries in' % scan_survey_label)
    ax.set_title("$r_{\\rm vir,0}$ = %.2f pc ($N$ = %i)" % (rvir, t['N_obs'][0]), fontsize=18)
    ax.set_ylim(0, 1.35*ymax) #<-- headroom for the legend
for ax in axs[-1]:
    ax.set_xlabel("$f_{\\rm repeat}$")
for ax in axs[:, 0]:
    ax.set_ylabel("single-component $\\sigma_{v_{\\rm gsr}}$ [km/s]")
axs[0, 0].legend(fontsize=12, loc='upper right')
# fig.savefig(plot_path+"gd1_%s_nominal_multiepoch_scan_%s%s.pdf" % (scan_survey, scan_tag, dt_tag))

# %%
#=====================================================================#
#   B4. NOISE RESAMPLING of the f_repeat = 1 "rejecting RV variables" measurement
#=====================================================================#
# at f_repeat = 1 every draw of the B2 scan is the same sample (every star repeated), so the table has no spread.
#   here the error bar comes from the RV noise instead, as the single-component noise resampling in
#   single_component_comparisons_mockobs.py: the mock sample of the B1 settings is rebuilt with the scan's own rng
#   (default_rng(1), consumed in the same order as B2: per rvir0, load_mock_sample then scan_n_draws permutations),
#   so the binaries' RV curves and the epoch times are exactly the scan's. then for each of n_resample_flag draws,
#   only the scan_survey RV noise is redrawn on both epochs, N(0, rverr), and the B2 'flag' measurement is redone
#   with every star repeated: flag_rv_variable, the unflagged stars' two-epoch mean (flag_average) or epoch 0, one
#   gaussian in v_gsr with the errors. v_gsr only (B2 fits (phi2, v_gsr) with no phi2 errors, and a diagonal gaussian
#   is separable, so its S_vgsr is the same 1D fit).
#   check: the scan's own noise draw is refit too (S_vgsr_scan) and should match B2's table at f_repeat = 1.
# rerun_flag_resampling = False: read the table (raises if missing). True: redo it (loads every GD-1 pickle and the
#   present-day petar binaries, as B2; a few min).
# output: data/noise_resampling/<scan_survey>_noise_<scan_tag>_frepeat1_resampled_n<n><dt_tag>.fits, one row per
#   (Rvir0, draw): N_obs, N_fit, n_flagged, n_flagged_bin, M_vgsr, S_vgsr, S_vgsr_scan, S_true (noiseless CoM).
#   read by the summary-of-dispersions figure (median and 5-95% over draws).
rerun_flag_resampling = False #<-- True: redo the noise draws and overwrite the table
n_resample_flag = 50
resamp_flag_seed = 2028       #<-- default_rng([resamp_flag_seed, rvir_index])
resamp_flag_file = resamp_dir+"%s_noise_%s_frepeat1_resampled_n%i%s.fits" % (scan_survey, scan_tag, n_resample_flag, dt_tag)

def flag_measurement(v_epochs, rverr, v_com):
    """B2's 'flag' measurement with every star repeated -> (mu, sigma_v_gsr, keep, flagged)."""
    repeat = np.ones(len(rverr), dtype=bool)
    flagged = flag_rv_variable(v_epochs, rverr, repeat, v_com)
    keep = ~flagged
    if flag_average:
        v_use, e_use = average_epochs(v_epochs, rverr, repeat)
    else:
        v_use, e_use = v_epochs[:, 0], rverr
    mu, sig = fit_one_component(v_use[keep][:, None], e_use[keep][:, None])
    return mu[0], sig[0], keep, flagged

if rerun_flag_resampling:
    assert sb_mode == 'flag' and multi_epoch, "B4 resamples the 'flag' measurement: set sb_mode = 'flag', multi_epoch = True in B1"
    os.makedirs(resamp_dir, exist_ok=True)
    rng_exp = np.random.default_rng(seed=1) #<-- B2's seed, consumed in B2's order -> the scan's mock samples
    flag_rs_rows = []
    for rvir_index, rvir in enumerate(rvirs):
        s = load_mock_sample(rvir, survey=scan_survey, multi_epoch=multi_epoch, rng=rng_exp)
        N_obs = len(s['is_binary'])
        _ = [rng_exp.permutation(N_obs) for _ in range(scan_n_draws)] #<-- B2's repeat permutations (unused at f_repeat = 1)
        rverr, v_com, v_true = s['rverr'], s['v_com'], s['v_epochs_true']
        _, sig_true = fit_one_component(v_com[:, None], None)
        _, ss_scan, _, _ = flag_measurement(s['v_epochs_obs'], rverr, v_com) #<-- the scan's noise draw

        rng_rs = np.random.default_rng([resamp_flag_seed, rvir_index])
        for d in tqdm(range(n_resample_flag), desc='%.2f pc' % rvir):
            v_ep = v_true + rng_rs.normal(0., 1., size=v_true.shape) * rverr[:, None] #<-- fresh noise, both epochs
            mu_d, ss_d, keep_d, flagged_d = flag_measurement(v_ep, rverr, v_com)
            flag_rs_rows.append({'orbit': 'gd1', 'Rvir0': rvir, 'draw': d, 'N_obs': N_obs, 'N_fit': int(keep_d.sum()),
                                 'n_flagged': int(flagged_d.sum()), 'n_flagged_bin': int((flagged_d & s['is_binary']).sum()),
                                 'M_vgsr': mu_d, 'S_vgsr': ss_d, 'S_vgsr_scan': ss_scan, 'S_true': sig_true[0]})
    t_flag_rs = Table(rows=flag_rs_rows)
    t_flag_rs.meta['SURVEY'] = scan_survey
    t_flag_rs.meta['SBMODE'] = sb_mode
    t_flag_rs.meta['FLAGAVG'] = flag_average
    t_flag_rs.meta['FREPEAT'] = 1.0
    t_flag_rs.meta['DTMEANYR'] = dt_mean_yr
    t_flag_rs.meta['DTSDYR'] = dt_sd_yr
    t_flag_rs.meta['NDRAW'] = n_resample_flag
    t_flag_rs.meta['SEED'] = resamp_flag_seed
    t_flag_rs.meta['COMMENTS'] = ['mock samples (RV curves, epoch times) = the B2 scan (default_rng(1)); only the RV noise redrawn',
                                  'flag_rv_variable (paf.get_detections, p < 0.1), then one gaussian in v_gsr with errors']
    t_flag_rs.write(resamp_flag_file, overwrite=True)
    print("wrote", resamp_flag_file)
elif not os.path.exists(resamp_flag_file):
    raise FileNotFoundError("%s not found: set rerun_flag_resampling = True" % resamp_flag_file)

t_flag_rs = Table.read(resamp_flag_file, format='fits')

# check: the scan's draw refit vs B2's table, and the resampled median / 5-95%
for r in np.unique(t_flag_rs['Rvir0']):
    tr = t_flag_rs[t_flag_rs['Rvir0'] == r]
    row_scan = t_scan[np.isclose(t_scan['Rvir0'], r) & np.isclose(t_scan['f_repeat'], 1.0)]
    lo, med, hi = np.percentile(tr['S_vgsr'], [5, 50, 95])
    print("%.2f pc N=%i: truth %.3f | scan table %.3f, scan draw refit %.3f | resampled %.3f [%.3f, %.3f] km/s,"
          " N_fit %i-%i, flagged binaries %i-%i"
          % (r, tr['N_obs'][0], tr['S_true'][0], row_scan['S_vgsr'][0] if len(row_scan) else np.nan,
             tr['S_vgsr_scan'][0], med, lo, hi, tr['N_fit'].min(), tr['N_fit'].max(),
             tr['n_flagged_bin'].min(), tr['n_flagged_bin'].max()))

# %%
#=========================================================================================#
#   SUMMARY OF DISPERSIONS WE HAVE MEASURED !!! INCLUDING                     #
#       - dispersion (and sigma binary) measurements from the Nibauer paper
#       - dispersion measurement of the jarvis thin stream 
#       - dispersion measurement of our data with analogous nibauer measurements and pooled samples
#       - dispersion measurement of our data with via-like method and f_obs=1 (observe all stars twice)
#=========================================================================================#
# x = the cases, y = a velocity dispersion [km/s]. all error bars are 68% (16-84%), matching Nibauer+26.
#   literature (black):
#     - Jarvis+26 thin-stream sigma_v_gsr (2.49 +/- 0.28; the A5 jarvis_* numbers)
#     - Nibauer+26 (nibauer_gd1.pdf, Sec. 2): sigma_Delta_vr in their three phi1 bins (circles, clumped) and their
#       one global sigma_binary (open square)
#   ours, the rvir0 = 3 pc GD-1 stream (gd1_color):
#     - the Nibauer+26-like NUTS measurement (A3): sigma_stream and sigma_binary from the posterior pooled over every
#       draw in samp_file (focus_survey / focus_rvir / focus_baseline: DESI, 3 pc, 5 yr; 50 draws of 160 stars,
#       35 repeats). independent epochs, so the split between the two is set by the prior (see A4)
#     - rejecting RV-variable stars, Via errors, every star with a ~5 yr second epoch (section B, f_repeat = 1):
#       the median and sum_flag_q (5-95%) over B4's noise resamplings (t_flag_rs), so NOT a 68% bar like the rest
#       (labelled on the plot). the B2 table's own value (one noise draw) is printed.
#     - the truth: std of the noiseless CoM v_gsr of that same Via sample (the table's S_true)
# output: plots/dispersion_summary.pdf
sum_flag_table = "via_noise_nominal_multiepoch_scan_flag_avg_dt5yr_sd0.17yr" #<-- section B's table (scan_name there)
sum_rvir = focus_rvir        #<-- 3 pc; the NUTS samples only exist there
sum_q = (16, 84)             #<-- percentiles for our NUTS error bars
sum_flag_q = (16, 84)         #<-- percentiles over B4's noise resamplings for the rejecting-variables bar
show_truth_line = True       #<-- dotted horizontal line at the truth across our cases

# literature values [km/s]: (median, -err, +err)
nib26_bins = [(r"$[-60,-40]$", 1.7, 1.2, 1.2),
              (r"$[-40,-20]$", 4.8, 1.2, 0.7),
              (r"$[-20,0]$",   3.7, 1.8, 1.2)] #<-- (phi1 bin [deg], sigma_Delta_vr, -, +)
nib26_sb = (2.6, 1.4, 1.2)                     #<-- sigma_binary
jarvis26_ts = (jarvis_svgsr_ts, jarvis_svgsr_ts_err, jarvis_svgsr_ts_err)

# ours: Nibauer+26-like, pooled NUTS samples
assert np.isclose(sum_rvir, focus_rvir), "the NUTS samples (samp_file) are for rvir0 = %g only" % focus_rvir
samp_sum = np.load(samp_file)
def pooled_summary(x, q=sum_q):
    lo, med, hi = np.percentile(np.ravel(x), [q[0], 50, q[1]])
    return med, med - lo, hi - med
nib_ours_ss = pooled_summary(samp_sum['sigma_stream'])
nib_ours_sb = pooled_summary(samp_sum['sigma_binary'])

# ours: rejecting variables (Via, f_repeat = 1) and the truth
t_sum = Table.read(table_path+sum_flag_table+".fits", format='fits')
r_sum = t_sum[np.isclose(t_sum['Rvir0'], sum_rvir) & np.isclose(t_sum['f_repeat'], 1.0)]
assert len(r_sum) == 1, "no f_repeat = 1, rvir0 = %g row in %s" % (sum_rvir, sum_flag_table)
r_sum = r_sum[0]
assert t_flag_rs.meta['SURVEY'] == 'via' and np.isclose(t_flag_rs.meta['DTMEANYR'], 5.0), \
    "B4's table (t_flag_rs) isn't the Via, 5 yr one: check the B1 settings"
s_rs = t_flag_rs['S_vgsr'][np.isclose(t_flag_rs['Rvir0'], sum_rvir)]
assert len(s_rs) > 0, "no rvir0 = %g rows in B4's table" % sum_rvir
flag_lo, flag_med, flag_hi = np.percentile(s_rs, [sum_flag_q[0], 50, sum_flag_q[1]])
flag_ours = (flag_med, flag_med - flag_lo, flag_hi - flag_med)
truth_ours = r_sum['S_true'][i_vgsr] #<-- (phi2, v_gsr) order, i_vgsr from B1

print("Nibauer+26-like (pooled over %i draws): sigma_stream %.2f -%.2f +%.2f, sigma_binary %.2f -%.2f +%.2f km/s"
      % ((samp_sum['sigma_stream'].shape[0],) + nib_ours_ss + nib_ours_sb))
print("  (truths for that run: S_true median over draws %.2f, true rms binary motion median over draws %.2f)"
      % (np.median(samp_sum['S_true']), np.median(samp_sum['sigma_binary_rms'])))
print("rejecting variables (Via, f_repeat = 1): %.3f [%.3f, %.3f] km/s (median, %i-%i%% over %i noise draws);"
      " scan table (one draw) %.3f, %i of %i stars kept (%i flagged, %i of them binaries)"
      % (flag_med, flag_lo, flag_hi, sum_flag_q[0], sum_flag_q[1], len(s_rs), r_sum['S_vgsr'], r_sum['N_fit_mean'],
         r_sum['N_obs'], r_sum['n_flagged_mean'], r_sum['n_flagged_bin_mean']))
print("truth (noiseless CoM std, Via sample of %i): %.3f km/s" % (r_sum['N_obs'], truth_ours))

# --- plot ---
lit_color = 'k'
ss_kw = dict(marker='o', ms=11, capsize=4, elinewidth=2, ls='none')                       #<-- stream dispersions
sb_kw = dict(marker='s', ms=11, capsize=4, elinewidth=2, ls='none', mfc='white', mew=2)   #<-- sigma_binary
def errpt(ax, x, v, color, **kw):
    yerr = None if (v[1] == 0 and v[2] == 0) else [[v[1]], [v[2]]]
    ax.errorbar([x], [v[0]], yerr=yerr, color=color, mec=color, **kw)

x_jar, x_nib, x_nibo, x_flag, x_true = 0, 1.25, 2.75, 4, 5
d_ss = 0.17                  #<-- spacing of the clumped Nibauer+26 bins
fig, ax = plt.subplots(figsize=(15, 6))

errpt(ax, x_jar, jarvis26_ts, lit_color, **ss_kw)
for k, (lab, med, lo, hi) in enumerate(nib26_bins):
    xk = x_nib + (k - 1)*d_ss - 0.15
    errpt(ax, xk, (med, lo, hi), lit_color, **ss_kw)
    ax.text(xk, med + hi + 0.12, lab, rotation=90, ha='center', va='bottom', fontsize=12, color=lit_color)
errpt(ax, x_nib + 0.4, nib26_sb, lit_color, **sb_kw)
# ax.text(x_nib - 0.15, 7.45, r"$\phi_1$ bin [deg]", ha='center', va='bottom', fontsize=12, color=lit_color)

errpt(ax, x_nibo - 0.15, nib_ours_ss, gd1_color, **ss_kw)
errpt(ax, x_nibo + 0.15, nib_ours_sb, gd1_color, **sb_kw)
errpt(ax, x_flag, flag_ours, gd1_color, **ss_kw)
# ax.text(x_flag + 0.1, flag_hi + 0.1, "%i-%i%%\nover noise" % sum_flag_q, ha='left', va='bottom', fontsize=11,
#         color=gd1_color) #<-- this bar isn't 68% like the others
ax.plot([x_true], [truth_ours], marker='x', lw=1, ms=11, color=gd1_color, ls='none')
x_div = 0.5*(x_nib + 0.4 + x_nibo - 0.15) #<-- literature | ours
if show_truth_line:
    ax.hlines(truth_ours, x_div, x_true + 0.6, color=gd1_color, lw=1.2, ls=':', zorder=0)

ax.axvline(x_div, color='0.6', lw=1, ls='--')
ax.text(0.025, 0.95, 
        "literature GD-1 dispersions", 
        ha='left', va='top', fontsize=16, 
        color=lit_color, transform=ax.transAxes)
ax.text(0.45, 0.95, 
        r"this work: $R_{\rm vir,0}$ = %g pc mock GD-1" % sum_rvir,
        ha='left', va='top', fontsize=16, 
        color=gd1_color, transform=ax.transAxes)

ax.set_xticks([x_jar, x_nib, x_nibo, x_flag, x_true])
ax.set_xticklabels(["Jarvis+26\nthin stream", "Nibauer+26", "Nibauer+26-like\n(DESI, 160 stars,\n35 repeats)",
                    "rejecting\nRV variables\n(Via, all stars\n2 epochs)", "truth\n(noiseless\nstd)"], fontsize=14)
ax.tick_params(axis='x', which='both', length=0)
ax.set_xlim(x_jar - 0.6, x_true + 0.6)
ax.set_ylim(0, 9)
ax.set_ylabel("velocity dispersion [km/s]")
ax.legend(handles=[plt.Line2D([], [], color='0.3', **{k: v for k, v in ss_kw.items() if k in ('marker', 'ms', 'ls')}),
                   plt.Line2D([], [], color='0.3', mfc='white', mew=2, **{k: v for k, v in sb_kw.items()
                                                                           if k in ('marker', 'ms', 'ls')})],
          labels=[r"$\sigma_{v_r}$ (stream)", r"$\sigma_{\rm binary}$"], loc='upper right', fontsize=13,
          bbox_to_anchor=(1, 0.9))
plt.savefig(plot_path+"dispersion_summary.pdf", dpi=300, bbox_inches='tight')


# %%

# %%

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
memb_noise = None #<-- None, 'via', 'via10hr', 'desi' (desi: gd1 only)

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

    #### catalog-based photometry + noise, same selection as gmm.py
    phot = data_dict['catalog_photometry'+sfx]
    cut = data_dict['cut_for_catalog_photometry'+sfx]
    matched_full = np.full(len(cut), fill_value=False)
    matched_full[cut] = data_dict['matched_to_catalog_photometry'+sfx]

    noise_dict = dict(data_dict['noise_catalog_photometry'+sfx]) #<-- copy, so the survey keys don't leak back into data_dict
    noise_dict['v_gsr'] = noise_dict['v_gsr_'+noise]
    rverr = noise_dict['rverr_'+noise]

    distances = data_dict['coords_obs'].distance
    noise_dict['v_phi1'] = distances.to(u.km).value * (noise_dict['pm_phi1']*u.mas/u.yr).to(u.radian/u.s).value # km/s
    noise_dict['v_phi2'] = distances.to(u.km).value * (noise_dict['pm_phi2']*u.mas/u.yr).to(u.radian/u.s).value # km/s

    cf = (u.microarcsecond/u.yr).to(u.mas/u.yr)
    good_pm = noise_dict['pm_err_gaia']*cf < 0.5 #<-- mas/yr

    if noise in ['via', 'via10hr']:
        good_RV = rverr<5.0 #km/s
    if noise=='desi':
        top_N_jarvis = np.zeros(len(phot['mG']), dtype=bool)
        top_N_jarvis[np.argsort(phot['mG'])[:N_jarvis]] = True #<-- nans sort to the end
        good_RV = top_N_jarvis & (rverr<10.) #km/s

    use = cut & matched_full & good_pm & good_RV & nonrem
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

# %%
#=====================================================================#
#   C2. FIGURE: |phi2| vs |v_gsr|, coloured by p_wide                   #
#=====================================================================#
# left: binaries as their CoM; right: with the undetected binaries' orbital motion in the RVs.
# show_widths: dashed lines at each component's 1 sigma (intrinsic widths from the table) in phi2 (vertical) and
#   v_gsr (horizontal), black dashed at the single-component fit's sigma, with a legend above each panel.
# output: plots/vr_phi2_correlation.pdf
show_widths = False    #<-- the component-width crosshairs (two-component + single-component fits)
mark_binaries = False  #<-- small black x over the binaries, right (with binaries) panel only

c_labels = ["#E84856", "#F6D4BA"] #<-- results.py's demo-panel colormap: thin = red, wide = peach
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
    ax.set_ylim(1e-3, 50)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'$|\Delta \phi_2|~[\degree]$')
axes[0].set_ylabel(r'$|\Delta v_{\rm GSR}|~[\rm km~s^{-1}]$')

cax = axes[1].inset_axes([1+cbar_pad, 0, cbar_w, 1])
cb = fig.colorbar(ScalarMappable(norm=norm_pc, cmap=cocoon_cmap), cax=cax)
cb.set_label(r'$p_{\rm wide}$')

plt.savefig(plot_path+'vr_phi2_correlation.pdf')

# %%
#=====================================================================#
#=====================================================================#
#   D. EXTRAS, NOT IN THE PAPER                                         #
#=====================================================================#
#=====================================================================#
# the rest of the NUTS / scan exploration, kept so the readme's numbers can be reproduced. needs A2 (and A3 for
#   D3/D4, B1 for D6).

# %%
#---------------------------------------------------------------------#
#   D1. NUTS, one draw of the repeats, every rvir0 x survey x baseline  #
#---------------------------------------------------------------------#
# the 160 BRIGHTEST stars of each A1 catalog, 35 random repeats (the same 35 for both baselines and both surveys:
#   one rng per rvir0), second epoch vr_1 ('1yr') or vr_2 ('5yr'). one row per survey x rvir0 x baseline.
# rerun_nuts_grid = False: read data/gmm_tables/jake_nuts_<nuts_tag>.fits; True: rerun (~2.5 min) and overwrite.
# then: sigma_binary and sigma_stream vs rvir0 for nuts_plot_survey, 1 yr vs 5 yr (median, 16-84%), saved to
#   plots/gd1_<nuts_plot_survey>_jake_nuts_<nuts_tag>.pdf.
rerun_nuts_grid = False #<-- True: rerun the 16 fits (~2.5 min) and overwrite the table
nuts_grid_file = table_path+"jake_nuts_"+nuts_tag+".fits"

if rerun_nuts_grid:
    print("running NUTS sampler")
    nuts_rows = []
    for i_r, rvir in tqdm(enumerate(rvirs)):
        for survey_n in nuts_surveys:
            rng_nuts = np.random.default_rng(seed=[nuts_seed, i_r]) #<-- same repeats for both surveys and baselines
            cat, truth, repeat = jake_nuts_sample(rvir, survey_n, nuts_n_obs, nuts_n_repeat, rng_nuts)
            for bl, k2 in nuts_baselines.items():
                row, _ = nuts_fit_row(cat, truth, repeat, k2, nuts_seed)
                row = {'survey': survey_n, 'Rvir0': rvir, 'baseline': bl, **row}
                nuts_rows.append(row)
                print("%-4s rvir0 %4g %s: sigma_stream %.2f [%.2f, %.2f] (true %.2f) | sigma_binary %.2f [%.2f, %.2f]"
                      " (cap %.2f, true rms %.2f) | r_hat %.3f, %i divergent"
                      % (survey_n, rvir, bl, row['sigma_stream'], row['sigma_stream_p16'], row['sigma_stream_p84'],
                         row['S_true'], row['sigma_binary'], row['sigma_binary_p16'], row['sigma_binary_p84'],
                         row['sb_cap'], row['sigma_binary_rms'], row['rhat_max'], row['n_divergent']))
    nuts_table = Table(rows=nuts_rows)
    nuts_table.meta.update({**nuts_meta, 'NOBS': nuts_n_obs, 'NREPEAT': nuts_n_repeat})
    nuts_table.write(nuts_grid_file, overwrite=True)
    print("wrote", nuts_grid_file)
elif not os.path.exists(nuts_grid_file):
    raise FileNotFoundError("%s not found: set rerun_nuts_grid = True" % nuts_grid_file)

nuts_table = Table.read(nuts_grid_file, format='fits')
nuts_plot_survey = 'desi'
nuts_style = {'1yr': dict(color='#E84855', marker='o', dx=0.93), '5yr': dict(color='#2B59C3', marker='s', dx=1.07)}
tp = nuts_table[nuts_table['survey'] == nuts_plot_survey]
fig, axs = plt.subplots(1, 2, figsize=(15, 7.5))
for ax, p, truth_col, ylabel in [(axs[0], 'sigma_binary', 'sigma_binary_rms', r'$\sigma_{\rm binary}$ [km/s]'),
                                 (axs[1], 'sigma_stream', 'S_true', r'$\sigma_{v_r,\,\rm stream}$ [km/s]')]:
    for bl, st in nuts_style.items():
        tb = tp[tp['baseline'] == bl]
        x = np.asarray(tb['Rvir0'])*st['dx']
        y = np.asarray(tb[p])
        ax.errorbar(x, y, yerr=[y - tb[p+'_p16'], tb[p+'_p84'] - y], color=st['color'], marker=st['marker'],
                    ms=9, lw=2, capsize=0, ls='none',
                    label='NUTS, %s baseline' % bl.replace('yr', ' yr'))
        if p == 'sigma_binary':  # the true binary rms depends on which epochs are used
            ax.plot(x, tb[truth_col], color=st['color'], marker='x', ms=10, mew=2, ls='none',
                    label='true rms binary motion (%s)' % bl.replace('yr', ' yr'))
    if p == 'sigma_stream':
        tb = tp[tp['baseline'] == '1yr']
        ax.plot(tb['Rvir0'], tb[truth_col], color='k', marker='x', ms=10, mew=2, ls='none',
                label='truth (noiseless CoM)')
    ax.set_xscale('log')
    ax.set_xticks(rvirs)
    ax.set_xticklabels(['%g' % r for r in rvirs])
    ax.minorticks_off()
    ax.set_xlabel(r'$r_{\rm vir,0}$ [pc]')
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=13, loc='upper left' if p == 'sigma_binary' else 'upper right')
axs[0].set_title('%s-like, %i stars, %i repeats' % ({'desi': 'DESI', 'via': 'Via'}[nuts_plot_survey],
                                                     nuts_n_obs, nuts_n_repeat), fontsize=15)
plt.tight_layout()
plt.savefig(plot_path+"gd1_%s_jake_nuts_%s.pdf" % (nuts_plot_survey, nuts_tag), dpi=300, bbox_inches='tight')

# %%
#---------------------------------------------------------------------#
#   D2. NUTS draws summary: sigma_binary and sigma_stream vs rvir0      #
#---------------------------------------------------------------------#
# from the A3 tables. small faint points: each draw's posterior median and 16-84%, spread out in x to the left of
#   the tick; big square: pooled over draws (median, 16-84%); cross: the truth, at the pooled point's x.
# output: plots/gd1_<survey>_jake_nuts_<nuts_draw_tag>_<baseline>.pdf
nuts_draw_plot_survey, nuts_draw_plot_baseline = focus_survey, focus_baseline
nuts_draw_color = '#2B59C3'
td = nuts_draw_table[(nuts_draw_table['survey'] == nuts_draw_plot_survey)
                     & (nuts_draw_table['baseline'] == nuts_draw_plot_baseline)]
tpool = nuts_pooled_table[(nuts_pooled_table['survey'] == nuts_draw_plot_survey)
                          & (nuts_pooled_table['baseline'] == nuts_draw_plot_baseline)]
draw_dlogx = np.linspace(-0.11, -0.03, nuts_n_draws) #<-- log10 x offsets of the draws
pool_dlogx = 0.04
fig, axs = plt.subplots(1, 2, figsize=(15, 7.5))
for ax, p, truth_col, ylabel, truth_label in [
        (axs[0], 'sigma_binary', 'sigma_binary_rms', r'$\sigma_{\rm binary}$ [km/s]', 'true rms binary motion'),
        (axs[1], 'sigma_stream', 'S_true', r'$\sigma_{v_r,\,\rm stream}$ [km/s]', 'truth (noiseless CoM)')]:
    for i_r, rvir in enumerate(np.unique(td['Rvir0'])):
        tr = td[td['Rvir0'] == rvir]
        tr = tr[np.argsort(tr['draw'])]
        x = rvir*10**draw_dlogx[:len(tr)]
        y = np.asarray(tr[p])
        ax.errorbar(x, y, yerr=[y - tr[p+'_p16'], tr[p+'_p84'] - y], color=nuts_draw_color,
                    alpha=0.45 if nuts_n_draws <= 10 else 0.25, marker='o', ms=5, lw=1.2, capsize=0, ls='none',
                    label=('single draw of %s' % ('stars + repeats' if nuts_draw_vary_stars else 'repeats'))
                    if i_r == 0 else None)
    xp_ = np.asarray(tpool['Rvir0'])*10**pool_dlogx
    y = np.asarray(tpool[p])
    ax.errorbar(xp_, y, yerr=[y - tpool[p+'_p16'], tpool[p+'_p84'] - y], color=nuts_draw_color, marker='s',
                ms=10, lw=2.5, capsize=0, ls='none', label='pooled over %i draws' % nuts_n_draws)
    ax.plot(xp_, tpool[truth_col], color='k', marker='x', ms=11, mew=2.5, ls='none', label=truth_label)
    ax.set_xscale('log')
    ax.set_xticks(rvirs)
    ax.set_xticklabels(['%g' % r for r in rvirs])
    ax.minorticks_off()
    ax.set_xlabel(r'$r_{\rm vir,0}$ [pc]')
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=13, loc='upper right')
axs[0].set_title('%s-like, %i stars, %i repeats (%s baseline)'
                 % ({'desi': 'DESI', 'via': 'Via'}[nuts_draw_plot_survey], nuts_n_obs, nuts_n_repeat,
                    nuts_draw_plot_baseline.replace('yr', ' yr')), fontsize=15)
plt.tight_layout()
plt.savefig(plot_path+"gd1_%s_jake_nuts_%s_%s.pdf" % (nuts_draw_plot_survey, nuts_draw_tag, nuts_draw_plot_baseline),
            dpi=300, bbox_inches='tight')

# %%
#---------------------------------------------------------------------#
#   D3. per-draw NUTS medians: sigma_stream vs sigma_binary             #
#---------------------------------------------------------------------#
# NOT the joint posterior: each point is one A3 draw's marginal posterior medians, with that draw's marginal
#   16-84% as error bars in x and y, coloured by the number of binaries among the draw's 35 repeats.
# big square: the pooled median and 16-84% in each sigma. truth: the noiseless CoM dispersion of the draw's 160
#   stars (horizontal) and the rms true binary motion over them at the two epochs used (vertical); line = median
#   over draws, band = their 16-84%. output (commented out): plots/gd1_<survey>_<table>_rvir<X>_<baseline>_medians.pdf
sel_ = lambda t: t[(t['survey'] == focus_survey) & (t['baseline'] == focus_baseline)
                   & np.isclose(t['Rvir0'], focus_rvir)]
med_tab, med_pool = sel_(nuts_draw_table), sel_(nuts_pooled_table)[0]

fig, ax = plt.subplots(figsize=(8, 8))
sb, ss = np.asarray(med_tab['sigma_binary']), np.asarray(med_tab['sigma_stream'])
ax.errorbar(sb, ss, xerr=[sb - med_tab['sigma_binary_p16'], med_tab['sigma_binary_p84'] - sb],
            yerr=[ss - med_tab['sigma_stream_p16'], med_tab['sigma_stream_p84'] - ss],
            fmt='none', ecolor='0.6', elinewidth=0.8, alpha=0.5, zorder=2)
sc_ = ax.scatter(sb, ss, c=med_tab['n_bin_repeat'], cmap='viridis', s=45, edgecolor='k', lw=0.6, zorder=3)
fig.colorbar(sc_, ax=ax, label='binaries among the %i repeats' % med_pool['N_repeat'], fraction=0.046, pad=0.03)

# pooled
ax.errorbar(med_pool['sigma_binary'], med_pool['sigma_stream'],
            xerr=[[med_pool['sigma_binary'] - med_pool['sigma_binary_p16']],
                  [med_pool['sigma_binary_p84'] - med_pool['sigma_binary']]],
            yerr=[[med_pool['sigma_stream'] - med_pool['sigma_stream_p16']],
                  [med_pool['sigma_stream_p84'] - med_pool['sigma_stream']]],
            fmt='s', color=gd1_color, mec='k', ms=12, elinewidth=2.5, capsize=0, zorder=5,
            label='pooled over %i draws' % len(med_tab))

# truths: median over draws (line) and 16-84% over draws (band)
for col, axline, axspan in [('S_true', ax.axhline, ax.axhspan), ('sigma_binary_rms', ax.axvline, ax.axvspan)]:
    lo, mid, hi = np.percentile(med_tab[col], [16, 50, 84])
    axspan(lo, hi, color='k', alpha=0.08, lw=0, zorder=0)
    axline(mid, color='k', ls='--', lw=1.2, zorder=1,
           label='truth (noiseless CoM)' if col == 'S_true' else 'true rms binary motion')

lim = 1.05*max(np.max(med_tab['sigma_binary_p84']), np.max(med_tab['sigma_stream_p84']))
ax.plot([0, lim], [0, lim], color='k', ls=':', lw=1, zorder=1, label='1:1')
ax.set_xlim(0, lim)
ax.set_ylim(0, lim)
ax.set_xlabel(r'$\sigma_{\rm binary}$ [km/s] (per-draw posterior median)')
ax.set_ylabel(r'$\sigma_{v_r,\,\rm stream}$ [km/s] (per-draw posterior median)')
ax.set_title('%s-like, $r_{\\rm vir,0}$ = %g pc, %s baseline, %s epochs'
             % ({'desi': 'DESI', 'via': 'Via'}[focus_survey], focus_rvir,
                focus_baseline.replace('yr', ' yr'), nuts_draw_table.meta['LIKELIHD']), fontsize=14)
ax.legend(fontsize=11, loc='upper left')
# plt.savefig(plot_path+"gd1_%s_jake_nuts_%s_rvir%g_%s_medians.pdf" % (focus_survey, nuts_draw_tag, focus_rvir,
#                                                                     focus_baseline), dpi=300, bbox_inches='tight')

# %%
#---------------------------------------------------------------------#
#   D4. pooled joint + marginal posterior (corner)                      #
#---------------------------------------------------------------------#
# from the A3 samples (samp). main panel: the POOLED joint posterior (every draw's samples, equal weight) as a 2D
#   histogram, with its 68% and 95% highest-density regions (on the histogram smoothed by contour_smooth bins);
#   optionally (show_draw_contours) each draw's own 68% contour, faint.
# side panels: the marginals, all as unit-area densities (so a single draw's is taller than the pooled one).
#   pooled = filled histogram with its median (solid) and 16-84% (dotted); each draw's own = faint step histograms.
# truth (black dashed): the noiseless CoM dispersion of the 160 stars and the rms true binary motion over them,
#   median over draws. 1:1 dotted. note sigma_binary's prior is truncated at each draw's own sb_cap.
# output (commented out): plots/gd1_<survey>_jake_nuts_<nuts_draw_tag>_rvir<X>_<baseline>_joint.pdf
show_draw_contours = True #<-- each draw's 68% contour in the joint panel
marg_ymax = 2.5           #<-- marginal panels' density axis limit, in units of the pooled histogram's peak

ss_d, sb_d = samp['sigma_stream'], samp['sigma_binary'] #<-- (n_draws, n_samples)
ss_all, sb_all = ss_d.ravel(), sb_d.ravel()
n_draws_s = ss_d.shape[0]

lim_j = np.percentile(np.concatenate([ss_all, sb_all]), 99.5)
edges = np.linspace(0, lim_j, n_bins_joint + 1)
centers = 0.5*(edges[1:] + edges[:-1])

fig = plt.figure(figsize=(9, 9))
gs = fig.add_gridspec(2, 2, width_ratios=[4, 1], height_ratios=[1, 4], wspace=0.04, hspace=0.04)
ax_j = fig.add_subplot(gs[1, 0])
ax_x = fig.add_subplot(gs[0, 0], sharex=ax_j)
ax_y = fig.add_subplot(gs[1, 1], sharey=ax_j)

# joint: pooled 2D histogram + 68/95% contours (+ each draw's 68%)
H, _, _ = np.histogram2d(sb_all, ss_all, bins=[edges, edges])
ax_j.pcolormesh(edges, edges, H.T, cmap='Greys', shading='flat', rasterized=True, zorder=0)
Hs = gaussian_filter(H, contour_smooth)
l95, l68 = hpd_levels(Hs, [0.95, 0.68])
for lev, a in [(l95, 0.15), (l68, 0.25)]: #<-- shade inside the 95% and 68% regions
    ax_j.contourf(centers, centers, Hs.T, levels=[lev, 1.01*Hs.max()], colors=[gd1_color], alpha=a, zorder=1)
ax_j.contour(centers, centers, Hs.T, levels=[l95, l68], colors=[gd1_color], linewidths=[1.5, 2.5], zorder=3)
if show_draw_contours:
    for k in range(n_draws_s):
        Hk, _, _ = np.histogram2d(sb_d[k], ss_d[k], bins=[edges, edges])
        Hk = gaussian_filter(Hk, contour_smooth)
        ax_j.contour(centers, centers, Hk.T, levels=hpd_levels(Hk, [0.68]), colors=['C0'], linewidths=0.6,
                     alpha=0.35, zorder=2)
ax_j.plot([0, lim_j], [0, lim_j], color='k', ls=':', lw=1, zorder=1)
S_true_med, sb_rms_med = np.median(samp['S_true']), np.median(samp['sigma_binary_rms'])
ax_j.axhline(S_true_med, color='k', ls='--', lw=1.2, zorder=4)
ax_j.axvline(sb_rms_med, color='k', ls='--', lw=1.2, zorder=4)
ax_j.set_xlim(0, lim_j)
ax_j.set_ylim(0, lim_j)
ax_j.set_xlabel(r'$\sigma_{\rm binary}$ [km/s]')
ax_j.set_ylabel(r'$\sigma_{v_r,\,\rm stream}$ [km/s]')

# marginals
for ax_m, d_draws, d_all, truth_val, orient in [(ax_x, sb_d, sb_all, sb_rms_med, 'vertical'),
                                                 (ax_y, ss_d, ss_all, S_true_med, 'horizontal')]:
    for k in range(n_draws_s):
        ax_m.hist(d_draws[k], bins=edges, density=True, orientation=orient, histtype='step', color='C0', lw=0.6,
                  alpha=0.35, zorder=1)
    n_pool, _, _ = ax_m.hist(d_all, bins=edges, density=True, orientation=orient, color=gd1_color, alpha=0.35,
                             lw=0, zorder=2)
    ax_m.hist(d_all, bins=edges, density=True, orientation=orient, histtype='step', color=gd1_color, lw=2, zorder=3)
    (ax_m.set_ylim if orient == 'vertical' else ax_m.set_xlim)(0, marg_ymax*np.max(n_pool))
    p16, p50, p84 = np.percentile(d_all, [16, 50, 84])
    line = ax_m.axvline if orient == 'vertical' else ax_m.axhline
    line(p50, color=gd1_color, ls='-', lw=1.5)
    for q in (p16, p84):
        line(q, color=gd1_color, ls=':', lw=1.5)
    line(truth_val, color='k', ls='--', lw=1.2)
ax_x.tick_params(labelbottom=False, labelleft=False)
ax_y.tick_params(labelleft=False, labelbottom=False)
ss16, ss50, ss84 = np.percentile(ss_all, [16, 50, 84])
sb16, sb50, sb84 = np.percentile(sb_all, [16, 50, 84])
ax_x.set_title('%s-like, $r_{\\rm vir,0}$ = %g pc, %s, %i draws\n'
               % ({'desi': 'DESI', 'via': 'Via'}[focus_survey], focus_rvir,
                  focus_baseline.replace('yr', ' yr'), n_draws_s)
               + r'$\sigma_{\rm stream} = %.2f^{+%.2f}_{-%.2f}$, $\sigma_{\rm binary} = %.2f^{+%.2f}_{-%.2f}$ km/s'
               % (ss50, ss84 - ss50, ss50 - ss16, sb50, sb84 - sb50, sb50 - sb16), fontsize=13)
ax_c = fig.add_subplot(gs[0, 1]) # legend in the empty corner
ax_c.axis('off')
ax_c.legend(handles=[plt.Line2D([], [], color=gd1_color, lw=2.5, label='pooled\n(68, 95%)'),
                     plt.Line2D([], [], color='C0', lw=1, alpha=0.6, label='single draws'),
                     plt.Line2D([], [], color='k', ls='--', lw=1.2, label='truth')],
            loc='center', fontsize=10, frameon=False)
# plt.savefig(plot_path+"gd1_%s_jake_nuts_%s_rvir%g_%s_joint.pdf" % (focus_survey, nuts_draw_tag, focus_rvir,
#                                                                   focus_baseline), dpi=300, bbox_inches='tight')

# %%
#---------------------------------------------------------------------#
#   D5. NUTS with EVERY star repeated: the whole Via catalog, 2 epochs  #
#---------------------------------------------------------------------#
# the same fit (nuts_model: same priors, sigma_binary cap, nuts_shared_stream likelihood), but instead of 160 stars
#   with 35 repeats: every star of the A1 catalog for (nuts_allrep_rvir, nuts_allrep_survey) with finite errors
#   (jake_nuts_pool: 1577 of the 1578 for Via), ALL of them with a second epoch (vr_0 and the ~5 yr vr_2). nothing
#   random about the sample, so it's one fit (jax key nuts_seed).
# rerun_nuts_allrep = False: read the saved .npz; True: rerun (~1 min) and overwrite it + the one-row table.
# outputs: data/nuts_samples/jake_nuts_allrepeat_<shared|indep>_cap<std|max>_<survey>_rvir<X>_<baseline>.npz (A3's
#   format with one "draw"), data/gmm_tables/<same name>.fits (nuts_fit_row's columns).
# then the joint + marginal posterior, as D4 for one fit. show_truth_allrep: the truths (black dashed) and the
#   true total width (grey dashed arc). output (commented out): plots/gd1_<name>_joint.pdf
rerun_nuts_allrep = False #<-- True: rerun the fit (~1 min) and overwrite the .npz + table
show_truth_allrep = False

nuts_allrep_survey = 'via'
nuts_allrep_rvir = 3
nuts_allrep_baseline = ('5yr', 2) #<-- name, which of the catalog's epochs is the second one
nuts_allrep_name = "jake_nuts_allrepeat_%s_cap%s_%s_rvir%g_%s" % ('shared' if nuts_shared_stream else 'indep',
                                                                  nuts_sb_cap, nuts_allrep_survey, nuts_allrep_rvir,
                                                                  nuts_allrep_baseline[0])
allrep_file = nuts_samples_path+nuts_allrep_name+".npz"

if rerun_nuts_allrep:
    cat_all, truth_all = jake_nuts_pool(nuts_allrep_rvir, nuts_allrep_survey)
    repeat_all = np.ones(len(cat_all), dtype=bool)
    row_all, s_all = nuts_fit_row(cat_all, truth_all, repeat_all, nuts_allrep_baseline[1], nuts_seed)
    row_all = {'survey': nuts_allrep_survey, 'Rvir0': nuts_allrep_rvir, 'baseline': nuts_allrep_baseline[0], **row_all}
    print("%s rvir0 %g %s, %i stars all repeated (%i binaries): sigma_stream %.2f [%.2f, %.2f] (true %.2f) | "
          "sigma_binary %.2f [%.2f, %.2f] (cap %.2f, true rms %.2f) | r_hat %.3f, %i div"
          % (nuts_allrep_survey, nuts_allrep_rvir, nuts_allrep_baseline[0], row_all['N_obs'], row_all['n_bin'],
             row_all['sigma_stream'], row_all['sigma_stream_p16'], row_all['sigma_stream_p84'], row_all['S_true'],
             row_all['sigma_binary'], row_all['sigma_binary_p16'], row_all['sigma_binary_p84'], row_all['sb_cap'],
             row_all['sigma_binary_rms'], row_all['rhat_max'], row_all['n_divergent']))

    os.makedirs(nuts_samples_path, exist_ok=True)
    np.savez_compressed(allrep_file,
                        **{p: s_all[p][None, :].astype(np.float32) for p in ['sigma_stream', 'sigma_binary', 'mu']},
                        **{c: np.array([row_all[c]]) for c in ['S_true', 'sigma_binary_rms', 'sb_cap', 'n_bin',
                                                                'n_bin_repeat', 'N_obs']})
    t_ = Table(rows=[row_all])
    t_.meta.update({**nuts_meta, 'NOBS': row_all['N_obs'], 'NREPEAT': row_all['N_repeat']})
    t_.write(table_path+nuts_allrep_name+".fits", overwrite=True)
elif not os.path.exists(allrep_file):
    raise FileNotFoundError("%s not found: set rerun_nuts_allrep = True" % allrep_file)

samp_ar = np.load(allrep_file)
ss1, sb1 = samp_ar['sigma_stream'][0], samp_ar['sigma_binary'][0]
S_true1, sb_rms1, sb_cap1 = samp_ar['S_true'][0], samp_ar['sigma_binary_rms'][0], samp_ar['sb_cap'][0]

lim_1 = 1.05*max(np.percentile(np.concatenate([ss1, sb1]), 99.5), np.hypot(S_true1, sb_rms1) if show_truth_allrep else 0)
edges1 = np.linspace(0, lim_1, n_bins_joint + 1)
centers1 = 0.5*(edges1[1:] + edges1[:-1])

fig = plt.figure(figsize=(9, 9))
gs = fig.add_gridspec(2, 2, width_ratios=[4, 1], height_ratios=[1, 4], wspace=0.04, hspace=0.04)
ax_j = fig.add_subplot(gs[1, 0])
ax_x = fig.add_subplot(gs[0, 0], sharex=ax_j)
ax_y = fig.add_subplot(gs[1, 1], sharey=ax_j)

H1, _, _ = np.histogram2d(sb1, ss1, bins=[edges1, edges1])
ax_j.pcolormesh(edges1, edges1, H1.T, cmap='Greys', shading='flat', rasterized=True, zorder=0)
H1s = gaussian_filter(H1, contour_smooth)
l95, l68 = hpd_levels(H1s, [0.95, 0.68])
for lev, a in [(l95, 0.15), (l68, 0.25)]:
    ax_j.contourf(centers1, centers1, H1s.T, levels=[lev, 1.01*H1s.max()], colors=[gd1_color], alpha=a, zorder=1)
ax_j.contour(centers1, centers1, H1s.T, levels=[l95, l68], colors=[gd1_color], linewidths=[1.5, 2.5], zorder=3)
ax_j.plot([0, lim_1], [0, lim_1], color='k', ls=':', lw=1, zorder=1)
if show_truth_allrep:
    th = np.linspace(0, np.pi/2, 200)
    ax_j.plot(np.hypot(S_true1, sb_rms1)*np.cos(th), np.hypot(S_true1, sb_rms1)*np.sin(th), color='0.4', ls='--',
              lw=1, zorder=4)
    ax_j.axhline(S_true1, color='k', ls='--', lw=1.2, zorder=4)
    ax_j.axvline(sb_rms1, color='k', ls='--', lw=1.2, zorder=4)
ax_j.set_xlim(0, lim_1)
ax_j.set_ylim(0, lim_1)
ax_j.set_xlabel(r'$\sigma_{\rm binary}$ [km/s]')
ax_j.set_ylabel(r'$\sigma_{v_r,\,\rm stream}$ [km/s]')

for ax_m, d1, truth_val, orient in [(ax_x, sb1, sb_rms1, 'vertical'), (ax_y, ss1, S_true1, 'horizontal')]:
    ax_m.hist(d1, bins=edges1, density=True, orientation=orient, color=gd1_color, alpha=0.35, lw=0)
    ax_m.hist(d1, bins=edges1, density=True, orientation=orient, histtype='step', color=gd1_color, lw=2)
    p16, p50, p84 = np.percentile(d1, [16, 50, 84])
    line = ax_m.axvline if orient == 'vertical' else ax_m.axhline
    line(p50, color=gd1_color, ls='-', lw=1.5)
    for q in (p16, p84):
        line(q, color=gd1_color, ls=':', lw=1.5)
    if show_truth_allrep:
        line(truth_val, color='k', ls='--', lw=1.2)
ax_x.set_ylim(bottom=0)
ax_y.set_xlim(left=0)
ax_x.tick_params(labelbottom=False, labelleft=False)
ax_y.tick_params(labelleft=False, labelbottom=False)
ss16, ss50, ss84 = np.percentile(ss1, [16, 50, 84])
sb16, sb50, sb84 = np.percentile(sb1, [16, 50, 84])
ax_x.set_title('%s-like, $r_{\\rm vir,0}$ = %g pc, %s, all %i stars repeated (%i binaries)\n'
               % ({'desi': 'DESI', 'via': 'Via'}[nuts_allrep_survey], nuts_allrep_rvir,
                  nuts_allrep_baseline[0].replace('yr', ' yr'), samp_ar['N_obs'][0], samp_ar['n_bin'][0])
               + r'$\sigma_{\rm stream} = %.2f^{+%.2f}_{-%.2f}$, $\sigma_{\rm binary} = %.2f^{+%.2f}_{-%.2f}$ km/s'
               % (ss50, ss84 - ss50, ss50 - ss16, sb50, sb84 - sb50, sb50 - sb16), fontsize=13)
ax_c = fig.add_subplot(gs[0, 1])
ax_c.axis('off')
# plt.savefig(plot_path+"gd1_%s_joint.pdf" % nuts_allrep_name, dpi=300, bbox_inches='tight')

# %%
#---------------------------------------------------------------------#
#   D6. sigma_binary vs f_repeat (B's scan)                             #
#---------------------------------------------------------------------#
# median, 16-84% over draws, fitted ('fit') or estimated from dv ('dv'), against the rms binary motion (dotted: per
#   epoch, over every star; dashed: the epoch-to-epoch part). empty for sb_mode 'avg' / 'flag' (no sigma_binary).
fig, ax = plt.subplots()
for k, rvir in enumerate(rvirs):
    t = t_scan[t_scan['Rvir0']==rvir]
    t = t[np.argsort(t['f_repeat'])]
    ax.fill_between(t['f_repeat'], t['sigma_binary_p16'], t['sigma_binary_p84'], color='C%i'%k, alpha=0.2, lw=0)
    ax.plot(t['f_repeat'], t['sigma_binary'], marker='o', color='C%i'%k, label='%.2f pc' % rvir)
    ax.axhline(t['sigma_binary_rms'][0], color='C%i'%k, ls=':', lw=1)
    ax.axhline(t['sigma_binary_rms_diff'][0], color='C%i'%k, ls='--', lw=1)
ax.set_xlabel("$f_{\\rm repeat}$")
ax.set_ylabel("$\\sigma_{\\rm binary}$ (%s) [km/s]" % ('fitted' if t_scan.meta['SBMODE'] == 'fit' else 'from $\\Delta v$'))
ax.legend(fontsize=12)

# %%
