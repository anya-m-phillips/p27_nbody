#--------------------------------------------------------------#
#  NIBAUER+26-LIKE MEASUREMENT OF THE MOCK GD-1 DISPERSION       #
#--------------------------------------------------------------#
# the analogous measurement to Nibauer+26 on the mock GD-1 RV catalogs (for_jake/, built in appendix.py A1):
#   posteriors for the stream's v_gsr dispersion and one global sigma_binary, sampled with numpyro's NUTS, with
#   Nibauer+26's priors and (nuts_shared_stream = False) their independent-epoch likelihood (their Eq. 1).
#   this script only RUNS the fits and saves them; the figures are in appendix.py (section A).
# sections:
#   1. setup: imports, paths, the multi-epoch likelihood
#   2. NUTS model + settings (no sampling)
#   3. NUTS over random draws of 160 stars + 35 repeats, rvir0 = 3 pc   toggle: rerun_nuts_draws (~9 min)
#   4. NUTS with every star of the Via catalog repeated (2 epochs)      toggle: rerun_nuts_allrep (~1 min)
# every slow step has a toggle: False (the default) = read what's saved in data/ and print it (raise if it isn't
#   there); True = run it again and overwrite the saved files.
# needs only the A1 catalogs and their truth files (data/for_jake_truth/), no pickles or simulation data.
# (moved here on 12 Dec 2026 from appendix.py's A2, A3 and D5; see log.md.)

# %%
#=====================================================================#
#   1. setup: imports, paths, the multi-epoch likelihood               #
#=====================================================================#
import os
import numpy as np
from astropy.table import Table

import jax
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from numpyro.diagnostics import summary as numpyro_summary
numpyro.enable_x64() #<-- missing epochs have err^2 = missing_epoch_err^2 = 1e8: float32 isn't enough
jnp = jax.numpy

repo_path = "/n/home02/amphillips/p27_nbody"
table_path = repo_path+"/data/gmm_tables/"
nuts_samples_path = repo_path+"/data/nuts_samples/" #<-- raw NUTS samples, .npz (gitignored)
jake_path = repo_path+"/for_jake/"                  #<-- the mock catalogs (appendix.py A1)
jake_truth_path = repo_path+"/data/for_jake_truth/" #<-- their per-star truth, not for sending

rvirs = [0.75, 1.5, 3, 6] #<-- also the grid's rvir_index order (0-3)
missing_epoch_err = 1e4   # km/s: the "error" on an epoch a star doesn't have, so it drops out of the likelihood


#---------------------------------------------------------------------#
#   multi-epoch likelihood (derivation: memos/multiepoch_likelihood/)    #
#   (the only copy now: dispersion_summary.py's was removed, 21 Dec 2026) #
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

# %%
#=====================================================================#
#   2. NUTS: model, sample selection, settings (no sampling here)      #
#=====================================================================#
# posteriors for the stream's v_gsr dispersion and a global sigma_binary from the A1 catalogs, sampled with
#   numpyro's NUTS as Nibauer+26 do. no phi2 / stream width.
# the sample: nuts_n_obs = 160 stars (Nibauer+26: 160 GD-1 stars), of which nuts_n_repeat = 35 random ones have
#   a second epoch (Nibauer+26: 35). every star has vr_0; a repeat's second epoch is vr_1 (~1 yr later) or vr_2
#   (~5 yr later).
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
nuts_n_obs = 160          # stars per fit (Nibauer+26: 160)
nuts_n_repeat = 35        # of which this many (random) have a second epoch (Nibauer+26: 35)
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
#   3. NUTS over random draws of the 160 stars and the 35 repeats       #
#=====================================================================#
# one Nibauer+26-like measurement is one draw: 160 stars, 35 of them with a second epoch. which binaries land
#   among the 35 repeats moves the posterior by more than its width, so: the same NUTS fit for nuts_n_draws
#   random draws, per rvir0 in nuts_draw_rvirs, for nuts_draw_surveys x nuts_draw_baselines.
# nuts_draw_vary_stars = True (the paper): each draw picks its 160 stars at random (uniformly, without
#   replacement) from the FULL catalog of the survey (jake_nuts_pool: every star with finite errors; desi 679,
#   the Jarvis-error stars; via 1577 of the 1578), then 35 of those 160 at random as the repeats.
# nuts_draw_vary_stars = False: every draw has the same 160 BRIGHTEST stars and only the 35 repeats change.
# the rng is default_rng([nuts_seed, rvir_index]), one per rvir0 x survey; draw d uses jax key nuts_seed + d.
# pooled = all draws' posterior samples concatenated with equal weight, i.e. the posterior marginalized over the
#   draws.
# rerun_nuts_draws = False: read the saved tables and print the pooled rows. True: run it again (~9 min for 50
#   draws) and overwrite them.
# outputs: data/gmm_tables/jake_nuts_<nuts_draw_tag>.fits (one row per survey x rvir0 x baseline x draw),
#   ..._pooled.fits (one row per survey x rvir0 x baseline), nuts_draw_tag = <nuts_tag>_ndraw<n>[_varystars];
#   the raw samples data/nuts_samples/jake_nuts_<nuts_draw_tag>_<survey>_rvir<X>_<baseline>.npz ((n_draws,
#   n_samples) per parameter, plus per-draw truths / counts; gitignored). appendix.py reads the .npz.
rerun_nuts_draws = False #<-- True: rerun NUTS for every draw (~9 min) and overwrite the tables + .npz

nuts_n_draws = 50
nuts_draw_rvirs = [3] #<-- rvir0 = 3 pc only: its one-component width best matches the GD-1 thin stream
nuts_draw_surveys = ['desi']
nuts_draw_baselines = {'5yr': 2} #<-- name -> which of the catalog's epochs is the repeats' second one
nuts_draw_vary_stars = True #<-- True: redraw the 160 stars too, from the full catalog; False: always the 160 brightest
nuts_draw_tag = nuts_tag + "_ndraw%i" % nuts_n_draws + ("_varystars" if nuts_draw_vary_stars else "")

nuts_draw_file = table_path+"jake_nuts_"+nuts_draw_tag+".fits"
nuts_pooled_file = table_path+"jake_nuts_"+nuts_draw_tag+"_pooled.fits"
def nuts_draw_samples_file(survey, rvir, baseline):
    return nuts_samples_path+"jake_nuts_%s_%s_rvir%g_%s.npz" % (nuts_draw_tag, survey, rvir, baseline)

if rerun_nuts_draws:
    nuts_draw_rows, nuts_pooled_rows = [], []
    for i_r, rvir in enumerate(rvirs):
        if rvir not in nuts_draw_rvirs:
            continue
        for survey_n in nuts_draw_surveys:
            rng_nuts = np.random.default_rng(seed=[nuts_seed, i_r])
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
    for f in [nuts_draw_file, nuts_pooled_file] + [nuts_draw_samples_file(sv, r, bl) for r in nuts_draw_rvirs
                                                   for sv in nuts_draw_surveys for bl in nuts_draw_baselines]:
        if not os.path.exists(f):
            raise FileNotFoundError("%s not found: set rerun_nuts_draws = True" % f)

nuts_pooled_table = Table.read(nuts_pooled_file, format='fits')
for prow_ in nuts_pooled_table:
    print("%s rvir0 %g %s, pooled over %i draws: sigma_stream %.2f [%.2f, %.2f] (truth %.2f) | sigma_binary %.2f"
          " [%.2f, %.2f] (true rms %.2f)" % (prow_['survey'], prow_['Rvir0'], prow_['baseline'], prow_['n_draws'],
                                             prow_['sigma_stream'], prow_['sigma_stream_p16'], prow_['sigma_stream_p84'],
                                             prow_['S_true'], prow_['sigma_binary'], prow_['sigma_binary_p16'],
                                             prow_['sigma_binary_p84'], prow_['sigma_binary_rms']))

# %%
#=======================================================================#
#   4. NUTS with EVERY star repeated: the whole Via catalog, 2 epochs   #
#=======================================================================#
# the same fit (nuts_model: same priors, sigma_binary cap, nuts_shared_stream likelihood), but instead of 160 stars
#   with 35 repeats: every star of the A1 catalog for (nuts_allrep_rvir, nuts_allrep_survey) with finite errors
#   (jake_nuts_pool: 1577 of the 1578 for Via), ALL of them with a second epoch (vr_0 and the ~5 yr vr_2). nothing
#   random about the sample, so it's one fit (jax key nuts_seed).
# rerun_nuts_allrep = False: read the saved table and print it; True: rerun (~1 min) and overwrite the .npz + table.
# outputs: data/nuts_samples/jake_nuts_allrepeat_<shared|indep>_cap<std|max>_<survey>_rvir<X>_<baseline>.npz
#   (section 3's format with one "draw", plus N_obs), data/gmm_tables/<same name>.fits (nuts_fit_row's columns).
#   appendix.py plots the .npz.
rerun_nuts_allrep = False #<-- True: rerun the fit (~1 min) and overwrite the .npz + table

nuts_allrep_survey = 'via'
nuts_allrep_rvir = 3
nuts_allrep_baseline = ('5yr', 2) #<-- name, which of the catalog's epochs is the second one
nuts_allrep_name = "jake_nuts_allrepeat_%s_cap%s_%s_rvir%g_%s" % ('shared' if nuts_shared_stream else 'indep',
                                                                  nuts_sb_cap, nuts_allrep_survey, nuts_allrep_rvir,
                                                                  nuts_allrep_baseline[0])
allrep_file = nuts_samples_path+nuts_allrep_name+".npz"
allrep_table_file = table_path+nuts_allrep_name+".fits"

if rerun_nuts_allrep:
    cat_all, truth_all = jake_nuts_pool(nuts_allrep_rvir, nuts_allrep_survey)
    repeat_all = np.ones(len(cat_all), dtype=bool)
    row_all, s_all = nuts_fit_row(cat_all, truth_all, repeat_all, nuts_allrep_baseline[1], nuts_seed)
    row_all = {'survey': nuts_allrep_survey, 'Rvir0': nuts_allrep_rvir, 'baseline': nuts_allrep_baseline[0], **row_all}

    os.makedirs(nuts_samples_path, exist_ok=True)
    np.savez_compressed(allrep_file,
                        **{p: s_all[p][None, :].astype(np.float32) for p in ['sigma_stream', 'sigma_binary', 'mu']},
                        **{c: np.array([row_all[c]]) for c in ['S_true', 'sigma_binary_rms', 'sb_cap', 'n_bin',
                                                                'n_bin_repeat', 'N_obs']})
    t_ = Table(rows=[row_all])
    t_.meta.update({**nuts_meta, 'NOBS': row_all['N_obs'], 'NREPEAT': row_all['N_repeat']})
    t_.write(allrep_table_file, overwrite=True)
    print("wrote", allrep_file, "and", allrep_table_file)
else:
    for f in (allrep_file, allrep_table_file):
        if not os.path.exists(f):
            raise FileNotFoundError("%s not found: set rerun_nuts_allrep = True" % f)

row_all = Table.read(allrep_table_file, format='fits')[0]
print("%s rvir0 %g %s, %i stars all repeated (%i binaries): sigma_stream %.2f [%.2f, %.2f] (true %.2f) | "
      "sigma_binary %.2f [%.2f, %.2f] (cap %.2f, true rms %.2f) | r_hat %.3f, %i div"
      % (row_all['survey'], row_all['Rvir0'], row_all['baseline'], row_all['N_obs'], row_all['n_bin'],
         row_all['sigma_stream'], row_all['sigma_stream_p16'], row_all['sigma_stream_p84'], row_all['S_true'],
         row_all['sigma_binary'], row_all['sigma_binary_p16'], row_all['sigma_binary_p84'], row_all['sb_cap'],
         row_all['sigma_binary_rms'], row_all['rhat_max'], row_all['n_divergent']))

# %%
