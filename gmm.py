#--------------------------------------------------------------#
#  clean functions to do the gaussian mixture modeling.        #
#   this script saves cocoon info + data_dicts at the end
#                                                              #
#--------------------------------------------------------------#
# %%
# %%
import sys
repo_path = "/n/home02/amphillips/p27_nbody"
script_path = repo_path+"/scripts"
import petar
import numpy as np

from scipy.stats import binned_statistic, norm, multivariate_normal
from scipy.optimize import curve_fit, minimize, Bounds, minimize_scalar
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline
from scipy.special import expit, logit, logsumexp # inverse-logit / logit, for the f_1 reparameterization


# import astropy.coordinates as coord
from astropy.coordinates import Galactocentric, ICRS, CartesianRepresentation,CartesianDifferential
from astropy.coordinates import SkyCoord
import astropy.units as u
import astropy.constants as const
from astropy.table import Table

import gala.coordinates as gc
import gala.dynamics as gd
import gala.potential as gp
from gala.dynamics import mockstream as ms
from gala.units import galactic
from gala.coordinates import reflex_correct

import matplotlib.pyplot as plt
# %matplotlib inline
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib.colors as mcolors
import matplotlib.cm as cm
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
plt.style.use(script_path+'/vedant.mplstyle')
# %config InlineBackend.figure_format='retina'
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.colors import LinearSegmentedColormap

from tqdm import tqdm

sys.path.append(script_path)
from streamframe_EDIT import StreamFrame
import PETAR_ANALYSIS_FUNCTIONS as paf
import inspect_new_sims as simspect 
import pickle
import argparse
# %%
t_jarvis = Table.read(repo_path+"/data/jarvis26_Table7.fits", format='fits')
N_jarvis = len(t_jarvis)# 679 #<-- length of jarvis catalog. 

t_jarvis['P_CONTAMINANT'] = 1-(t_jarvis['P_THIN']+t_jarvis['P_COCOON'])
use_jarvis = t_jarvis['P_CONTAMINANT']<0.5 #<-- minimize contamination.
N_jarvis_members = int(np.sum(use_jarvis)) #<-- 608: P_THIN + P_COCOON > 0.5. every DESI mock sample is cut to this many stars (noisy_selection).

### the Jarvis+26 on-track cuts, made on the OBSERVED (noisy) residuals about the track. every row of
#   their table 7 passes them (it's their post-cut sample), so the 679 include ~71 contaminants.
jarvis_ontrack_max = {'phi2': 6.0, 'pm_phi1': 2.0, 'pm_phi2': 2.0, 'v_gsr': 30.0} #<-- deg, mas/yr, mas/yr, km/s


def jarvis_ontrack(observed):
    """
    the Jarvis+26 on-track cut, |x| < jarvis_ontrack_max[x] in every key, on a dict of OBSERVED
    residuals about the track: phi2 [deg], pm_phi1 (= pm_phi1 cos phi2), pm_phi2 [mas/yr], v_gsr [km/s]
    (e.g. from observed_residuals). NaN -> False.
    """
    with np.errstate(invalid='ignore'):
        return np.logical_and.reduce([np.abs(np.asarray(observed[k])) < lim
                                      for k, lim in jarvis_ontrack_max.items()])


def observed_residuals(data_dict, noise, sfx=''):
    """
    the observed residuals the on-track cut is made on: the true straightened residuals
    (sc_straighter{sfx}) + the saved catalog-photometry noise draw (noise_catalog_photometry{sfx}),
    with v_gsr's noise from v_gsr_<noise>. full length; keys as jarvis_ontrack_max.
    """
    sc, nd = data_dict['sc_straighter'+sfx], data_dict['noise_catalog_photometry'+sfx]
    return {'phi2': sc['phi2'] + nd['phi2'],
            'pm_phi1': sc['pm_phi1'] + nd['pm_phi1'],
            'pm_phi2': sc['pm_phi2'] + nd['pm_phi2'],
            'v_gsr': sc['v_gsr'] + nd['v_gsr_'+noise]}


def brightest_n(mask, mag, n):
    """
    the n brightest (smallest mag) stars inside mask, as a full-length bool mask. if mask has
    fewer than n stars, all of them. returns (selected, n_available = mask.sum()).
    """
    idx = np.flatnonzero(mask)
    selected = np.zeros(len(mask), dtype=bool)
    selected[idx[np.argsort(np.asarray(mag)[idx], kind='stable')][:n]] = True
    return selected, len(idx)


member_subsample_seed = 0 #<-- random_n's default generator, so the same mask always gives the same stars

def random_n(mask, n, rng=None):
    """
    n stars of mask chosen at random (uniformly, without replacement), as a full-length bool mask.
    if mask has fewer than n stars, all of them. rng: a numpy Generator, or None = a fresh
    default_rng(member_subsample_seed), so every script calling noisy_selection on the same pickle
    gets the same stars. returns (selected, n_available = mask.sum()).
    """
    idx = np.flatnonzero(mask)
    rng = np.random.default_rng(member_subsample_seed) if rng is None else rng
    selected = np.zeros(len(mask), dtype=bool)
    selected[rng.choice(idx, size=min(n, len(idx)), replace=False)] = True
    return selected, len(idx)


def noisy_selection(data_dict, noise, sfx='', ontrack=True, verbose=True):
    """
    the stars a noisy (mock-observation) case fits, full length (CoM/luminous ordering). this is THE
    selection: gmm.py, results.py, pa5_caution.py, appendix.py and single_component_comparisons_mockobs.py
    all call it. the stream is already in the straightened observed frame, with binary orbital motion
    in the '_primaries' coords, and catalog photometry + one noise draw painted on (final_datasets.py). then:
      1. the pool (no noise involved): cut_for_catalog_photometry{sfx} (unbound & trim & nonrem)
         & catalog-matched & Gaia pm error < 0.5 mas/yr & a good RV error:
           'via': rverr < 5 km/s.
           'desi': rverr_desi finite and < 10 km/s, i.e. one of the 679 brightest in catalog G, which
                   got Jarvis+26's V_ERRs rank for rank.
      2. the on-track cut, on the observed residuals (observed_residuals: true + the saved noise draw):
           'desi': jarvis_ontrack, |dphi2| < 6 deg, |dpm_phi1|, |dpm_phi2| < 2 mas/yr, |dv_gsr| < 30 km/s.
           'via': |dv_gsr| < 30 km/s only (identical to ontrack_velocity_<noise>{sfx}).
      3. 'desi' only: a random N_jarvis_members (608) of what's left (random_n, fixed seed), so every DESI
         fit sees as many stars as Jarvis+26 have members. random rather than the brightest, because
         Jarvis' 71 contaminants aren't preferentially faint: dropping the faintest would leave errors
         smaller than their members'. prints if fewer than 608 are left.
    ontrack=False returns step 1 only, for redrawing the noise yourself (then apply jarvis_ontrack and
    random_n to each draw).
    """
    if noise not in ('desi', 'via'):
        raise ValueError("noise must be 'desi' or 'via', got %r" % (noise,))
    if 'noise_catalog_photometry'+sfx not in data_dict:
        raise KeyError("this pickle has no mock observations (final_datasets.py only makes them for the "
                       "orbits in its mock_obs_orbits, main grid only)")
    nd = data_dict['noise_catalog_photometry'+sfx]
    cut = data_dict['cut_for_catalog_photometry'+sfx]
    matched_full = np.zeros(len(cut), dtype=bool)
    matched_full[cut] = data_dict['matched_to_catalog_photometry'+sfx]

    good_pm = nd['pm_err_gaia']*(u.microarcsecond/u.yr).to(u.mas/u.yr) < 0.5 #<-- mas/yr. avoid crazy cocoon inflation due to bad gaia pms.
    rverr = nd['rverr_'+noise]
    with np.errstate(invalid='ignore'):
        good_RV = rverr < (10. if noise=='desi' else 5.) #<-- km/s. NaN (no error for this survey) fails it
    pool = cut & matched_full & good_pm & good_RV & data_dict['nonrem']
    if not ontrack:
        return pool

    observed = observed_residuals(data_dict, noise, sfx)
    if noise != 'desi':
        with np.errstate(invalid='ignore'):
            return pool & (np.abs(observed['v_gsr']) < jarvis_ontrack_max['v_gsr'])

    use, n_left = random_n(pool & jarvis_ontrack(observed), N_jarvis_members) #<-- a random 608 (not the brightest, whose V_ERRs would be smaller than jarvis' members')
    if verbose and n_left < N_jarvis_members:
        print("noisy_selection: only %i stars pass the DESI on-track cut (of %i with DESI errors), fewer than the %i Jarvis+26 members"
              % (n_left, pool.sum(), N_jarvis_members))
    return use

# %%
### helper functions here:
def mle_sigma(v, e):
    """
    from Vedant! dispersion estimate given errors e on data points v.
    the same idea (each star's variance is sigma^2 + e_i^2) is what the mixture
    model uses when it's handed x_err -- see component_likelihood. this 1D,
    one-component version is kept as a cross-check: nll_flat(..., min_components=1,
    x_err=e[:,None]) on v[:,None] gives the same sigma. NB the (0, 50) bound is
    in whatever units v is in.

    original docstring
    MLE of the intrinsic dispersion for v_i ~ N(mu, sigma^2 + e_i^2), mu profiled out.
    """
    def nll(sig):
        w = 1 / (sig**2 + e**2)
        mu = np.sum(w * v) / np.sum(w)
        return 0.5 * np.sum(w * (v - mu)**2 - np.log(w))
    return minimize_scalar(nll, bounds=(0, 50), method='bounded').x


def measurement_errors(noise_dict, noise, distances, keys):
    """
    per-star 1 sd measurement uncertainties for the GMM fit, (N, K) in the
    column order of keys, FULL length (index with [use] afterwards). this is
    the x_err handed to the likelihood -- shared with results.py so the
    memberships there are computed with the same errors the fit used.

    noise_dict : a saved noise dict (noise_catalog_photometry[_primaries])
    noise      : 'via' or 'desi' -- picks rverr_<noise>
    distances  : CoM heliocentric distances, a Quantity

    - phi2: 0. Gaia position errors are ~1e-5 deg against ~0.1-1 deg stream
      widths, and final_datasets.py doesn't save them. 0 in quadrature = no change.
    - v_phi1, v_phi2: pm_err_gaia (uas/yr, per component), converted to km/s
      with the same (assumed perfect) distances as the noise draw, so there's no
      distance error term.
    - v_gsr: rverr_<noise>.
    these are the widths the saved noise draw was made from, so the error
    model is exactly right by construction.
    """
    pm_err = (noise_dict['pm_err_gaia']*u.microarcsecond/u.yr).to(u.radian/u.s).value
    v_err = distances.to(u.km).value * pm_err # km/s
    err_by_key = {
        'phi2': np.zeros(len(v_err)),
        'v_phi1': v_err,
        'v_phi2': v_err,
        'v_gsr': noise_dict['rverr_'+noise],
    }
    return np.column_stack([err_by_key[k] for k in keys])


def binary_excess_array(sigma_binary, keys, n_stars, apply_to=None, key='v_gsr'):
    """
    build the (N, K) sigma_binary array the likelihood functions take, from one
    number: sigma_binary in the `key` column (v_gsr by default), 0 everywhere else.

    sigma_binary : the excess dispersion from binary orbital motion [km/s], e.g.
                   sqrt(var(v with binary motion) - var(v CoM)) over stars with
                   repeat RVs.
    keys         : the fit's column order, so the right column gets it.
    apply_to     : None (every star), or an (N,) bool mask of the stars whose
                   velocities still include binary motion -- e.g. ~repeat, since
                   repeat-visit stars already have their CoM velocity. 0 elsewhere.
    """
    out = np.zeros((n_stars, len(keys)))
    rows = np.ones(n_stars, dtype=bool) if apply_to is None else np.asarray(apply_to, dtype=bool)
    out[rows, keys.index(key)] = sigma_binary
    return out


def component_likelihood(x_data, mu, sigma, x_err=None, sigma_binary=None):
    """
    log likelihood of each star under ONE gaussian component, with independent
    (uncorrelated) phase space dimensions.

    x_data : (N, K) array -- N stars, K phase space coords (phi2, v_phi1, v_phi2, v_gsr)
    mu     : (K,) array of means
    sigma  : (K,) array of INTRINSIC standard deviations (NOT variances)
    x_err  : None, or (N, K) array of per-star measurement uncertainties (1 sd),
             same units and column order as x_data. 0 in a column = that
             dimension is measured perfectly.
    sigma_binary : None, or an extra FIXED dispersion from binary orbital motion,
             added in quadrature exactly like x_err: anything that broadcasts to
             (N, K), same column order. (K,) applies it to every star, (N, K) per
             star (e.g. 0 for stars whose CoM velocity is known from repeat visits).
             build it with binary_excess_array. it is NOT fit -- sigma stays the
             intrinsic width with both x_err and sigma_binary taken out.

    returns : (N,) array of ln p(x_i | mu, sigma)

    the product over phase space dimensions,
        p(x_i) = prod_k N(x_ik | mu_k, sigma_k),
    becomes a SUM over k in log space -- this is the "inner" product, and it
    collapses to axis=1 here. broadcasting does the k loop for us.

    with errors: star i's TRUE value is drawn from N(mu, sigma^2), and then we
    observe it with gaussian noise of width e_i. a gaussian convolved with a
    gaussian is a gaussian whose variances add, so the OBSERVED value is
        x_i ~ N(mu_k, sigma_k^2 + e_ik^2).
    that's the whole trick (same as mle_sigma, and "extreme deconvolution",
    Bovy, Hogg & Roweis 2011, for diagonal errors). sigma stays the intrinsic
    width that the fit reports; each star just gets a wider gaussian by its own
    error. (sigma is (K,) and x_err is (N, K), so the sum broadcasts to (N, K).)
    """
    mu = np.atleast_1d(mu)
    sigma = np.atleast_1d(sigma)

    if np.any(sigma <= 0) or not np.all(np.isfinite(sigma)):
        return np.full(x_data.shape[0], -np.inf) #<-- so an optimizer walking into
                                                 #    negative sigma gets rejected
                                                 #    instead of getting a nan.

    if x_err is None and sigma_binary is None:
        scale = sigma #<-- kept separate so the noiseless fits are bit-identical to before
    else:
        var = sigma**2
        if x_err is not None:
            var = var + x_err**2
        if sigma_binary is not None:
            var = var + np.asarray(sigma_binary, dtype=float)**2
        scale = np.sqrt(var)

    return norm.logpdf(x_data, loc=mu, scale=scale).sum(axis=1)

def gmm_negative_loglikelihood(component_fractions, means, sigmas, data, x_err=None,
                               sigma_binary=None):
    """
    all inputs should be numpy arrays
    component fractions should have length (n_components - 1) -- the last weight
    is implicit, fixed by sum(Q) = 1, so only n-1 of them are free
    means, sigmas should have length n_components x four dimensions
    x_err : None, or (N, K) per-star uncertainties, see component_likelihood.
            sigmas are then the INTRINSIC (error-deconvolved) widths.
    sigma_binary : None, or a fixed binary-motion dispersion added in quadrature
            to EVERY component, see component_likelihood.
    """
    ### number of components
    n_components = len(component_fractions)+1 #<-- provide the first n-1 components, last one is so that they sum to 1
    if (len(means)!= n_components) or (len(sigmas)!= n_components):
        raise ValueError("len(means)=%i, len(sigmas)=%i, ncomponents=%i"%(len(means), len(sigmas), n_components))

    # making sure we have valid component fractions
    if np.any(component_fractions <= 0) or np.sum(component_fractions) >= 1:
        return np.inf   # POSITIVE inf: we are MINIMIZING, so invalid must look BAD.

    # checking for positive sigmas.
    if np.any(sigmas <= 0) or not np.all(np.isfinite(sigmas)):
        return np.inf

    
    ln_ps = np.array([component_likelihood(data, means[j], sigmas[j], x_err, sigma_binary)
                      for j in range(n_components)]) #<-- this is the likelihood over the four dimensions

    Qs = np.append(component_fractions, 1 - np.sum(component_fractions))


    ln_Li=logsumexp(np.log(Qs[:,None])+ln_ps, axis=0)

    return -np.sum(ln_Li)

def pack_params(component_fractions, means, sigmas):
    """
    natural parameters -> flat ((n-1) + 2nK,) unconstrained vector.

    component_fractions : (n_components - 1,) -- the last weight is implicit
    means, sigmas       : (n_components, K)
    """
    fracs  = np.atleast_1d(np.asarray(component_fractions, dtype=float))
    means  = np.asarray(means,  dtype=float)
    sigmas = np.asarray(sigmas, dtype=float)

    n_components = len(fracs) + 1
    if (len(means) != n_components) or (len(sigmas) != n_components):
        raise ValueError("len(means)=%i, len(sigmas)=%i, ncomponents=%i"
                         % (len(means), len(sigmas), n_components))
    if np.any(fracs <= 0) or np.sum(fracs) >= 1:
        raise ValueError("component_fractions must all be > 0 and sum to < 1; "
                         "got %s (sum %.6f)" % (fracs, np.sum(fracs)))
    if np.any(sigmas <= 0):
        raise ValueError("sigmas must be positive; got min %g" % np.min(sigmas))

    # alpha_j = ln(Q_j / Q_last). for n=2 this is ln(f_1/(1-f_1)) = logit(f_1).
    alpha = np.log(fracs) - np.log(1 - np.sum(fracs))
    blocks = np.hstack([means, np.log(sigmas)])          # (n_components, 2K)
    return np.concatenate([alpha, blocks.ravel()])

def _bound_pairs(b, shape, name):
    """
    normalize a group of bounds into a float array of shape + (2,).

    accepts None (the whole group unbounded), a single (lo, hi) pair (broadcast
    over the group), or anything reshapeable to (prod(shape), 2). None as an
    individual limit means unbounded on that side and becomes -+inf here --
    inf is easier to transform than None, and it gets turned back into None at
    the end of pack_bounds.
    """
    n = int(np.prod(shape))
    if b is None:
        flat = [(None, None)] * n
    else:
        flat = list(np.reshape(np.asarray(b, dtype=object), (-1, 2)))
        if len(flat) == 1 and n > 1:
            flat = flat * n                      # one pair, applied to the group
        if len(flat) != n:
            raise ValueError("%s: got %i (lo, hi) pairs, expected %i for shape %s"
                             % (name, len(flat), n, shape))

    out = np.empty((n, 2))
    for i, (lo, hi) in enumerate(flat):
        out[i, 0] = -np.inf if lo is None else float(lo)
        out[i, 1] = np.inf if hi is None else float(hi)
    bad = out[:, 0] > out[:, 1]
    if np.any(bad):
        raise ValueError("%s: lower bound above upper bound at index %s"
                         % (name, np.flatnonzero(bad)))
    return out.reshape(shape + (2,))

def pack_bounds(fracs_bounds=None, means_bounds=None, sigmas_bounds=None,
                n_components=None, K=4):
    """
    NATURAL-space bounds -> the ((n-1) + 2nK,) list of (lo, hi) pairs that
    minimize() wants, in the same THETA layout as pack_params.

    the whole point: theta is not the natural parameters, it is
    [alpha_1 ... alpha_{n-1}, mu_1, ln sigma_1, mu_2, ln sigma_2, ...], so a
    bound has to be pushed through the same monotonic reparameterization that
    pack_params applies to the value. both transforms are increasing, so
    (lo, hi) maps to (T(lo), T(hi)) with no reordering:
      f     -> alpha = logit(f)      [n_components == 2 only, see below]
      sigma -> ln sigma
    in particular sigma > 0 becomes ln sigma > -inf, i.e. UNBOUNDED -- positivity
    is already enforced by the parameterization, so those bounds are free and
    passing them costs nothing.

    fracs_bounds  : (n-1, 2) in Q space, or a single pair, or None.
    means_bounds  : (n, K, 2), or a single pair, or None.
    sigmas_bounds : (n, K, 2) in sigma (NOT ln sigma) space, or a pair, or None.
    n_components, K : only needed if they can't be inferred from the arguments.

    NOTE the n_components > 2 restriction on fracs_bounds. alpha_j = ln(Q_j/Q_last)
    depends on ALL the weights, so a box in Q space is not a box in alpha space
    and there is no honest elementwise bound to hand minimize(). for n=2 the map
    is just logit and it is exact -- which covers bounding the cocoon fraction,
    since f_cocoon = 1 - f_1 there. for n>2 use cocoon_fraction_constraint()
    with a constraint-aware method instead.
    """
    # ---- infer the grid shape from whatever was actually handed over --------
    if n_components is None:
        if fracs_bounds is not None and np.ndim(fracs_bounds) > 1:
            n_components = len(np.reshape(np.asarray(fracs_bounds, dtype=object),
                                          (-1, 2))) + 1
        elif means_bounds is not None and np.ndim(means_bounds) == 3:
            n_components = len(means_bounds)
        elif sigmas_bounds is not None and np.ndim(sigmas_bounds) == 3:
            n_components = len(sigmas_bounds)
        else:
            raise ValueError("can't infer n_components from these bounds; "
                             "pass n_components explicitly")
    if means_bounds is not None and np.ndim(means_bounds) == 3:
        K = np.shape(means_bounds)[1]
    elif sigmas_bounds is not None and np.ndim(sigmas_bounds) == 3:
        K = np.shape(sigmas_bounds)[1]
    n_free = n_components - 1

    f = _bound_pairs(fracs_bounds,  (n_free,),        'fracs_bounds')
    m = _bound_pairs(means_bounds,  (n_components, K), 'means_bounds')
    s = _bound_pairs(sigmas_bounds, (n_components, K), 'sigmas_bounds')

    # ---- fractions -> alpha -------------------------------------------------
    if np.isfinite(f).any():
        if n_components != 2:
            raise ValueError("finite fracs_bounds are only well defined for "
                             "n_components=2 (alpha_j couples all the weights); "
                             "got n_components=%i. use cocoon_fraction_constraint()"
                             % n_components)
        if np.any(f < 0) or np.any(f > 1):
            raise ValueError("fracs_bounds must lie in [0, 1]; got %s" % (f,))
        f_alpha = logit(f)          # logit(0) = -inf, logit(1) = +inf, monotonic
    else:
        f_alpha = f                 # already all +-inf

    # ---- sigmas -> ln sigma -------------------------------------------------
    if np.any(s < 0):
        raise ValueError("sigmas_bounds must be >= 0 (they are sigma, not ln sigma)")
    with np.errstate(divide='ignore'):
        s_ln = np.log(s)            # log(0) -> -inf, log(inf) -> inf

    # ---- assemble in pack_params' layout ------------------------------------
    # pack_params does hstack([means, log sigmas]) then ravel, so the mu/ln-sigma
    # pairs stay blocked BY COMPONENT. same thing here, with a trailing (2,).
    blocks = np.concatenate([m, s_ln], axis=1)                 # (n, 2K, 2)
    packed = np.concatenate([f_alpha, blocks.reshape(-1, 2)])  # ((n-1)+2nK, 2)

    expected = n_free + 2 * n_components * K
    if len(packed) != expected:
        raise ValueError("packed %i bounds, expected %i" % (len(packed), expected))

    # back to None for the unbounded sides: scipy takes either, but None is the
    # documented spelling and it reads better when you print the thing.
    return [(None if np.isneginf(lo) else lo,
             None if np.isposinf(hi) else hi) for lo, hi in packed]

def sigma_ratio_constraint(min_ratio, n_components=2, K=4, dims=None,
                           thin_component=0):
    """
    require the cocoon to be at least min_ratio times WIDER than the thin
    component, dimension by dimension -- with a DIFFERENT ratio per dimension
    if you want one.

    this is usually a better handle than bounding the cocoon fraction. bounding
    f_cocoon just clips the answer at whatever wall you put up -- the optimizer
    reports the bound, not a fit. what actually goes wrong for a puffy
    progenitor is that the two components stop being distinguishable, and the
    second one gets used to soak up the non-gaussian wings of the thin stream
    rather than a physically separate cocoon. constraining the SEPARATION says
    what you actually mean: "only call it a cocoon if it's much wider."

    it is exactly LINEAR in theta -- ln sigma is stored there directly, so
    sigma_cocoon / sigma_thin >= R is
        (ln sigma_cocoon)_k - (ln sigma_thin)_k >= ln R,
    one row per phase space dimension. no reparameterization needed. that row
    structure is also why a per-dimension ratio costs nothing: LinearConstraint
    takes a VECTOR lower bound, one entry per row, so ln R just stops being a
    scalar that broadcasts.

    dims : which phase space dimensions to apply it to (default all K). the
           keys order is ['phi2','pm_phi1','pm_phi2','v_gsr'], so dims=[0, 3]
           constrains phi2 and v_gsr only.

    min_ratio : either ONE ratio for every requested dimension, or a list with
           the same length as dims, ALIGNED WITH IT elementwise -- so
               dims=[0, 3], min_ratio=[10.0, 4.0]
           demands a cocoon 10x wider in phi2 and 4x wider in v_gsr. this is the
           physical case: from Jarvis+26 the GD-1 cocoon is ~10x wider in phi2
           but only ~3x in radial velocity, so a single ratio is either too weak
           in phi2 or too strong in v_gsr. the lengths are checked, since
           silently broadcasting a mismatched list would constrain the wrong
           dimension.

    needs 'SLSQP', 'trust-constr' or 'COBYLA' -- Powell ignores constraints.
    """
    from scipy.optimize import LinearConstraint

    dims = list(range(K)) if dims is None else list(dims)
    n_free = n_components - 1
    n_theta = n_free + 2 * n_components * K

    # one ratio per row of the constraint matrix. a scalar is expanded here
    # rather than left to broadcast, so len(ratios) == len(rows) always holds
    # and a wrong-length list is an error instead of a partial constraint.
    ratios = np.asarray(min_ratio, dtype=float)
    if ratios.ndim == 0:
        ratios = np.full(len(dims), float(ratios))
    elif ratios.shape != (len(dims),):
        raise ValueError("min_ratio has shape %s but %i dims were requested; "
                         "pass a single ratio or one per dim, in the same order "
                         "as dims" % (ratios.shape, len(dims)))
    if np.any(ratios <= 0):
        raise ValueError("min_ratio must be > 0 (it is a width ratio, and ln R "
                         "is the bound); got %s" % (ratios,))

    def lnsigma_index(j, k):
        # component j's block starts at n_free + j*2K; mus first, then ln sigmas
        return n_free + j * 2 * K + K + k

    rows = []
    for k in dims:
        row = np.zeros(n_theta)
        row[lnsigma_index(n_components - 1, k)] = 1.0    # cocoon = last
        row[lnsigma_index(thin_component, k)] = -1.0
        rows.append(row)

    return LinearConstraint(np.array(rows), np.log(ratios), np.inf)


def unpack_params(theta, K=4, min_components=2):
    """
    flat unconstrained vector -> natural parameters. inverse of pack_params.

    n_components is INFERRED from the length: len(theta) = (n-1) + 2nK, so
    n = (len(theta) + 1) / (2K + 1). a length that isn't of that form is a
    K/n_components mismatch and raises rather than silently misreshaping.

    min_components stays at 2 by default because for a MIXTURE the n=1 case is
    almost always a wiring mistake (an empty fractions array that got flattened
    away somewhere) rather than something you meant. pass min_components=1 when
    you really do want the single-component model -- the AIC/BIC null -- which is
    what nll_flat_anyn does.
    """
    theta = np.asarray(theta, dtype=float)

    n_components, remainder = divmod(len(theta) + 1, 2 * K + 1)
    if remainder != 0 or n_components < min_components:
        raise ValueError("len(theta)=%i is not (n-1) + 2nK for any n >= %i with "
                         "K=%i" % (len(theta), min_components, K))
    n_free = n_components - 1

    # softmax with the last component pinned at alpha=0. subtracting logsumexp
    # keeps it stable for large |alpha| -- no overflow, and the Qs sum to 1 by
    # construction rather than by luck.
    alpha_full = np.append(theta[:n_free], 0.0)
    Qs = np.exp(alpha_full - logsumexp(alpha_full))

    blocks = theta[n_free:].reshape(n_components, 2 * K)
    means  = blocks[:, :K]
    sigmas = np.exp(blocks[:, K:])

    # return only the n-1 free fractions, to match gmm_negative_loglikelihood's
    # signature -- the last one is always 1 - sum(the rest).
    return Qs[:-1], means, sigmas


def nll_flat(theta, x_data, min_components=2, x_err=None, sigma_binary=None):
    """
    the objective actually handed to minimize().

    x_err : None, or (N, K) per-star uncertainties (see component_likelihood).
            it goes in through args like x_data does, and it comes AFTER
            min_components so the old args=(x_data,) / args=(x_data, 1) calls
            still mean what they did. with errors:
                args=(x_data, 2, x_err)   # mixture
                args=(x_data, 1, x_err)   # single gaussian
    sigma_binary : None, or a fixed binary-motion dispersion, broadcastable to
            (N, K) (see component_likelihood / binary_excess_array). last, so:
                args=(x_data, 1, x_err, sigma_binary)
            x_err can be None there.

    K is read off x_data.shape[1] rather than defaulted, so theta can never be
    unpacked against the wrong number of phase space dimensions.

    min_components is passed straight through to unpack_params. leave it at 2 for
    a mixture, so an accidentally-emptied fractions array still fails loudly.
    pass min_components=1 for the single multivariate (diagonal) gaussian -- the
    null model for the AIC/BIC comparison -- where component_fractions really is
    empty. nothing downstream needs special-casing for that: pack_params turns
    (np.array([]), (1,K) means, (1,K) sigmas) into a length-2K theta with no
    weights in it, unpack_params sends it back to an empty fractions array, and
    gmm_negative_loglikelihood's validity guards are vacuously true on an empty
    array (np.any of nothing is False, np.sum of nothing is 0 < 1) so Qs = [1.0],
    ln Q = 0, and the single-row logsumexp is the identity -- what comes out is
    just the plain single-gaussian log likelihood.

    NOTE minimize() passes this via args, so the single-component call is
    args=(x_data, 1) -- the trailing comma rule applies as always.
    """
    return gmm_negative_loglikelihood(*unpack_params(theta, K=x_data.shape[1],
                                                     min_components=min_components),
                                      x_data, x_err, sigma_binary)


def sort_components(component_fractions, means, sigmas, sort_dim=-1):
    """
    a mixture model has no idea which component you meant to call "thin" -- the
    likelihood is exactly invariant under relabelling the components (this is
    "label switching"), so we impose the convention ourselves: components come
    back ordered NARROWEST -> WIDEST, so component 0 is the thinnest part of the
    stream and the LAST one is the cocoon.

    sort_dim picks which phase space dimension sets the ordering, since a
    component can be the widest in one coordinate and not another. default -1 =
    v_gsr given keys = ['phi2','pm_phi1','pm_phi2','v_gsr'].

    component_fractions : (n_components - 1,) -- the last weight is implicit
    means, sigmas       : (n_components, K)

    NOTE the implicit weight is re-derived after sorting, so the returned
    component_fractions are the n-1 NARROWEST components and the cocoon fraction
    is 1 - sum(returned). that is the number you want to report.
    """
    fracs  = np.atleast_1d(np.asarray(component_fractions, dtype=float))
    means  = np.asarray(means,  dtype=float)
    sigmas = np.asarray(sigmas, dtype=float)

    Qs = np.append(fracs, 1 - np.sum(fracs))       # reconstruct the full weights
    order = np.argsort(sigmas[:, sort_dim])        # narrowest -> widest
    return Qs[order][:-1], means[order], sigmas[order]


def component_responsibilities(x_data, component_fractions, means, sigmas, x_err=None,
                               sigma_binary=None):
    """
    the FULL responsibility matrix: posterior probability that star i was drawn
    from component j, for every component.

        R[j, i] = Q_j p_j(x_i) / sum_k Q_k p_k(x_i)

    x_err : pass the same (N, K) uncertainties the fit used. then p_j is the
            error-broadened gaussian, so a star with a big RV error sitting 5
            km/s off the track isn't automatically called cocoon. with
            x_err=None and a fit that used errors, the memberships are wrong.
    sigma_binary : likewise, pass the same one the fit used (if any).

    everything stays in logs and comes back through a single logsumexp, so this
    never overflows even when the individual ln p are ~ -3000. columns sum to 1
    by construction.

    component_fractions : (n_components - 1,) -- the last weight is implicit
    means, sigmas       : (n_components, K)

    returns : (n_components, N) array in [0, 1]

    NOTE this does NOT care whether the components are sorted -- it just labels
    them in whatever order you hand them over. if you want "component j" to mean
    something physical (j=0 thinnest, j=-1 cocoon), sort first.
    """
    fracs  = np.atleast_1d(np.asarray(component_fractions, dtype=float))
    means  = np.asarray(means,  dtype=float)
    sigmas = np.asarray(sigmas, dtype=float)

    n_components = len(fracs) + 1
    if (len(means) != n_components) or (len(sigmas) != n_components):
        raise ValueError("len(means)=%i, len(sigmas)=%i, ncomponents=%i"
                         % (len(means), len(sigmas), n_components))

    Qs = np.append(fracs, 1 - np.sum(fracs))
    if np.any(Qs <= 0):
        raise ValueError("all component fractions must be > 0 (and sum to < 1); "
                         "got %s" % Qs)

    # (n_components, N) -- ln Q_j + ln p_j(x_i)
    ln_w = np.array([np.log(Qs[j]) + component_likelihood(x_data, means[j], sigmas[j], x_err,
                                                          sigma_binary)
                     for j in range(n_components)])

    return np.exp(ln_w - logsumexp(ln_w, axis=0)) 


def component_membership_probability(x_data, component_fractions, means, sigmas,
                                     component=0, sort_dim=None, x_err=None,
                                     sigma_binary=None):
    """
    posterior probability that each star belongs to the component(s) you ask for.
    this is the indexable version of membership_probability.

    component : int, or a sequence/slice of ints. negative indices work the usual
                numpy way, so component=-1 is the widest (cocoon) component once
                things are sorted. a sequence sums the responsibilities, e.g.
                component=[0, 1] on a 3-component fit gives the whole thin
                stream (the two narrow components together), and
                component=slice(0, -1) gives "everything but the cocoon"
                regardless of n_components.

    sort_dim : None (default) to take the components exactly as given, or a
               phase space dimension index to CHECK that they are already sorted
               narrowest -> widest in that dimension before indexing. pass
               sort_dim=-1 when the index is meant to carry the physical
               narrow -> cocoon meaning, so a mislabelled fit raises instead of
               quietly reporting the wrong population.

    x_err, sigma_binary : whatever the fit used, if anything. see
            component_responsibilities.

    returns : (N,) array in [0, 1]
    """
    sigmas = np.asarray(sigmas, dtype=float)

    if sort_dim is not None:
        widths = sigmas[:, sort_dim]
        if np.any(np.diff(widths) < 0):
            raise ValueError("components are not sorted narrowest -> widest in "
                             "sort_dim=%i (widths %s) -- call sort_components "
                             "first" % (sort_dim, widths))

    R = component_responsibilities(x_data, component_fractions, means, sigmas, x_err,
                                   sigma_binary)

    if isinstance(component, (int, np.integer)):
        return R[component]

    # a sequence or a slice: sum the selected components' responsibilities. the
    # atleast_2d is for the degenerate one-element case, where R[[j]] is already
    # 2-D but R[j:j+1] on a scalar-ish index would not be.
    return np.atleast_2d(R[component]).sum(axis=0)


def membership_probability(x_data, component_fractions, means, sigmas, sort_dim=-1,
                           x_err=None, sigma_binary=None):
    """
    posterior probability that each star belongs to the THIN STREAM, defined as
    any of the n-1 narrower components -- i.e. everything except the final
    (widest) one, which is the cocoon. p_cocoon = 1 - this.

        p_thin(i) = sum_{j < n} Q_j p_j(x_i) / sum_{j} Q_j p_j(x_i)

    this is the thing that actually does the cocoon separation: a soft per-star
    weight rather than a boolean cut. with n_components > 2 the extra narrow
    components soak up the non-gaussian shape of the thin stream (epicyclic
    feathers etc.) instead of being mistaken for a cocoon.

    a thin wrapper on component_membership_probability with
    component=slice(0, -1) -- use that one directly if you want a single
    component rather than the thin/cocoon split.

    ORDER MATTERS: "the last component is the cocoon" is only true if the
    components are sorted, so this checks and refuses rather than quietly
    reporting the wrong population. run sort_components first.

    returns : (N,) array in [0, 1]
    """
    fracs = np.atleast_1d(np.asarray(component_fractions, dtype=float))
    if len(fracs) + 1 < 2:
        raise ValueError("need at least 2 components to separate a cocoon")

    return component_membership_probability(x_data, fracs, means, sigmas,
                                            component=slice(0, -1),
                                            sort_dim=sort_dim, x_err=x_err,
                                            sigma_binary=sigma_binary)

def bic(lnL0, k, N):
    """
    bayesian information criterion, from /old/develop_GMM.py. lower is preferred.

    lnL0 : maximum LOG likelihood (so -result.fun, not result.fun)
    k    : number of free parameters, i.e. len(theta) -- 2K for one component,
           (n-1) + 2nK for n components
    N    : number of data points, len(x_data)
    """
    t1 = -2*lnL0
    t2 = k*np.log(N)
    return t1+t2

# %%
if __name__=="__main__": #<-- uncomment + tab when i want to run something that imports this! 
    print("defining data path/where to put tables")
    datapath = '/n/holystore01/LABS/itc_lab/Users/amphillips/p27_data_dicts/'
    table_path = "/n/home02/amphillips/p27_nbody/data/gmm_tables/"


    ### currently the determination of a "case" is all manual.. 
    # would be nice to automate running all of the [whatever cases i care about]
    print("deciding on case")
    make_plots=True
    constrain_widths=False
    noise = 'via' # <-- None or 'via' or 'desi'
    include_binaries=True
    supplemental=False #<-- True: fit the supplemental sims (simspect.supplemental_sims) instead of the grid; table gets '_supplemental'
    jarvis_data=False #<-- True: fit the real Jarvis+26 DESI GD-1 members (jarvis26.pickle from final_datasets.py --which jarvis) with their own errors. table is 'jarvis26[_constrained]'

    ### command-line overrides of the flags above, e.g. `python gmm.py --noise None --include-binaries False --supplemental True`.
    #   parse_known_args so this still runs as a notebook.
    parser = argparse.ArgumentParser()
    parser.add_argument('--noise', default=noise, type=lambda s: None if s=='None' else s)
    parser.add_argument('--include-binaries', default=include_binaries, type=lambda s: s=='True')
    parser.add_argument('--constrain-widths', default=constrain_widths, type=lambda s: s=='True')
    parser.add_argument('--supplemental', default=supplemental, type=lambda s: s=='True')
    parser.add_argument('--make-plots', default=make_plots, type=lambda s: s=='True')
    parser.add_argument('--jarvis-data', '--jarvis_data', dest='jarvis_data', default=jarvis_data, type=lambda s: s=='True')
    args, _ = parser.parse_known_args()
    noise, include_binaries, constrain_widths = args.noise, args.include_binaries, args.constrain_widths
    supplemental, make_plots, jarvis_data = args.supplemental, args.make_plots, args.jarvis_data

    if jarvis_data:
        ### real data: the observational errors are already in the residuals (nothing to
        #   draw), and the RVs are whatever the binaries do to them. so it's always the
        #   noise=None / include_binaries=False path, with x_err from the table's errors.
        if supplemental:
            raise ValueError("--jarvis-data and --supplemental are mutually exclusive")
        if (noise is not None) or include_binaries:
            print("jarvis data: overriding noise=%s, include_binaries=%s -> None, False" % (noise, include_binaries))
        noise, include_binaries = None, False

    if supplemental and noise is not None:
        raise ValueError("the supplemental sims have no mock observations (final_datasets.py makes them for the "
                         "main grid's gd1 only), so --supplemental needs --noise None")

    if noise is None:
        cd0 = 'noiseless'
    if noise is not None:
        cd0 = noise+"_noise" #< so via_noise or desi_noise

    if include_binaries==True:
        cd1 = 'binaries'
    if include_binaries==False:
        cd1 = 'CoM'

    if constrain_widths==True:
        cd2 = '_constrained'
    if constrain_widths==False:
        cd2 = ''

    case_name = cd0+"_"+cd1+cd2
    if jarvis_data:
        case_name = 'jarvis26'+cd2 #<-- NOT noiseless_CoM, or it'd overwrite the grid table
    table_name = case_name+"_supplemental" if supplemental else case_name #<-- sanity plots still go in the case_name directory

    print("running case:", case_name, "(supplemental sims)" if supplemental else "")


    print("loading grid")
    grid_info = paf.extended_grid_info(scratch=False) 
    lm_colors, hm_colors, simcolors = paf.define_simcolors()
    reordered_colors = hm_colors + lm_colors[::-1]
    cc = reordered_colors[:-1]
    prog_tab = Table.read(repo_path+'/data/FINAL_ics_nolmc.csv')

    # ordering decided here. 
    orbits = ['gd1','aau','pa5','jet','c19']
    init_displacements = [
        grid_info.gd1_init_displacement, 
        grid_info.aau_init_displacement,
        grid_info.pa5_init_displacement,
        grid_info.jet_init_displacement,
        grid_info.c19_init_displacement
        ]

    phi1_lims = [
        (-80, 10),
        (-15,15),
        (-10,10),
        (-20,20),
        (-20,10)
    ]

    masses = ['lm','hm']
    rvirs = [0.75, 1.5, 3, 6]
    copy_options = [0,1,2,3,4]
    # copy_options = [4,3,2,1,0]

    keys = ['phi2','v_phi1','v_phi2','v_gsr'] #<-- for GMM fitting. 


    tab_sims, tab_orbits, tab_rvirs, Mts, Sts, Mc, Sc, fc = [], [], [], [], [], [], [], []
    BIC_one, BIC_two = [], []
    M_1comp, S_1comp = [], []

    ### one (sim, orbit, rvir) per fit. `sim` names the pickle: the orbit for the grid,
    #   the supplemental sim's name otherwise.
    if supplemental:
        runs = [(sim, info['orbit'], info['rvir']) for sim, info in simspect.supplemental_sims.items()]
    else:
        runs = [(orbit, orbit, rvir) for orbit in orbits for rvir in rvirs]
    if (not supplemental) and ((noise is not None) or include_binaries):
        ### main grid: mock observations (final_datasets.py makes them for gd1 only) and the binaries
        #   cases are GD-1 only. every orbit gets noiseless_CoM. the supplemental sims get both noiseless cases.
        runs = [run for run in runs if run[1]=='gd1']
    if jarvis_data:
        runs = [('jarvis26', 'gd1', np.nan)] #<-- one "sim", no rvir (Rvir0 = nan in the table)

    print("starting loop...")
    for sim, orbit, rvir in tqdm(runs):
        ii = orbits.index(orbit) #<-- for phi1_lims

        filename = datapath+("jarvis26.pickle" if jarvis_data else "%s_%.2f.pickle"%(sim, rvir))
        with open(filename, 'rb') as handle:
            data_dict = pickle.load(handle)

        if jarvis_data:
            ### observed residuals about the jarvis track, already in keys' units (PMs -> v_phi
            #   with their distance track in final_datasets.py), and their 1 sd errors in the
            #   same keys. no noise to add; the errors only go into the likelihood.
            sc_straighter = data_dict['sc_straighter']
            errors_dict = data_dict['errors'] #<-- 1 sd uncertainties, not a noise draw
            use = np.asarray(data_dict['p_contam']) < 0.5 #<-- drop likely contaminants (p_contam = 1 - P_THIN - P_COCOON)

        else:
            CMdict, lumdict = data_dict['CoM'], data_dict['luminous']
            coords_obs = data_dict['coords_obs'] #<-- coordinate object
            distances = coords_obs.distance


            ### when deciding whether to include binaries, the decision is between 
            #   
            #   the suffix picks the coords, the percentile trim, and the catalog
            #   photometry/noise products that were made with that trim.
            sfx = '_primaries' if include_binaries else ''
            sc_straighter = data_dict['sc_straighter'+sfx] #<-- dictionary





            if noise is not None:
                ### these dictionaries are from the "just isochrone matching"
                #   photometry generation
                # phot = data_dict['phot']
                # noise_dict = data_dict['noise']

                phot = data_dict['catalog_photometry'+sfx]
                noise_dict = data_dict['noise_catalog_photometry'+sfx]


                noise_dict['v_gsr'] = noise_dict['v_gsr_'+noise] #<-- ie tack on 'via' or 'desi to get the right key here

                rverr = noise_dict['rverr_'+noise] #<-- this is the RV uncertainty. the above is the noise sampled from a gaussian of width rverr_[survey]

                # in a perfect world, we'd fold in a mag-dependent parallax uncertainty -> distance uncertainty 
                #   -> quadrature summed pm + distance uncertainty would give the velocity fractional uncertainty.
                #   however actual distances to stream stars should be a little better than gaia parallax-based distances
                #   and their determination is less straightforward. assuming I know the distances perfectly for now. 
                noise_dict['v_phi1'] = distances.to(u.km).value * (noise_dict['pm_phi1']*u.mas/u.yr).to(u.radian/u.s).value # km/s
                noise_dict['v_phi2'] = distances.to(u.km).value * (noise_dict['pm_phi2']*u.mas/u.yr).to(u.radian/u.s).value # km/s
                noise_dict['d_phi2'] = distances.to(u.kpc).value * (noise_dict['phi2']*u.degree).to(u.radian).value

            ### boolean masks :p
            unbound, nonrem = data_dict['unbound'], data_dict['nonrem']
            inMW_na = data_dict['inMW_na']


            # trim in the space the GMM sees: CoM coords for CoM cases, binary
            #   orbital motion included for binaries cases. same for noisy cases,
            #   since the catalog photometry was matched within the same trim.
            trim_new = data_dict['trim_new'+sfx]
            # (alive / acceptable_G, the isochrone-based masks, are only in the mock-observation pickles, and unused here.)


            if noise is None: #<-- raw N-body case; only care that stuff is within the percentile trim and unbound from the cluster
                use = trim_new & unbound
            
            
            if noise is not None: #<-- semi-realistic observations case: catalog-matched, good errors, on-track on the
                #   OBSERVED residuals; for desi the Jarvis+26 on-track cuts (phi2, PMs, v_gsr) and then the
                #   N_jarvis_members brightest. see noisy_selection.
                use = noisy_selection(data_dict, noise, sfx)




        #### a second for troubleshooting what the best cuts to make are to ~match the DESI mag distribution...
        # ### get a sense of what the DESI RV uncertainties are: 
        # tt = Table.read('/n/home02/amphillips/data/jarvis26_Table7.fits', format='fits')
        # # plt.scatter(tt['GMAG0']-tt['RMAG0'], tt['GMAG0'], c=tt['V_ERR'], cmap='cool')
        # # plt.gca().invert_yaxis()
        # fig, ax = plt.subplots()
        # ax.hist(phot['mG'][use], histtype='step', lw=3)
        # ax.hist(tt['GMAG0'], zorder=0)
        # plt.hist(noise_dict['v_phi2'][use], bins=30)


        # # ax.hist(noise_dict['pm_err_gaia'][use]*cf, bins=20, density=True)
        # # ax.hist(noise_dict['pm_phi2'][use], bins=20, density=True)
        # # ax.hist(noise_dict['pm_phi2'][use], bins=100)
        # # ax.hist(rverr[use], histtype='step', lw=3)
        # # ax.hist(tt['V_ERR'], zorder=0)

        # # ax.hist(rverr[use])
        # # ax.hist(noise_dict['pm_phi2'][use])
        #####################################################
        # fig, ax = plt.subplots(figsize=[9,3])
        # ax.scatter(sc_straighter['phi1'][use], sc_straighter['v_gsr'][use], 
        #            c='k', s=.1)
        # ax.set_xlim(-20,20)

        #### assemble the data and perform the fit: 
        if noise is None:
            x_data = np.column_stack([sc_straighter[k][use] for k in keys])

        if noise is not None:
            x_data = np.column_stack(
                [sc_straighter[k][use]+noise_dict[k][use] for k in keys]
            )

        ### per-star 1 sd uncertainties, (N, K), same column order as keys. these
        #   go into the likelihood so the fitted sigmas are INTRINSIC widths (see
        #   component_likelihood). None for noiseless = the old likelihood exactly.
        #   they're the same widths the saved noise draw was made from, so the
        #   error model is exactly right by construction.
        if noise is None:
            x_err = None

        if jarvis_data: #<-- the real errors, stored under the same keys as the residuals (phi2 err = 0)
            x_err = np.column_stack([errors_dict[k][use] for k in keys]).astype(float)

        if noise is not None:
            x_err = measurement_errors(noise_dict, noise, distances, keys)[use]

        if x_err is not None:
            if not np.all(np.isfinite(x_err)):
                raise ValueError("%s %.2f: %i non-finite errors in the fitted sample"
                                 % (sim, rvir, np.sum(~np.isfinite(x_err))))

        ## set initial guesses for the mixture models: 
        sd = x_data.std(axis=0)
        mu_1, sigma_1 = np.zeros(len(keys)), 0.1 * sd  # thin: narrower than the data
        mu_2, sigma_2 = np.zeros(len(keys)), 10.0 * sd  
        f_1 = 0.9                          # starting at even groups would "let the data decide." but for two components only, guessing 90% thin stream is sort of like a prior. 

        fracs_0 = np.array([f_1])#, f_2])
        means_0 = np.array([mu_1, mu_2])#, mu_3])
        sigmas_0 = np.array([sigma_1, sigma_2])#, sigma_3])
        theta0 = pack_params(fracs_0, means_0, sigmas_0)

        ncomponents = len(fracs_0)+1


        bounds=None

        ### CONSTRAINTS: require the cocoon be at least min_ratio times WIDER
        # than the thin component, PER DIMENSION (aligned elementwise with
        # constraint_dims). keys order is ['phi2','pm_phi1','pm_phi2','v_gsr'].
        constraint_dims = [0, 2, 3]      # phi2, pm_phi2, v_gsr
        min_ratio = [10.0, 5.0, 5.0]     # same order as constraint_dims
        constraints = [sigma_ratio_constraint(min_ratio,
                                            n_components=ncomponents,
                                            K=x_data.shape[1],
                                            dims=constraint_dims)]


        # stage 1: Powell, to land in the right basin. it IGNORES constraints
        # (only warns) but DOES honour bounds, so pass them -- otherwise stage 1
        # can walk the mean outside the box and SLSQP silently CLIPS x0 back in,
        # throwing away the basin Powell was run to find.
        result_free = minimize(nll_flat, x0=theta0, args=(x_data, 2, x_err), method='Powell', # https://en.wikipedia.org/wiki/Powell%27s_method
                            bounds=bounds,
                            options={'maxiter': 100000, 'maxfev': 100000})

        if constrain_widths==True:
            # stage 2: re-fit from there, WITH the constraint. SLSQP from a cold
            # start collapses this likelihood onto a single component, hence two stages.
            result = minimize(nll_flat, x0=result_free.x,
                            args=(x_data, 2, x_err),
                            method='SLSQP',
                            bounds=bounds,          # bounds and constraints coexist
                            constraints=constraints,
                            options={'maxiter': 5000})
        else:
            result=result_free


        ### single-component gaussian, the null model for the BIC comparison.
        # empty fractions array -> length-2K theta; min_components=1 goes in via args.
        theta0_one = pack_params(np.array([]), np.array([np.zeros(len(keys))]), np.array([sd]))
        result_one = minimize(nll_flat, x0=theta0_one, args=(x_data, 1, x_err), method='Powell',
                            options={'maxiter': 100000, 'maxfev': 100000})

        # BIC takes the log likelihood (-nll); k = len(theta) = 2K = 8 for one component, (n-1) + 2nK = 17 for two.
        _, mu_one, sigma_one = unpack_params(result_one.x, K=len(keys), min_components=1)
        M_1comp.append(mu_one[0])
        S_1comp.append(sigma_one[0])
        BIC_one.append(bic(-result_one.fun, k=len(result_one.x), N=len(x_data)))
        BIC_two.append(bic(-result.fun, k=len(result.x), N=len(x_data)))


        # get/save fit parameters: 
        fracs_fit, means_fit, sigmas_fit = sort_components(*unpack_params(result.x, K=x_data.shape[1]))
        # NB: not `for ii in ...` -- that shadows the orbit-loop index.




        if len(fracs_fit)<ncomponents:
            fracs_fit = np.append(fracs_fit, 1-np.sum(fracs_fit))


        f_cocoon = fracs_fit[-1]


        ### append param fits to lists for table:
        Mts.append(means_fit[0]) # thin stream means
        Sts.append(sigmas_fit[0])# thin stream dispersions

        Mc.append(means_fit[1]) # cocoon means
        Sc.append(sigmas_fit[1])# cocoon dispersions

        fc.append(f_cocoon)

        tab_rvirs.append(rvir)
        tab_orbits.append(orbit)
        tab_sims.append(sim)


        if make_plots==True:
            plot_path = '/n/holystore01/LABS/itc_lab/Users/amphillips/p27_sanity_plots/' #<-- keep in step with run.sh's SANITY_PLOTS
                
                
            ##### This will be re-calculated later, in results.py using the parameters that i save to a table now. 
            # for now only calculating because it goes into the sanity check making plots step. 
            p1, p2 = [component_membership_probability(x_data, fracs_fit[:-1], means_fit, sigmas_fit, component=cc_i, x_err=x_err) for cc_i in range(ncomponents)]
            p_thin = p1
            ts = p1>0.5
            p_cocoon = 1-p_thin

            c_labels = ["#CCC9E7", "#2F2F2F"]
            cocoon_cmap = LinearSegmentedColormap.from_list('cocoon_cmap', c_labels)


            order = np.argsort(p_cocoon)
            fig, axs = plt.subplots(len(keys), 2, figsize=[10, 10], width_ratios = [4,1])

            plt.subplots_adjust(hspace=0.03, wspace=0.03)

                
            key_labels = [
                r'$\phi_2~[\degree]$',
                # r'$\mu_{\phi_1}~[\rm mas~yr^{-1}]$',
                # r'$\mu_{\phi_2}~[\rm mas~yr^{-1}]$',
                # r'$d_{\phi_2}~[\rm kpc]$',
                r'$v_{\phi_1}~[\rm km~s^{-1}]$',
                r'$v_{\phi_2}~[\rm km~s^{-1}]$',                
                r'$v_{\rm GSR}~[\rm km~s^{-1}]$',
                r'$d~[\rm kpc]$'
            ]
            for jj, key in enumerate(keys):
                cut = 3*sigmas_fit[-1][jj]

                ax = axs[jj,0]

                y = sc_straighter[key][use][order]
                if noise is not None:
                    y += noise_dict[key][use][order]

                ax.scatter(sc_straighter['phi1'][use][order],  # plot cocoon on top. 
                        y, # plot cocoon on top. 
                        # x_data[:,ii],
                            c=p_cocoon[order], s=5, cmap=cocoon_cmap,
                            # s=0.1, c='k',
                            rasterized=True) 
                # ax.set_ylim(-cut,cut)
                ax.set_xlim(phi1_lims[ii])

                # ax.set_ylim(-3*cut, 3*cut)
                ax.set_ylabel(key_labels[jj], fontsize=15)


                ax = axs[jj,1]
                bins = np.linspace(-cut, cut, 50)

                # tsd, _ = np.histogram(sc_straighter[key][ol_clip & unbound & ~cocoon_selection],
                #                       bins=bins, density=True)

                cocoon_selection = p_thin<0.5
                ax.hist(y[~cocoon_selection], 
                        alpha=1., density=True, #, weights = np.zeros_like(sc_straighter[key][use][~cocoon_selection])+1/sc_straighter[key][use][~cocoon_selection].size, 
                        color=c_labels[0],orientation='horizontal',
                        bins=bins)
                ax.hist(y[cocoon_selection],
                        histtype='step', density=True, #, weights = np.zeros_like(sc_straighter[key][use][cocoon_selection])+1/sc_straighter[key][use][cocoon_selection].size, 
                        lw=2, 
                        color=c_labels[-1],orientation='horizontal',
                        bins=bins)
                ax.set_ylim(-cut,cut)

        

                # too annoying to get the limits to work out. being unrigorous for now...
                ax.set_xticks([])
                ax.set_xticklabels([])
                ax.set_yticks([])
                ax.set_yticklabels([])

                if jj<3:
                    # print("REMOVING TICK LABLES>>>>>")
                    axs[jj,0].set_xticklabels([])
                    axs[jj,1].set_xticklabels([])


            axs[-1,0].set_xlabel(r'$\phi_1~[\degree]$')
            axs[-1,1].set_xlabel(r'density')



            case_dir = case_name+"/" #<-- have made all of these directories in scratch. 
            plt.savefig(plot_path+case_dir+(sim+".pdf" if jarvis_data else "%s_%.2f.pdf"%(sim, rvir)),
                        dpi=300, bbox_inches='tight')

            

            plt.close()


    print("writing table...")
    t_out = Table()
    t_out['sim'] = np.array(tab_sims) #<-- == orbit for the grid
    t_out['orbit'] = np.array(tab_orbits)
    t_out['Rvir0'] = np.array(tab_rvirs)
    t_out['M_ts'] = np.array(Mts)
    t_out['S_ts'] = np.array(Sts)
    t_out['M_c'] = np.array(Mc)
    t_out['S_c'] = np.array(Sc)
    t_out['f_cocoon'] = np.array(fc)
    t_out['M_1comp'] = np.array(M_1comp)
    t_out['S_1comp'] = np.array(S_1comp)
    t_out['BIC_one'] = np.array(BIC_one)
    t_out['BIC_two'] = np.array(BIC_two)
    t_out.write(table_path+table_name+".fits", overwrite=True)

    # %%
    tt = Table.read(table_path+table_name+".fits", format="fits")

    fig, ax = plt.subplots()

    okay_mean = np.abs(tt['M_c']) < 0.5*np.asarray(tt['S_c'])
    okay_bic = tt['BIC_two'] < tt['BIC_one']


    for orbit in orbits:
        orbsel = tt['orbit']==orbit
        
        selection= orbsel # & np.logical_and.reduce(okay_mean.T) & okay_bic #& rvir_cut

        ax.plot(tt['Rvir0'][selection], 
                #  tt['f_cocoon'][selection],
                tt['BIC_one'][selection]/tt['BIC_two'][selection],
                marker='o',
                label=orbit, zorder=0)

        # ax.scatter(tt['Rvir0'][selection], tt['f_cocoon'][selection],
        #         marker='o', 
        #         c=np.log10(tt['BIC_one'][selection] - tt['BIC_two'][selection]),
        #         s=50)
    # ax.set_yscale('log')
    ax.legend(loc='upper left')
    # ax.set_ylim(bottom=0)
# %%
# the repeat-RV / sigma_binary experiment (single-component fits to the 160 brightest DESI-like
#   GD-1 stars) moved to single_component_comparisons_mockobs.py (15 Nov).