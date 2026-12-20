# %%
# (intrinsic) dispersions from single-component fits look smaller 
# than p26 galactocentric radial velocity dispersions. let's 
# measure galactocentric dispersions (sans progenitor) here to 
# check consistency...
# %%
print("loading packages")

print("importing sys")
import sys, os
repo_path = "/n/home02/amphillips/p27_nbody"
script_path = repo_path+"/scripts"

print("petar")
import petar
import numpy as np
import h5py

print("scipy")
from scipy.stats import binned_statistic, norm, multivariate_normal
from scipy.optimize import curve_fit, minimize, Bounds
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline
from scipy.special import expit, logit, logsumexp # inverse-logit / logit, for the f_1 reparameterization


print("astropy")
# import astropy.coordinates as coord
from astropy.coordinates import Galactocentric, ICRS, CartesianRepresentation,CartesianDifferential
from astropy.coordinates import SkyCoord
import astropy.units as u
import astropy.constants as const
from astropy.table import Table

print("gala")
import gala.coordinates as gc
import gala.dynamics as gd
import gala.potential as gp
from gala.dynamics import mockstream as ms
from gala.units import galactic
from gala.coordinates import reflex_correct

print("mpl")
import matplotlib.pyplot as plt
# %matplotlib inline
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib.colors as mcolors
import matplotlib.cm as cm
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse

plt.style.use(script_path+'/vedant.mplstyle')
# %config InlineBackend.figure_format='retina'
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.colors import LinearSegmentedColormap
import cmasher as cm


from tqdm import tqdm

print("my own packages")
sys.path.append(script_path)
from streamframe_EDIT import StreamFrame
import PETAR_ANALYSIS_FUNCTIONS as paf
import inspect_new_sims as simspect 
import pickle
import gmm
import noise as n
print("done")

# %%
p = "/n/holystore01/LABS/itc_lab/Users/amphillips/p27_data_dicts/"
# load some GD-1 streams.
orbit = 'gd1'
rvir0 = 0.75

filename = p+"%s_%.2f.pickle" % (orbit, rvir0)
# filename = p+'gd1_2xN_copy1_6.00.pickle'
with open(filename, 'rb') as handle:
    data_dict = pickle.load(handle)
# %%
cmdict = data_dict['CoM']
cmcoords = data_dict['CoM']['coords']

straight_coord_dict = { ### these are straightened with orbit interp. great. 
    "phi1":cmcoords['phi1'],
    'd_phi2':cmdict['phi2_straight'],
    'v_phi1':cmdict['pm_phi1_straight'],
    'v_phi2':cmdict['pm_phi2_straight'],
    'v_gsr':cmdict['vr_straight'],
    'distance':cmdict['r_straight']
}
# %%
obs_coords_dict = data_dict['sc_straighter']


# %%
def top(sc, p=[1,99], trim_keys=['phi1','d_phi2','distance', 'v_phi1','v_phi2','v_gsr','distance']):
    criteria = []
    for key in trim_keys:
        key_low, key_high = np.percentile(sc[key], q=p)
        key_crit = (sc[key]<=key_high) & (sc[key]>=key_low)
        criteria.append(key_crit)

    trim_criteria = np.logical_and.reduce(criteria)
    return trim_criteria

unbound = data_dict['unbound']
tc = top(straight_coord_dict, p=[1,99])

obstc = top(obs_coords_dict, p=[1,99])


use     = unbound & tc
# obsuse  = unbound & obstc #<-- gives a few more tails because it's using angular velocities/distances instead of physical ones...
obsuse  = unbound & data_dict['trim_new']
# %%
def dispersion_5_95(data):

    return np.quantile(data, 0.95) - np.quantile(data, 0.05)
# %%
# bins = np.arange(-25,30, 5)
# bcs  = (bins[1:]+bins[:-1])/2
# dispersions, _, _ = binned_statistic(straight_coord_dict['phi1'][use], 
#                                      straight_coord_dict['v_gsr'][use],
#                                      bins=bins, statistic='std')

# obsdispersions, _, _ = binned_statistic(obs_coords_dict['phi1'][obsuse], 
#                                      obs_coords_dict['v_gsr'][obsuse],
#                                      bins=bins, statistic='std')

# fig, ax = plt.subplots()
# ax.plot(bcs, dispersions)
# ax.plot(bcs, obsdispersions)
# fig, axs = plt.subplots(2,1,figsize=[8,6], sharex=True)
# plt.subplots_adjust(wspace=0, hspace=0)
# axs[0].scatter(obs_coords_dict['phi1'][use], obs_coords_dict['phi2'][use], s=.1, c='k', rasterized=True)
# axs[1].scatter(obs_coords_dict['phi1'][use], obs_coords_dict['v_gsr'][use], s=.1, c='k', rasterized=True)

# axs[1].set_ylim(-10,10)
# axs[0].set_ylim(-4,4)
# for ax in axs:
#     ax.set_xlim(-90, 10)
# %%
fig, ax = plt.subplots()
ax.hist(obs_coords_dict['v_gsr'][obsuse], bins=100, density=True);
std = np.std(obs_coords_dict['v_gsr'][obsuse])
loc=0
x = np.linspace(loc - 4 * std, loc + 4 * std, 500)
y = norm.pdf(x, loc=loc, scale=std)
ax.plot(x, y, c='k')
ax.set_xlim(-5,5)
# %%
#---------------------------------------------------------------------#
#   (moved) thin / wide membership and the |phi2| vs |v_gsr| plot      #
#---------------------------------------------------------------------#
# the gmm.py membership helpers (case_label, gmm_selection, observed, observed_errors,
# p_cocoon_from_table, case_membership) and the |phi2| vs |v_gsr| figure coloured by p_wide
# (plots/vr_phi2_correlation.pdf) are in appendix.py, cells C1 and C2.

# %%
#---------------------------------------------------------------------#
#   single-component fits, noiseless: galactocentric vs observed frame #
#---------------------------------------------------------------------#
# the same machinery as gmm.py's BIC_one fit: one diagonal gaussian, Powell on
# nll_flat with min_components=1. NB for noiseless data (x_err=None) the ML
# answer is analytic -- mu = sample mean, sigma = sample std (ddof=0) -- so the
# fit is a consistency check; it starts to matter once x_err is passed.
from gmm import pack_params, unpack_params, nll_flat

def fit_one_component(x, xe=None):
    """
    x  : (N, K) data; xe : (N, K) 1 sd errors or None (noiseless)
    returns mu, sigma (K-vectors), and the minimize result
    """
    theta0 = pack_params(np.array([]), np.zeros((1, x.shape[1])), x.std(axis=0)[None, :])
    res = minimize(nll_flat, x0=theta0, args=(x, 1, xe), method='Powell',
                   options={'maxiter': 100000, 'maxfev': 100000})
    _, mu, sig = unpack_params(res.x, K=x.shape[1], min_components=1)
    return mu[0], sig[0], res

# %%
### both frames in comparable units (deg, km/s).
# intrinsic StreamFrame: origin at the GALACTIC CENTRE, velocities relative to the
# progenitor, pm = v_tan / r (r galactocentric) -> v_tan = pm * 4.74047 * r.
# (pm_phi1 isn't multiplied by cos(phi2) there, irrelevant at phi2 ~ 0.)
kms_per_kpc_masyr = 4.740470463533348
r_gc = cmcoords['r'] # kpc, galactocentric (NOT the straightened residual)
gc_kms = {
    'phi1':  cmcoords['phi1'],
    'phi2':  cmdict['phi2_straight'],                              # deg
    'v_phi1': cmdict['pm_phi1_straight'] * kms_per_kpc_masyr * r_gc, # km/s
    'v_phi2': cmdict['pm_phi2_straight'] * kms_per_kpc_masyr * r_gc, # km/s
    'v_r':   cmdict['vr_straight'],                                # km/s, galactocentric radial
}
gc_keys  = ['phi2', 'v_phi1', 'v_phi2', 'v_r']
obs_keys = ['phi2', 'v_phi1', 'v_phi2', 'v_gsr']   # = gmm.py's keys (obs_coords_dict = sc_straighter)

### selections. 'gmm' = exactly gmm.py's noiseless CoM sample (so the obs fit should
# reproduce S_1comp in noiseless_CoM.fits); 'own' = the trims made above in each frame.
selections = {
    'gmm': (data_dict['trim_new'] & unbound, data_dict['trim_new'] & unbound),
    'own': (use, obsuse),   # (galactocentric, observed)
}
which_selection = 'gmm'
gc_sel, obs_sel = selections[which_selection]

### detrend the galactocentric residuals the same way final_datasets.py does the
# observed ones: sc_straighter = orbit track AND a degree-5 polynomial in phi1 (every
# key, fit to the trimmed stars, subtracted from all). the *_straight residuals above
# only have the orbit track removed, so the stream's smooth offset from the orbit
# would otherwise count as dispersion (and the quadrature-summed velocity widths
# wouldn't match between frames). the polynomial is fit to the gc_sel stars.
gc_poly_detrend = True
if gc_poly_detrend:
    gc_kms = simspect.poly_straightening(gc_kms, tc=[np.ones(len(gc_sel), dtype=bool), gc_sel])

x_gc  = np.column_stack([gc_kms[k][gc_sel] for k in gc_keys])
x_obs = np.column_stack([obs_coords_dict[k][obs_sel] for k in obs_keys])

mu_gc,  sig_gc,  res_gc  = fit_one_component(x_gc)
mu_obs, sig_obs, res_obs = fit_one_component(x_obs)

def width_summary(x):
    """(K,) each: std, (p84-p16)/2, p95-p5, (p95-p5)/3.29 -- the last is the gaussian-equivalent sigma."""
    q5, q16, q84, q95 = np.percentile(x, [5, 16, 84, 95], axis=0)
    return x.std(axis=0), (q84 - q16)/2, q95 - q5, (q95 - q5)/(2*norm.ppf(0.95))

print("%s %.2f pc, selection '%s': N_gc = %i, N_obs = %i" % (orbit, rvir0, which_selection, len(x_gc), len(x_obs)))
print("%-14s %8s %8s %10s %8s %12s" % ('', 'sigma_1c', 'std', '(84-16)/2', '95-5', '(95-5)/3.29'))
for frame, keys_f, x, sig in [('gc', gc_keys, x_gc, sig_gc), ('obs', obs_keys, x_obs, sig_obs)]:
    ws = width_summary(x)
    for kk, key in enumerate(keys_f):
        print("%-14s %8.3f %8.3f %10.3f %8.3f %12.3f" % (frame+' '+key, sig[kk], *[w[kk] for w in ws]))

### the table value, for comparison (same sample when which_selection == 'gmm')
t_nl = Table.read(repo_path+'/data/gmm_tables/noiseless_CoM.fits')
row = t_nl[(t_nl['orbit'] == orbit) & np.isclose(t_nl['Rvir0'], rvir0)]
if len(row):
    print("noiseless_CoM.fits S_1comp (phi2, v_phi1, v_phi2, v_gsr):", np.round(np.array(row['S_1comp'][0]), 3))

# %%
### along the stream: per-phi1-bin single-component fits in each frame, vs the
# binned std and the binned 5-95% range (raw and /3.29). in each bin, noiseless,
# the 1D fit = the bin's std; (95-5) is ~3.3x sigma for a gaussian.
fit_bins = np.arange(-25, 30, 5)
fit_bcs = (fit_bins[1:] + fit_bins[:-1])/2

def binned_1comp(phi1, v, bins, min_n=20):
    sig = np.full(len(bins)-1, np.nan)
    for b in range(len(bins)-1):
        inb = (phi1 >= bins[b]) & (phi1 < bins[b+1])
        if inb.sum() >= min_n:
            sig[b] = fit_one_component(v[inb][:, None])[1][0]
    return sig

frames = [('galactocentric $v_r$', gc_kms['phi1'][gc_sel], gc_kms['v_r'][gc_sel], sig_gc[-1]),
          ('observed $v_{\\rm gsr}$', obs_coords_dict['phi1'][obs_sel], obs_coords_dict['v_gsr'][obs_sel], sig_obs[-1])]

fig, axs = plt.subplots(1, 2, figsize=[16, 8], sharey=True) # 2 square panels
for ax, (label, phi1, v, sig_all) in zip(axs, frames):
    sig_bin = binned_1comp(phi1, v, fit_bins)
    std_bin, _, _ = binned_statistic(phi1, v, bins=fit_bins, statistic='std')
    r595, _, _ = binned_statistic(phi1, v, bins=fit_bins, statistic=dispersion_5_95)
    ax.plot(fit_bcs, sig_bin, 'o-', label='1-comp fit per bin')
    ax.plot(fit_bcs, std_bin, 'x--', label='std per bin')
    ax.plot(fit_bcs, r595, 's:', label='95-5% range per bin')
    ax.plot(fit_bcs, r595/(2*norm.ppf(0.95)), 'd:', label='(95-5%)/3.29 per bin')
    ax.axhline(sig_all, c='k', ls='--', label='1-comp fit, whole stream')
    ax.set_title(label)
    ax.set_xlabel(r'$\phi_1$ [deg]')
axs[0].set_ylabel('width [km/s]')
axs[0].legend(fontsize=12)

# %%
 