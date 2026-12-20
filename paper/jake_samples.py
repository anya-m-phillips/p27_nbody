#===================================================================================#
#   reading + making plots with the samples files generated with _exactly_ the      #
#   Nibauer+26 codebase.                                                            #
#===================================================================================#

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
from gmm import (measurement_errors, binary_excess_array,
                 pack_params, unpack_params, nll_flat, N_jarvis)

datapath = '/n/holystore01/LABS/itc_lab/Users/amphillips/p27_data_dicts/' #<-- the pickles
table_path = repo_path+"/data/gmm_tables/"
plot_path = repo_path+"/paper/plots/"
# nuts_samples_path = repo_path+"/data/nuts_samples/" #<-- raw NUTS samples from nibauer26_measurement.py, .npz (gitignored)
nuts_samples_path = repo_path+"/data/jake_samples/"
# jake_path = repo_path+"/for_jake/"                  #<-- the mock catalogs (A1)
resamp_dir = repo_path+"/data/noise_resampling/"    #<-- single-component widths over noise draws (A4)

rvirs = [0.75, 1.5, 3, 6] #<-- also the grid's rvir_index order (0-3)
missing_epoch_err = 1e4   # km/s: the "error" on an epoch a star doesn't have, so it drops out of the likelihood
# %%

samp = Table.read(nuts_samples_path+"/sigma_binary_rvir3_post.fits", format='fits')
# %%
def hpd_levels(H, fracs):
    """density thresholds of a 2D histogram enclosing the given fractions of its mass, highest density first."""
    h = np.sort(H.ravel())[::-1]
    c = np.cumsum(h) / h.sum()
    return [h[min(np.searchsorted(c, f), len(h) - 1)] for f in fracs]

contour_smooth = 2.5      #<-- [bins] gaussian smoothing before contouring


fig, axs = plt.subplots(1,3,figsize=[21,7], sharex=True, sharey=True)
plt.subplots_adjust(hspace=0.03, wspace=0.03)

# k_draws = range(int(1+max(samp['draw'])))
# k_draws = range(5)
k_draws = [0,2,4,6,8]
draw_colors = cmr.sapphire(np.linspace(0, 0.9, len(k_draws)))

# lim_1 = 1.05*max(np.percentile(np.concatenate([
#     samp['sigma_dvr_L'][samp['draw']==k], 
#     samp['sigma_dvr_M'][samp['draw']==k],
#     samp['sigma_dvr_R'][samp['draw']==k],
#     samp['sigma_binary'][samp['draw']==k]]
#     ), 99.5) for k in k_draws)
lim_1=6
n_bins_joint=50
edges1 = np.linspace(0, lim_1, n_bins_joint + 1)
centers1 = 0.5*(edges1[1:] + edges1[:-1])

handles = []

txts = [r'$\phi_1\in(-60\degree, -40\degree]$',
        r'$\phi_1\in(-40\degree, -20\degree]$',
        r'$\phi_1\in(-20\degree, 0\degree]$'
        ]
phi1_keys = ['sigma_dvr_L', 'sigma_dvr_M', 'sigma_dvr_R']

for k in range(len(k_draws)):

    col = draw_colors[k]
    sel = samp['draw']==k



    for j, ax in enumerate(axs):
        p1k = phi1_keys[j]
        sb1, ss1 = samp['sigma_binary'][sel], samp[p1k][sel]
        H1, _, _ = np.histogram2d(sb1, ss1, bins=[edges1, edges1])

        # H1s = gaussian_filter(H1, contour_smooth)
        H1s=H1
        l95, l68 = hpd_levels(H1s, [0.95, 0.68])

        for lev in (l95, l68): # each region filled at alpha 0.5, so the 68% one (on top of the 95%) comes out darker
            ax.contourf(centers1, centers1, H1s.T, levels=[lev, 1.01*H1s.max()], colors=[col], alpha=0.5, zorder=2)
        ax.contour(centers1, centers1, H1s.T, levels=[l95, l68], colors=[col], linewidths=[1.5, 2.5], zorder=3)
        ax.plot(np.median(sb1), np.median(ss1), 'x', color=col, ms=12, mew=2.5, zorder=5) # marginal medians

        ax.set_xlim(0,6)
        ax.set_ylim(0,6)
        ax.set_xlabel(r"$\sigma_{\rm binary}~[\rm km~s^{-1}]$")
        if k==0:
            ax.text(0.9,0.9, txts[j], ha='right', va='top', transform=ax.transAxes)
            ax.set_box_aspect(1)

    handles.append(plt.Line2D([], [], color=col, lw=2.5, label="draw %i" % k))

axs[0].set_ylabel(r"$\sigma_{v_r, \rm stream}~[\rm km~s^{-1}]$")

plt.savefig(plot_path+"gd1_jake_analog_resampled.pdf", dpi=300, bbox_inches='tight')
# %%
