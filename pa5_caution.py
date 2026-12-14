#---------------------------------------------------#
#   a closer look at the Pal 5-like streams and     #
#   their two-component mixture models              #
#---------------------------------------------------#
# notebook-style (# %% cells). the helpers are copied from results.py (importing results runs
#   that whole notebook); they rebuild exactly the sample gmm.py fit for a case and evaluate the
#   saved mixture model on it, so p_wide here is the same as in results.py's demo panels.
# %%
import sys
repo_path = "/n/home02/amphillips/p27_nbody"
script_path = repo_path+"/scripts"
sys.path.append(script_path)

import pickle
import numpy as np
import petar #<-- so pickles with the petar singles/binaries objects can be unpickled
import astropy.units as u
from astropy.table import Table
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
plt.style.use(script_path+'/vedant.mplstyle')

import gmm

datapath = '/n/netscratch/conroy_lab/Lab/amphillips/p27_data_dicts/' #<-- the pickles
table_path = repo_path+"/data/gmm_tables/"
plot_path = repo_path+"/plots/"

# %%
#-----------------------------------------------#
#   helpers (copies of results.py's)            #
#-----------------------------------------------#
fit_keys = ['phi2','v_phi1','v_phi2','v_gsr'] #<-- gmm.py's keys; also the order of the M_*/S_* columns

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
        N_jarvis = 679 #<-- length of jarvis catalog.
        top_N_jarvis = np.zeros(len(phot['mG']), dtype=bool)
        top_N_jarvis[np.argsort(phot['mG'])[:N_jarvis]] = True #<-- nans sort to the end
        good_RV = top_N_jarvis & (rverr<10.) #km/s

    use = cut & matched_full & good_pm & good_RV & nonrem & data_dict['ontrack_velocity_'+noise+sfx] #<-- on-track cut on the noisy v_gsr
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
    p_cocoon (= p_wide) per star under the mixture model saved in one row of a gmm table.
    the table's sigmas are INTRINSIC widths for noisy cases, so pass the same
    x_err the fit used (observed_errors) or the memberships come out wrong.
    '''
    means_fit = np.array([row['M_ts'][0], row['M_c'][0]])
    sigmas_fit = np.array([row['S_ts'][0], row['S_c'][0]])
    fracs_fit = np.array([1-row['f_cocoon'][0], row['f_cocoon'][0]])
    p_thin = gmm.component_membership_probability(x_data, fracs_fit[:-1], means_fit, sigmas_fit, component=0, x_err=x_err)
    return 1-p_thin


def pwide_data(orbit, rvir, tt, ykey, noise=None, include_binaries=False):
    '''
    results.py's demo_data for one plotted coordinate: the gmm.py fit sample for this
    case, p_wide under the saved mixture model, and `ykey` (any key of sc_straighter,
    with the saved noise draw added if noisy).

    returns phi1, y, p_wide, row (all cut to the fitted stars).
    '''
    row = tt[(tt['orbit']==orbit) & (tt['Rvir0']==rvir)]
    if len(row)!=1:
        raise ValueError("expected one table row for %s rvir0=%g, found %d"%(orbit, rvir, len(row)))

    with open(datapath+"%s_%.2f.pickle"%(orbit, rvir), 'rb') as handle:
        data_dict = pickle.load(handle)

    use, sc_straighter, noise_dict = gmm_selection(data_dict, noise=noise, include_binaries=include_binaries)
    x_data = np.column_stack([observed(k, sc_straighter, noise_dict, use) for k in fit_keys])
    x_err = observed_errors(data_dict, noise_dict, noise, use)
    p_wide = p_cocoon_from_table(x_data, row, x_err)

    y = observed(ykey, sc_straighter, noise_dict, use)
    return sc_straighter['phi1'][use], y, p_wide, row


# %%
#-----------------------------------------------#
#   p_wide scatter: Pal 5-like streams,         #
#   rvir0 = 0.75 pc (top) and 6 pc (bottom)     #
#-----------------------------------------------#
orbit = 'pa5'
ykey = 'v_gsr' #<-- vertical axis: any key of sc_straighter, e.g. 'phi2', 'v_gsr', 'pm_phi1', 'v_phi1', ...
pwide_rvirs = [0.75, 6.0] #<-- one panel each, top to bottom
noise = None #<-- None, 'via', 'via10hr', 'desi' (the table has to exist)
include_binaries = False
phi1_lim = (-13,13) #<-- results.py's orbit_lim_map['pa5']

ykey_labels = {
    'phi2':     r'$\phi_2~[\degree]$',
    'd_phi2':   r'$\Delta \phi_2~[\rm kpc]$',
    'pm_phi1':  r'$\mu_{\phi_1}~[\rm mas~yr^{-1}]$',
    'pm_phi2':  r'$\mu_{\phi_2}~[\rm mas~yr^{-1}]$',
    'v_phi1':   r'$v_{\phi_1}~[\rm km~s^{-1}]$',
    'v_phi2':   r'$v_{\phi_2}~[\rm km~s^{-1}]$',
    'v_gsr':    r'$v_{\rm GSR}~[\rm km~s^{-1}]$',
    'distance': r'$\Delta d~[\rm kpc]$',
}

c_labels = [ "#FFFFF3", "#6BBC62",] #<-- results.py's GD-1 demo-panel colours (p_wide = 0 -> 1, i.e. thin -> wide)
cocoon_cmap = LinearSegmentedColormap.from_list('cocoon_cmap', c_labels)
norm_pc = Normalize(vmin=0, vmax=1)

case_name = case_label(noise, include_binaries)
tt = Table.read(table_path+case_name+".fits", format="fits")

# the noisy samples are ~1e2 stars for pa5, the noiseless ones ~1e4: bigger, outlined points for "observed" data
point_kw = dict(s=20) if noise is None else dict(s=50)

# two long, thin panels (~3:1 each), sharing phi1, plus a thin colorbar column
fig = plt.figure(figsize=[8, 6])
outer = fig.add_gridspec(1, 2, width_ratios=[1, 0.025], wspace=0.03)
axs = outer[0].subgridspec(len(pwide_rvirs), 1, hspace=0.05).subplots(sharex=True, sharey=True, squeeze=False)[:, 0]
cax = fig.add_subplot(outer[1])

ylim = 0.
for ax, rvir in zip(axs, pwide_rvirs):
    phi1, y, p_wide, row = pwide_data(orbit, rvir, tt, ykey, noise=noise, include_binaries=include_binaries)
    if rvir==0.75:
        phi1-=3.
    order = np.argsort(p_wide) #<-- wide component on top
    ax.scatter(phi1[order], y[order], c=p_wide[order], cmap=cocoon_cmap, norm=norm_pc,
               edgecolor='k', lw=0.25, rasterized=True, **point_kw)

    # 3 sigma of the wide component stars (or of everything, if there's no wide component), widest panel wins
    wide = p_wide>0.5
    ysel = y[wide] if wide.sum()>1 else y
    ylim = max(ylim, 3*np.std(ysel))

    ax.text(0.03, 0.93,
            r'Progenitor $R_{\rm vir,0}=%g$ pc, $f_{\rm wide}=%.2f$'%(rvir, row['f_cocoon'][0]),
            transform=ax.transAxes, ha='left', va='top', fontsize=15, zorder=5,
            bbox=dict(facecolor='w', edgecolor='none', boxstyle='round,pad=0.2')) #<-- white box so the text reads over the points
    ax.set_ylabel(ykey_labels.get(ykey, ykey), fontsize=20, labelpad=-8) #<-- default 4 pt; scooted in toward the panel

axs[0].set_ylim(-ylim, ylim) #<-- sharey
axs[0].set_xlim(phi1_lim)    #<-- sharex
axs[-1].set_xlabel(r'$\phi_1~[\degree]$')

cb = fig.colorbar(ScalarMappable(norm=norm_pc, cmap=cocoon_cmap), cax=cax)
cb.set_label(r'$p_{\rm wide}$', fontsize=20)

plt.savefig(plot_path+"pa5_caution_pwide_%s_%s.pdf"%(ykey, case_name), dpi=300, bbox_inches='tight')

# %%
