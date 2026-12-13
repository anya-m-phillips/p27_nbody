#---------------------------------------------------#
#       bold decisions re the naming of             #
#       this notebook                               #
#---------------------------------------------------#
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
from streamframe import StreamFrame
import PETAR_ANALYSIS_FUNCTIONS as paf
import inspect_new_sims as simspect 
import pickle
import gmm
import noise as n
print("done")
# %%
print("preliminary stuff/making table 1")

datapath = '/n/netscratch/conroy_lab/Lab/amphillips/p27_data_dicts/'
table_path = "/n/home02/amphillips/p27_nbody/data/gmm_tables/"
# %%
# hmm opening the tables to see if the parameters are crazy...
#   showing that the variances of the thin/wide components in proper motion are not resolved basically. 
# t = Table.read(repo_path+"/data/gmm_tables/via_noise_binaries.fits", format='fits')
# t['S_c'][:,1]

# %%
#-----------------------------------------------#
#   opening all of the data and checking out    #
#   the observability given distances to all    #
#   the streams, which noise i use, etc.        #
#-----------------------------------------------#
make_plots=False
constrain_widths=False
noise = None #<-- None or 'via' or 'desi'
include_binaries=False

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
sfx = '_primaries' if include_binaries else '' #<-- picks the coords, trim, and catalog products, as in gmm.py

print("running case:", case_name)


grid_info = paf.extended_grid_info(scratch=False) 
lm_colors, hm_colors, simcolors = paf.define_simcolors()
reordered_colors = hm_colors[:-1] + lm_colors[::-1]
cc = reordered_colors[:-1]
ccc = cc[1:]
prog_tab = Table.read(repo_path+'/data/FINAL_ics_nolmc.csv')

# ordering decided here. 
orbits = ['gd1','aau','pa5','jet','c19']

frame_citations = [
    r'\citet{koposovConstrainingMilkyWay2010}',
    r'\citet{shippStellarStreamsDiscovered2018}',
    r'\citet{price-whelanKinematicsPalomar52019}',
    r'\citet{doDECamMAGICSurvey2026}',
    r'\citet{ibataChartingGalacticAcceleration2024}'
]

phi1_lims = [
    (-80, 5),
    (-15,15),
    (-15,15),
    (-20,20),
    (-20,10)
]
orbit_lim_map = {o:l for o, l in zip(orbits, phi1_lims)}

init_displacements = [
    grid_info.gd1_init_displacement, 
    grid_info.aau_init_displacement,
    grid_info.pa5_init_displacement,
    grid_info.jet_init_displacement,
    grid_info.c19_init_displacement]
masses = ['lm','hm']
rvirs = [0.75, 1.5, 3, 6]
copy_options = [0,1,2,3,4]


pericenters_kpc = []
apocenters_kpc = []
present_rs = []
med_distances = []
stream_ages = []


# f_cocoons, cocoon_sigvgsrs, cocoon_sigphi2s, thin_sigvgsrs, thin_sigphi2s = [], [], [], [], []

# fig, ax = plt.subplots()
# figg, axx = plt.subplots()

bins = np.linspace(0, 40, 100)


orbit_titles = ['GD-1', 'AAU','Pal 5','Jet','C-19']
for ii, orbit in enumerate(tqdm(orbits)): #<--- this i can do later i think. 

    pr = prog_tab[prog_tab['name']==orbit] #<-- prog row
    stream_age = pr['age_gyr'][0]

    stream_age = np.round(stream_age+0.1, 2)
    stream_ages.append(stream_age)

    disp = [pr['x'][0], pr['y'][0], pr['z'][0], pr['vx'][0], pr['vy'][0], pr['vz'][0]]
    orbit_obj = paf.integrate_prog_orbit(disp, steps=10000, dt=1*u.Myr)

    peri = orbit_obj.pericenter().to(u.kpc).value
    pericenters_kpc.append(peri)
    apo = orbit_obj.apocenter().to(u.kpc).value
    apocenters_kpc.append(apo)

    x,y,z = disp[:3]
    r = np.sqrt(x**2 + y**2 + z**2)
    present_rs.append(r)

    ##### let's open all of the dictionaries also to get like a median distance. use the most diffuse guy.
    filename = datapath+"%s_%.2f.pickle"%(orbit, 6.00)
    with open(filename, 'rb') as handle:
        data_dict = pickle.load(handle)

    coords_obs = data_dict['coords_obs']
    sc = data_dict['sc_straighter'+sfx]

    distances = coords_obs.distance.to(u.kpc).value

    trim_new = data_dict['trim_new'+sfx]
    unbound = data_dict['unbound']

    nonrem = data_dict['nonrem']
    phot = data_dict['catalog_photometry'+sfx]

    phot_iso = data_dict['phot']

    cut = data_dict['cut_for_catalog_photometry'+sfx]
    matched_flag = data_dict['matched_to_catalog_photometry'+sfx]
    matched_full = np.full(len(cut), fill_value = False)
    matched_full[cut] = matched_flag


    if noise is not None:
        noise_dict = data_dict['noise_catalog_photometry'+sfx]
        noise_dict['v_gsr'] = noise_dict['v_gsr_'+noise] #<-- ie tack on 'via' or 'desi to get the right key here
        rverr = noise_dict['rverr_'+noise] #<-- this is the RV uncertainty. the above is the noise sampled from a gaussian of width rverr_[survey]
        alive = data_dict['alive']
        acceptable_G = data_dict['acceptable_G']
        cf = (u.microarcsecond/u.yr).to(u.mas/u.yr)
        good_pm = noise_dict['pm_err_gaia']*cf < 0.5 #<-- mas/yr. avoid crazy wide-component inflation due to bad gaia pms.

        if noise=='desi':
            N_jarvis = 679 #<-- length of jarvis catalog. 
            particle_IDs = np.arange(0, len(phot['mG']), 1).astype(int)

            
            bright_ordering = np.argsort(phot['mG']) #<-- nans have moved to the end
            ordered_IDs = particle_IDs[bright_ordering]
            used_IDs = ordered_IDs[:N_jarvis]

            top_N_jarvis = np.isin(particle_IDs, used_IDs)

            good_RV = (top_N_jarvis) & (rverr<10.) #km/s       

        else:
            good_RV = rverr<5.0 #km/s #<--- pretty happy with how this mag distribution comes out...


        use = cut & matched_full & good_pm & good_RV #& nonrem
    else:
        use = trim_new & unbound
    med_distances.append(np.median(distances[use]))
    # lw=3
    # ax.hist(distances[use], bins=40,# bins=bins, 
    #         color=ccc[ii], histtype='step', lw=lw,
    #         label=orbit)
    # if orbit=='gd1'
    # x = coords_obs.phi1
    # if orbit=='gd1':
    #     x+=40*u.degree

    # axx.scatter(x[unbound & trim_new], distances[unbound & trim_new], c='0.9', s=5, rasterized=True)
    # axx.scatter(x[use], distances[use], c=ccc[ii], s=20, rasterized=True,
    #             edgecolor='k', lw=0.2)
    # axx.set_xlabel(r'$\phi_1~[\degree]$')
    # axx.set_ylabel(r'Distance [kpc]')
    # axx.set_title(noise)
    # axx.set_ylim(0, 20)

    # fig_cmd, cmd = plt.subplots()
    # cmd.scatter(phot_iso['BP_RP'][unbound & trim_new], phot_iso['mG'][unbound & trim_new], c='0.9', zorder=0,
    #             label='all isochrone photometry', rasterized=True)
    # cmd.scatter(phot_iso['BP_RP'][use], phot_iso['mG'][use], c='0.7', label='matched stars', rasterized=True)
    # cmd.scatter(phot['BP_RP'][use], phot['mG'][use], c=ccc[ii], label='catalog photometry', rasterized=True)
    # cmd.set_xlabel(r'$G_{B_P}-G_{R_P}$')
    # cmd.set_ylabel(r'$G$')
    # cmd.invert_yaxis()
    # cmd.set_title(orbit_titles[ii])
    # # cmd.set_lim(bottom=)
    # if orbit=='gd1':
    #     cmd.legend(loc='lower left')
    # fig_cmd.savefig(repo_path+"/plots/photometry_explainer/%s.pdf"%orbit, dpi=300, bbox_inches='tight')

# figg.savefig(repo_path+"/plots/photometry_explainer/distance_phi1.pdf", dpi=300, bbox_inches='tight')

orbit_titles = np.array(orbit_titles)
med_distances = np.array(med_distances)
stream_ages = np.array(stream_ages)
present_rs = np.array(present_rs)
pericenters_kpc = np.array(pericenters_kpc)
apocenters_kpc = np.array(apocenters_kpc)
### roughly ~amount of the way through orbit
orbital_phases = (present_rs - pericenters_kpc) / (apocenters_kpc - pericenters_kpc)
orbits = np.array(orbits)

eccentricities = (apocenters_kpc - pericenters_kpc) / (apocenters_kpc + pericenters_kpc)



t = Table()
t[r'Orbit'] = orbit_titles
t[r'$t_{\rm age}$'] = np.round(stream_ages,2)
t[r'$D_{\rm med}$'] = np.round(med_distances,2)
t[r'$r_{\rm peri}$'] = np.round(pericenters_kpc,2)
t['Orbital phase'] = np.round(orbital_phases, 2)
t[r'Reference for stream frame'] = frame_citations

t.write("table1", format='ascii.latex', overwrite=True)

print("done making table 1")
# %%
#------------------------------------------------#
# !!!!!! THE MAIN RESULT PLOT W MANY PANELS      #
#------------------------------------------------#
print("making the main result figure")
#----------------------------------#
#   in case i want density on the  #
#   x-axis                         #
#----------------------------------#
def rho_rho0(Mfrac, Rfrac):
    return Mfrac * Rfrac**(-3)

radius_fracs = np.array([1., 2., 4., 8.])
mass_fracs = np.array([1.,1.,1.,1.])
density_fracs = rho_rho0(mass_fracs, radius_fracs)

print(density_fracs)

### toggle: True -> x-axis is rho_prog/rho_0 (relative to the densest grid sim, Rvir0=0.75 pc, Mfrac=1)
### False -> x-axis is Rvir0 [pc]
x_is_density = True
### toggle which version of the figure to make:
### 'orbits' -> every orbit in the main grid, system CMs only (no binary orbits, no supplemental sims); only the orbits legend
### 'gd1'    -> the GD-1 orbit only, CMs + with binary orbits, plus the supplemental GD-1 sims; no orbits legend
order_by = 'orbphase' # 'orbphase' or 'peri'
summary_version = 'gd1' #'orbits' or 'gd1



assert summary_version in ['orbits', 'gd1'], summary_version
varied_orbits = summary_version == 'orbits'
supp_mass_fracs = {'gd1_2xbinaries':1., 'gd1_2xN':2., 'gd1_2xN_dense':2.} # radius fracs come from Rvir0/0.75 (2, 4, 4)
def x_axis_values(rvir0, mfrac=1.):
    """what goes on the x-axis for a sim with initial radius rvir0 [pc] and mass fraction mfrac."""
    if x_is_density:
        return rho_rho0(mfrac, np.asarray(rvir0, dtype=float)/0.75)
    return np.asarray(rvir0, dtype=float)


if summary_version=='orbits':
    width_used = "physical" # "angle" or "physical"
if summary_version=='gd1':
    width_used='angle'

### getting jarvis values to paste on:
jarvis_svgsr_ts = 2.49
jarvis_svgsr_ts_err = 0.28
jarvis_sphi2_ts = 0.23
jarvis_sphi2_ts_err = 0.01

jarvis_svgsr_c = 6.13
jarvis_svgsr_c_err = 0.75
jarvis_sphi2_c = 2.18
jarvis_sphi2_c_err = 0.17

jarvis_fcocoon = 0.3 #<-- really it's more like 0.33 once you subtract the background but whatever. 
jarvis_fcocoon_err = 0.02 

caseI = 'noiseless_CoM'
caseII = 'noiseless_binaries'


tt = Table.read(table_path+caseI+".fits", format="fits")
okay_mean = np.abs(tt['M_c']) < 0.5*np.asarray(tt['S_c'])
# rvir_cut = tt['Rvir0']<6.



tt2 = Table.read(table_path+caseII+".fits", format='fits')
okay_mean2 = np.abs(tt2['M_c']) < 0.5*np.asarray(tt2['S_c'])




if order_by=='peri':
    reordered = np.argsort(pericenters_kpc)
if order_by=='orbphase':
    reordered = np.argsort(orbital_phases)

ccc = cc[1:]
nrows = 2 if varied_orbits else 3 #<-- the one-component fit row is only in the 'gd1' version
fig, axs = plt.subplots(nrows,3,figsize=[21,7*nrows])


# (jarvis comparison moved to the sigma-vs-sigma figure below; commented out here)
# axs[0,0].axhspan(jarvis_fcocoon-jarvis_fcocoon_err, jarvis_fcocoon+jarvis_fcocoon_err,
#                  color='k', alpha=0.1)
# axs[0,1].axhspan(jarvis_sphi2_c-jarvis_sphi2_c_err, jarvis_sphi2_c+jarvis_sphi2_c_err,
#                  color='k', alpha=0.1)
# axs[1,1].axhspan(jarvis_sphi2_ts-jarvis_sphi2_ts_err, jarvis_sphi2_ts+jarvis_sphi2_ts_err,
#                  color='k', alpha=0.1)
# axs[0,2].axhspan(jarvis_svgsr_c-jarvis_svgsr_c_err, jarvis_svgsr_c+jarvis_svgsr_c_err,
#                  color='k', alpha=0.1, label = "Values from Jarvis+26")
# axs[1,2].axhspan(jarvis_svgsr_ts-jarvis_svgsr_ts_err, jarvis_svgsr_ts+jarvis_svgsr_ts_err,
#                  color='k', alpha=0.1)

### this model (gmm.py --jarvis-data True) fit to the Jarvis+26 data itself, with their errors.
### (the table and style are still defined because the sigma-vs-sigma figure below uses them.)
t_jarvis_fit = Table.read(table_path+"jarvis26.fits", format="fits")[0]
jarvis_fit_style = dict(color='k', ls='--', lw=2, zorder=1)
# axs[0,0].axhline(t_jarvis_fit['f_cocoon'], **jarvis_fit_style)
# axs[0,1].axhline(t_jarvis_fit['S_c'][0], **jarvis_fit_style)
# axs[0,2].axhline(t_jarvis_fit['S_c'][-1], label="This model fit to Jarvis+26 data", **jarvis_fit_style)
# axs[1,1].axhline(t_jarvis_fit['S_ts'][0], **jarvis_fit_style)
# axs[1,2].axhline(t_jarvis_fit['S_ts'][-1], **jarvis_fit_style)

plt.subplots_adjust(wspace=0.2, hspace=0.2)
### "with binary orbits" curves ('gd1' version): open markers. white face (not 'none') so the dotted line doesn't show through.
open_marker = dict(markerfacecolor='w', markeredgewidth=2)
for ii, orbit in enumerate(tqdm(orbits[reordered])):
    # if orbit=='pa5':
    #     continue
    if width_used=="angle": 
        width_factor = 1.0
    if width_used=="physical":
        width_factor = u.degree.to(u.radian) * med_distances[ii]

    if order_by=='peri':
        label_tag = r"; $r_{\rm peri}=%.1f~\rm kpc$"%pericenters_kpc[reordered][ii]
    if order_by=='orbphase':
        label_tag = r"; orbital phase = %.2f"%orbital_phases[reordered][ii]

    
    if not varied_orbits and orbit != 'gd1':
        continue #<-- skipping inside the loop so gd1 keeps its colour (ccc[ii])
    orbsel = tt['orbit'] == orbit
    orbsel2 = tt2['orbit'] == orbit

    selection=orbsel #& np.logical_and.reduce(okay_mean.T) #& rvir_cut
    selection2 = orbsel2 #& np.logical_and.reduce(okay_mean2.T)


    f_cocoons_this_orbit = tt['f_cocoon'][selection]
    f_cocoons_this_orbit2 = tt2['f_cocoon'][selection2]
    
    x = x_axis_values(tt['Rvir0'][selection])
    x2 = x_axis_values(tt2['Rvir0'][selection2])
    axs[0,0].plot(x, 
                f_cocoons_this_orbit, 
                # label = orbit+r'; $\varphi_{\rm orb} =%.2f$'%orbital_phases[reordered][ii],
                # label = orbit+r'; $e=%.2f$'%eccentricities[reordered][ii],
                label=None if varied_orbits else 'Main grid/CM', # 'gd1' version: collected into the one legend below
                marker='o', ls='-' if orbit!='pa5' else '--', color=ccc[ii], markersize=10, zorder=0)

    if not varied_orbits:
        axs[0,0].plot(x2,
                    f_cocoons_this_orbit2,
                    # label=orbit+r"; $r_{\rm peri}=%.1f~\rm kpc$"%pericenters_kpc[reordered][ii],
                    # label = orbit+r'; $\varphi_{\rm orb} =%.2f$'%orbital_phases[reordered][ii],
                    # label = orbit+r'; $e=%.2f$'%eccentricities[reordered][ii],
                    label='Main grid/binaries',
                    marker='o', color=ccc[ii], markersize=10,
                    ls=':', zorder=0, **open_marker)


    ### wide component ! ! !
    phi2_dispersions_this_orbit = tt['S_c'][:,0][selection]*width_factor #<-- TODO: translate back to angle from distance. 
    phi2_dispersions_this_orbit2 = tt2['S_c'][:,0][selection2]*width_factor

    vgsr_dispersions_this_orbit = tt['S_c'][:,-1][selection]
    vgsr_dispersions_this_orbit2 = tt2['S_c'][:,-1][selection2]

    axs[0,1].plot(x, phi2_dispersions_this_orbit, marker='o', color=ccc[ii], markersize=10, ls='-' if orbit!='pa5' else '--', zorder=0)
    axs[0,2].plot(x, vgsr_dispersions_this_orbit, marker='o', color=ccc[ii], markersize=10, ls='-' if orbit!='pa5' else '--', zorder=0)

    if not varied_orbits:
        axs[0,1].plot(x2, phi2_dispersions_this_orbit2, marker='o', color=ccc[ii], markersize=10, ls=':', zorder=0, **open_marker)
        axs[0,2].plot(x2, vgsr_dispersions_this_orbit2, marker='o', color=ccc[ii], markersize=10, ls=':', zorder=0, **open_marker)
    # axs[0,2].set_yscale('log')

    ### thin component ! ! !
    phi2_dispersions_this_orbit = tt['S_ts'][:,0][selection]*width_factor #<-- TODO: translate back to angle from distance. 
    vgsr_dispersions_this_orbit = tt['S_ts'][:,-1][selection]

    phi2_dispersions_this_orbit2 = tt2['S_ts'][:,0][selection2]*width_factor #<-- TODO: translate back to angle from distance. 
    vgsr_dispersions_this_orbit2 = tt2['S_ts'][:,-1][selection2]

    axs[1,1].plot(x, phi2_dispersions_this_orbit, marker='o', color=ccc[ii], markersize=10, ls='-' if orbit!='pa5' else '--', zorder=0,
                                  label=orbit_titles[reordered][ii]+label_tag
                 )
    axs[1,2].plot(x, vgsr_dispersions_this_orbit, marker='o', color=ccc[ii], markersize=10, ls='-' if orbit!='pa5' else '--', zorder=0)


    # axs[1,1].plot(x2, phi2_dispersions_this_orbit2, marker='o', color='k', markersize=10, ls='-')
    # axs[1,2].plot(x2, vgsr_dispersions_this_orbit2, marker='o', color='k', markersize=10, ls='-')
    if not varied_orbits:
        axs[1,1].plot(x2, phi2_dispersions_this_orbit2, marker='o', color=ccc[ii], markersize=10, ls=':', zorder=0, **open_marker)
        axs[1,2].plot(x2, vgsr_dispersions_this_orbit2, marker='o', color=ccc[ii], markersize=10, ls=':', zorder=0, **open_marker)

    ### one-component fit ! ! !
    if not varied_orbits:
        axs[2,1].plot(x, tt['S_1comp'][:,0][selection], marker='o', color=ccc[ii], markersize=10, ls='-' if orbit!='pa5' else '--', zorder=0)
        axs[2,2].plot(x, tt['S_1comp'][:,-1][selection], marker='o', color=ccc[ii], markersize=10, ls='-' if orbit!='pa5' else '--', zorder=0)
        axs[2,1].plot(x2, tt2['S_1comp'][:,0][selection2], marker='o', color=ccc[ii], markersize=10, ls=':', zorder=0, **open_marker)
        axs[2,2].plot(x2, tt2['S_1comp'][:,-1][selection2], marker='o', color=ccc[ii], markersize=10, ls=':', zorder=0, **open_marker)
        # axs[2,1].plot(x, tt['S_ts'][:,0][selection], marker='o', color=ccc[ii], markersize=10, ls='--')
        # axs[2,2].plot(x, tt['S_ts'][:,-1][selection], marker='o', color=ccc[ii], markersize=10, ls='--')


legend_kwargs = dict(loc='center', bbox_to_anchor=[-0.75, 0.5]) #<-- same spot for both versions
if varied_orbits:
    axs[1,1].legend(**legend_kwargs)#,
                    # title='Main simulation grid')
# (the 'gd1' version's legend is made after the supplemental sims are added, below)


axs[0,0].set_ylabel(r'$f_{\rm wide}$')
x_label = r'$\rho_{\rm prog}/\rho_0$' if x_is_density else r'$R_{\rm vir, 0}~[\rm pc]$'
axs[0,0].set_xlabel(x_label)
# axs[0,0].set_ylim(0.0, 0.2)


if width_used=="angle":
    axs[0,1].set_ylabel(r'$\sigma_{\phi_2, \rm wide}~[\degree]$')
    axs[1,1].set_ylabel(r'$\sigma_{\phi_2, \rm thin}~[\degree]$')
if width_used=="physical":
    axs[0,1].set_ylabel(r'$\sigma_{\phi_2, \rm wide}\times D_{\rm med} ~[\rm kpc]$')
    axs[1,1].set_ylabel(r'$\sigma_{\phi_2, \rm thin}\times D_{\rm med} ~[\rm kpc]$')


axs[0,2].set_ylabel(r'$\sigma_{v_{\rm GSR, wide}}~[\rm km~s^{-1}]$')
axs[1,2].set_ylabel(r'$\sigma_{v_{\rm GSR, thin}}~[\rm km~s^{-1}]$')

if not varied_orbits:
    if width_used=="angle":
        axs[2,1].set_ylabel(r'$\sigma_{\phi_2, \rm 1~comp}~[\degree]$')
    if width_used=="physical":
        axs[2,1].set_ylabel(r'$\sigma_{\phi_2, \rm 1~comp}\times D_{\rm med}~[\rm kpc]$')
    
    axs[2,2].set_ylabel(r'$\sigma_{v_{\rm GSR, 1~comp}}~[\rm km~s^{-1}]$')

for ax in axs.flatten():
    if x_is_density:
        ax.set_xscale('log')
        ax.set_xticks(density_fracs)
        ax.set_xticklabels(['1']+[r'$2^{%d}$'%round(np.log2(d)) for d in density_fracs[1:]])
        ax.invert_xaxis() # densest (rho/rho_0 = 1) on the left, as the smallest Rvir0 is
    else:
        ax.set_xticks([.75, 1.5, 3., 6.])
    ax.minorticks_off() #<-- after set_xscale, which turns the log minor ticks back on


axs[1,0].remove()
if not varied_orbits:
    axs[2,0].remove()


# axs[1,1].set_ylim(0, 0.2)
# axs[1,2].set_ylim(0, 0.5)

#   ADD A DATA POINT FOR THE FIT WITH DESI-LIKE NOISE AND DOWN-SAMPLING
files = [
    'desi_noise_binaries.fits',
    'desi_noise_CoM.fits',
    'via_noise_binaries.fits',
    'via_noise_CoM.fits'
]
markers = ['o', 'o', 'v', 'v']
labels=[
    'DESI/binaries',
    'DESI/CM',
    'Via/binaries',
    'Via/CM'
]

### different noise protocols (commented out: mock-observed points now live in the sigma-vs-sigma figure below)
# for ii, f in enumerate(files):
#     t_obs = Table.read(table_path+f, format='fits')
#     row = t_obs[(t_obs['Rvir0']==0.75) & (t_obs['orbit']=='gd1')] # only making one comparison.
#
#     axs[0,0].scatter(row['Rvir0'], row['f_cocoon'],
#                 label=labels[ii],
#                 marker=markers[ii], color='none' if 'binaries' in labels[ii] else 'k',
#                 edgecolor='k' if 'binaries' in labels[ii] else 'w',
#                 lw=1.5, s=200)
#     axs[0,1].scatter(row['Rvir0'], row['S_c'][:,0], marker=markers[ii], color='none' if 'binaries' in labels[ii] else 'k',
#                             edgecolor='k' if 'binaries' in labels[ii] else 'w',
#                             lw=1., s=200)
#     axs[0,2].scatter(row['Rvir0'], row['S_c'][:,-1], marker=markers[ii], color='none' if 'binaries' in labels[ii] else 'k',
#                             edgecolor='k' if 'binaries' in labels[ii] else 'w',
#                             lw=1., s=200)
#     axs[1,1].scatter(row['Rvir0'], row['S_ts'][:,0], marker=markers[ii], color='none' if 'binaries' in labels[ii] else 'k',
#                              edgecolor='k' if 'binaries' in labels[ii] else 'w',
#                              lw=1., s=200)
#     axs[1,2].scatter(row['Rvir0'], row['S_ts'][:,-1], marker=markers[ii], color='none' if 'binaries' in labels[ii] else 'k',
#                             edgecolor='k' if 'binaries' in labels[ii] else 'w',
#                             lw=1., s=200)
# axs[0,0].legend(loc='lower left', bbox_to_anchor=[0.0,-1.25], fontsize=20,
#                 title='Varied noise protocols')


#   ADD THE SUPPLEMENTAL GD-1 SIMS (noiseless; gmm.py --supplemental True). gd1 colour,
#   filled = CMs, open = with binary orbits, same as the observed points above. ('gd1' version only)
gd1_color = ccc[list(orbits[reordered]).index('gd1')]
supp_markers = {'gd1_2xbinaries':'*', 'gd1_2xN_dense':'D'}
supp_labels = {'gd1_2xbinaries':r'$2\times f_{\rm bin}$', 'gd1_2xN_dense':r'$2\times N$'}
supp_sizes = {'gd1_2xbinaries':450, 'gd1_2xN_dense':200}
if not varied_orbits:
    for case in [caseI, caseII]:
        t_supp = Table.read(table_path+case+"_supplemental.fits", format='fits')
        is_bin = 'binaries' in case
        label_addon = '/binaries' if is_bin else '/CM'
        for row in t_supp:
            sim = row['sim']
            print(sim)
            if sim=='gd1_2xN':
                continue #<--- skipping until i make the denser version of this.
            style = dict(marker=supp_markers[sim], s=supp_sizes[sim], lw=2 if is_bin else 1, zorder=5,
                         color='none' if is_bin else gd1_color, edgecolor=gd1_color if is_bin else 'k')
            xs = x_axis_values(row['Rvir0'], supp_mass_fracs[sim])
            axs[0,0].scatter(xs, row['f_cocoon'], label=supp_labels[sim]+label_addon,   **style)
            axs[0,1].scatter(xs, row['S_c'][0], **style)
            axs[0,2].scatter(xs, row['S_c'][-1], **style)
            axs[1,1].scatter(xs, row['S_ts'][0], **style)
            axs[1,2].scatter(xs, row['S_ts'][-1], **style)
            axs[2,1].scatter(xs, row['S_1comp'][0], **style)
            axs[2,2].scatter(xs, row['S_1comp'][-1], **style)

    # axs[0,1].legend(loc='lower right', bbox_to_anchor=[2.2, 1.],
    #                 title='Supplemental simulations', ncol=2)
    ### one legend for everything: left column = CMs, right column = with binary orbits
    ### (ncol fills column by column, so all the /CM entries go first). main grid at the top of each.
    handles, leg_labels = axs[0,0].get_legend_handles_labels()
    leg_order = sorted(range(len(leg_labels)),
                       key=lambda k: (leg_labels[k].endswith('/binaries'), not leg_labels[k].startswith('Main grid')))
    ### two columns don't fit from legend_kwargs' left edge, so pin the right edge just clear of axs[1,1]'s ylabel instead (same top)
    axs[1,1].legend([handles[k] for k in leg_order], [leg_labels[k] for k in leg_order],
                    ncol=2, columnspacing=1.0, loc='center', bbox_to_anchor=[-0.8, -0.1])
for ax in axs.flatten():
    if ax in fig.axes: #<-- skips the removed panels
        ax.set_ylim(bottom=0)
    ax.set_xlabel(x_label)

plt.savefig("plots/summary_cocoon_ts_properties"+("_density" if x_is_density else "")+("" if varied_orbits else "_gd1only")+".pdf",
            dpi=300, bbox_inches='tight')

print("boom saved")

# %%
#-------------------------------------------------------#
# DISPERSION VS WIDTH FOR THIN AND WIDE COMPONENTS, INCLUDING MOCK OBSERVATIONS
from matplotlib.patches import Rectangle

show_jarvis_model_fit = False #<-- True: draw this model's fit to the Jarvis+26 data (dashed line in the f_wide panel, x markers in the sigma panels)
### noiseless fits with binary orbits (tt2 = caseII, + its supplemental sims) as open markers, dotted lines, per component:
show_noiseless_binaries_wide = True  #<-- f_wide panel and the wide-component panel
show_noiseless_binaries_thin = False #<-- the thin-component panel (grid + supplemental circles/stars/diamonds)
show_single_component_binaries = True #<-- the GD-1 single-component with-binaries squares on the thin panel (needs show_gd1_single_component)
show_noisy_examples = False #<-- True: draw the mock-observed (survey-noise) GD-1 rvir0 = 0.75 pc points from `files` below
show_rvir_size_key = False #<-- True: add the marker-size key (R_vir,0 = 0.75 ... 6 pc) to the legend
show_gd1_single_component = True #<-- True: add the GD-1 noiseless single-component fits (S_1comp) to the rightmost (thin) panel, as squares
show_supplemental = False #<-- True: draw the supplemental GD-1 sims (2x f_bin, 2x N) in the two sigma panels

# jarvis+26 published values: labelled on the plot, not in the legend. f_cocoon label sits inside the grey bar;
#   the sigma boxes get arrows to a corner (cocoon: from above-left, thin: from above-right). offsets in points, hand-tuned.
jarvis_label_fontsize = 19
jarvis_annot = {'S_c':  dict(text=r'Jarvis+26 $\sigma_{\rm cocoon}$',      corner=(-1, +1), xytext=(-45, 45)),
                'S_ts': dict(text=r'Jarvis+26 $\sigma_{\rm thin~stream}$', corner=(+1, 0), xytext=(90, 45))}
thin_panel_ymax = 3.5 #<-- km/s; room for the thin-stream label above the box

# open markers for the with-binaries points: white face (not 'none') so the dotted line doesn't show through
open_scatter = lambda c: dict(facecolor='w', edgecolor=c, lw=2)

def size_from_rvir(r):
    return 60*(np.asarray(r, dtype=float)/0.75)**0.7 # 60 -> ~250 pt^2 from 0.75 -> 6 pc

files = [
    'desi_noise_binaries.fits',
    'desi_noise_CoM.fits',
    # 'via_noise_binaries.fits',
    # 'via_noise_CoM.fits'
]
markers = ['o', 'o', 'v', 'v']
labels=[
    'DESI/binaries',
    'DESI/CM',
    # 'Via/binaries',
    # 'Via/CM'
]

# (table column, panel title, jarvis published (x, xerr, y, yerr))
components = [
    ('S_c',  'wide component', (jarvis_sphi2_c,  jarvis_sphi2_c_err,  jarvis_svgsr_c,  jarvis_svgsr_c_err)),
    ('S_ts', 'thin component',(jarvis_sphi2_ts, jarvis_sphi2_ts_err, jarvis_svgsr_ts, jarvis_svgsr_ts_err)),
]
fig, axs_ss = plt.subplots(1, 3, figsize=[24,7])
plt.subplots_adjust(wspace=0.25)

# left panel: f_wide vs rvir0, GD-1 only (CMs), plus the mock-observed points
axf = axs_ss[0]
axf.axhspan(jarvis_fcocoon-jarvis_fcocoon_err, jarvis_fcocoon+jarvis_fcocoon_err, color='k', alpha=0.1)
axf.text(0.95, jarvis_fcocoon-jarvis_fcocoon_err*0.9, r'Jarvis+26 $f_{\rm cocoon}$', transform=axf.get_yaxis_transform(), #<-- x in axes fraction, y in data
         ha='right', va='bottom', fontsize=jarvis_label_fontsize)
if show_jarvis_model_fit:
    axf.axhline(t_jarvis_fit['f_cocoon'], **jarvis_fit_style)
sel = (tt['orbit'] == 'gd1')
order = np.argsort(tt['Rvir0'][sel])
rr = np.asarray(tt['Rvir0'][sel])[order]
ff = np.asarray(tt['f_cocoon'][sel])[order]
axf.plot(x_axis_values(rr), ff, color=gd1_color, zorder=1)
axf.scatter(x_axis_values(rr), ff, s=size_from_rvir(rr), marker='o', color=gd1_color, zorder=2)
if show_noiseless_binaries_wide:
    sel2 = (tt2['orbit'] == 'gd1')
    order2 = np.argsort(tt2['Rvir0'][sel2])
    rr2 = np.asarray(tt2['Rvir0'][sel2])[order2]
    ff2 = np.asarray(tt2['f_cocoon'][sel2])[order2]
    axf.plot(x_axis_values(rr2), ff2, color=gd1_color, ls=':', zorder=1)
    axf.scatter(x_axis_values(rr2), ff2, s=size_from_rvir(rr2), marker='o', zorder=2, **open_scatter(gd1_color))
for ii, f in enumerate(files if show_noisy_examples else []):
    t_obs = Table.read(table_path+f, format='fits')
    row = t_obs[(t_obs['Rvir0']==0.75) & (t_obs['orbit']=='gd1')]
    axf.scatter(x_axis_values(row['Rvir0']), row['f_cocoon'], marker=markers[ii],
                color='none' if 'binaries' in labels[ii] else 'k',
                edgecolor='k' if 'binaries' in labels[ii] else 'w', lw=1.5,
                s=size_from_rvir(row['Rvir0']) * 3, zorder=4)
axf.set_xlabel(x_label) #<-- same x-axis as the summary figure (follows x_is_density)
axf.set_ylabel(r'$f_{\rm wide}$')
if x_is_density:
    axf.set_xscale('log')
    axf.set_xticks(density_fracs)
    axf.set_xticklabels(['1']+[r'$2^{%d}$'%round(np.log2(d)) for d in density_fracs[1:]])
    axf.invert_xaxis() # densest (rho/rho_0 = 1) on the left, as the smallest Rvir0 is
else:
    axf.set_xticks([.75, 1.5, 3., 6.])
axf.minorticks_off() #<-- after set_xscale, which turns the log minor ticks back on
axf.set_ylim(bottom=0)
# axf.set_title('GD-1')

jarvis_texts = {} #<-- per axes, for keep_text_in_axes at the end
for ax, (scol, ctitle, (jx, jxe, jy, jye)) in zip(axs_ss[1:], components):
    # jarvis+26 published confidence region, labelled with an arrow to one of its corners
    ax.add_patch(Rectangle((jx-jxe, jy-jye), 2*jxe, 2*jye,
                           color='k', alpha=0.1, lw=0, zorder=0))
    cx, cy = jarvis_annot[scol]['corner']
    jarvis_texts[ax] = [ax.annotate(jarvis_annot[scol]['text'], xy=(jx + cx*jxe, jy + cy*jye),
                                    xytext=jarvis_annot[scol]['xytext'], textcoords='offset points',
                                    ha='center', va='center', fontsize=jarvis_label_fontsize,
                                    arrowprops=dict(arrowstyle='->', color='k', lw=1.5, shrinkB=2))]
    # this model fit to the jarvis data
    if show_jarvis_model_fit:
        ax.plot(t_jarvis_fit[scol][0], t_jarvis_fit[scol][-1], marker='x', ls='--', color='k', markersize=10,
                   lw=1 , zorder=6, label='This model fit to Jarvis+26 data')
    show_bin = show_noiseless_binaries_wide if scol == 'S_c' else show_noiseless_binaries_thin

    # main grid: CMs, joined in order of rvir0
    for ii, orbit in enumerate(orbits[reordered]):
        sel = (tt['orbit'] == orbit)
        order = np.argsort(tt['Rvir0'][sel])
        xx = np.asarray(tt[scol][sel][:,0])[order]
        yy = np.asarray(tt[scol][sel][:,-1])[order]
        rr = np.asarray(tt['Rvir0'][sel])[order]
        ax.plot(xx, yy, color=ccc[ii], ls='-', zorder=1)
        ax.scatter(xx, yy, s=size_from_rvir(rr), marker='o', color=ccc[ii], zorder=2)
        ax.plot([None], [None], color=ccc[ii], marker='o', markersize=8,
                label=orbit_titles[reordered][ii])#+r"; $r_{\rm peri}=%.1f~\rm kpc$"%pericenters_kpc[reordered][ii])

        # main grid with binary orbits: open circles, dotted
        if show_bin:
            sel2 = (tt2['orbit'] == orbit)
            order2 = np.argsort(tt2['Rvir0'][sel2])
            xx2 = np.asarray(tt2[scol][sel2][:,0])[order2]
            yy2 = np.asarray(tt2[scol][sel2][:,-1])[order2]
            rr2 = np.asarray(tt2['Rvir0'][sel2])[order2]
            ax.plot(xx2, yy2, color=ccc[ii], ls=':', zorder=1)
            ax.scatter(xx2, yy2, s=size_from_rvir(rr2), marker='o', zorder=2, **open_scatter(ccc[ii]))
    if show_bin: # one legend entry for the open style
        ax.scatter([None], [None], s=size_from_rvir(1.5), marker='o', label='Main grid/binaries', **open_scatter('grey'))

    # survey-noise points, GD-1 rvir0 = 0.75 only
    for ii, f in enumerate(files if show_noisy_examples else []):
        t_obs = Table.read(table_path+f, format='fits')
        row = t_obs[(t_obs['Rvir0']==0.75) & (t_obs['orbit']=='gd1')]
        is_bin = 'binaries' in labels[ii]
        ax.scatter(row[scol][:,0], row[scol][:,-1], marker=markers[ii],
                   s=size_from_rvir(row['Rvir0']) * 3,
                   color='none' if is_bin else 'k', edgecolor='k' if is_bin else 'w',
                   lw=1.5, zorder=4, label=labels[ii])

    # supplemental GD-1 sims
    supp_cases = ([caseI, caseII] if show_bin else [caseI]) if show_supplemental else []
    for case in supp_cases:
        t_supp = Table.read(table_path+case+"_supplemental.fits", format='fits')
        is_bin = 'binaries' in case
        for row in t_supp:
            sim = row['sim']
            if sim == 'gd1_2xN':
                continue
            supp_style = open_scatter(gd1_color) if is_bin else dict(color=gd1_color, edgecolor='k', lw=1)
            ax.scatter(row[scol][0], row[scol][-1], marker=supp_markers[sim],
                       s=size_from_rvir(1.5) * (450/200), zorder=5, # same size as the 2xbinaries markers for every supplemental sim
                       label=supp_labels[sim]+('/binaries' if is_bin else '/CM'), **supp_style)

    # marker-size key
    for r in ([0.75, 1.5, 3., 6.] if show_rvir_size_key else []):
        ax.scatter([None], [None], s=size_from_rvir(r), color='grey', label=r'$R_{\rm vir,0}=%g$ pc'%r)

    short = 'wide' if scol == 'S_c' else 'thin'
    ax.set_xlabel(r'$\sigma_{\phi_2, \rm %s}~[\degree]$'%short)
    ax.set_ylabel(r'$\sigma_{v_{\rm GSR}, \rm %s}~[\rm km~s^{-1}]$'%short)
    # ax.set_title(ctitle)
    ax.text(0.05, 0.95, ctitle, ha='left', va='top', transform=ax.transAxes)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)

### GD-1 noiseless single-component fits (S_1comp), on the thin-component (rightmost) panel.
###   squares in the GD-1 colour, dashed; with binary orbits open squares, dotted (if show_single_component_binaries)
###   labelled by arrows to the rvir0 = 1.5 pc point, not in the legend. offsets in points, hand-tuned
###   (CMs: text above-left of the point; with binary orbits: below-right):
single_comp_annot = {False: dict(text='binary CMs',         xytext=(100, 70)),
                     True:  dict(text='with binary\norbits', xytext=(85, -50))}
single_comp_fontsize = 19 #<-- default (vedant.mplstyle) is 22
single_comp_heading_pos = (0.63, 0.38) #<-- axes fraction, bottom-right corner of "GD-1 single component fits"

def keep_text_in_axes(ax, annots, pad_pt=4):
    '''shift annotations' text (not their arrow targets) back inside ax if it sticks out past an edge.
       call after all the plotting and axis limits are set. offsets are in points (textcoords='offset points').'''
    from matplotlib.text import Text
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ab = ax.get_window_extent(renderer)
    pad = pad_pt * fig.dpi / 72. #<-- points -> pixels
    for an in annots:
        tb = Text.get_window_extent(an, renderer) #<-- the text alone (Annotation's own includes the arrow)
        dx = max(ab.x0 + pad - tb.x0, 0) + min(ab.x1 - pad - tb.x1, 0)
        dy = max(ab.y0 + pad - tb.y0, 0) + min(ab.y1 - pad - tb.y1, 0)
        if dx or dy:
            x0, y0 = an.xyann
            if an.anncoords == 'data': #<-- text placed in data coords: shift in display space, convert back
                px, py = ax.transData.transform((x0, y0))
                an.xyann = tuple(ax.transData.inverted().transform((px + dx, py + dy)))
            else: #<-- 'offset points'
                an.xyann = (x0 + dx*72./fig.dpi, y0 + dy*72./fig.dpi)

single_comp_texts = []
if show_gd1_single_component:
    ax1c = axs_ss[2]
    for tab, is_bin in ([(tt, False), (tt2, True)] if show_single_component_binaries else [(tt, False)]):
        sel1 = (tab['orbit'] == 'gd1')
        order1 = np.argsort(tab['Rvir0'][sel1])
        xx1 = np.asarray(tab['S_1comp'][sel1][:,0])[order1]
        yy1 = np.asarray(tab['S_1comp'][sel1][:,-1])[order1]
        rr1 = np.asarray(tab['Rvir0'][sel1])[order1]
        style1 = open_scatter(gd1_color) if is_bin else dict(color=gd1_color, edgecolor='k', lw=.5)
        ax1c.plot(xx1, yy1, color=gd1_color, ls=':' if is_bin else '--', zorder=1)
        ax1c.scatter(xx1, yy1, s=size_from_rvir(rr1), marker='s', zorder=3, **style1)
        i15 = np.flatnonzero(rr1 == 1.5)[0] #<-- the rvir0 = 1.5 pc point (index 1 after sorting)
        an = ax1c.annotate(single_comp_annot[is_bin]['text'], xy=(xx1[i15], yy1[i15]),
                           xytext=single_comp_annot[is_bin]['xytext'], textcoords='offset points',
                           color=gd1_color, ha='center', va='center', multialignment='center',
                           fontsize=single_comp_fontsize,
                           arrowprops=dict(arrowstyle='->', color=gd1_color, lw=1.5, shrinkB=6))
        single_comp_texts.append(an)
    # one heading for both single-component curves, bottom right of the panel
    ax1c.text(*single_comp_heading_pos, 'GD-1 single\ncomponent fits', transform=ax1c.transAxes,
              color=gd1_color, ha='right', va='bottom', multialignment='center', fontsize=single_comp_fontsize)

    ax1c.set_xlim(0, 0.55)
axs_ss[2].set_ylim(0, thin_panel_ymax)
axs_ss[1].set_ylim(top=10)

### wide panel: label the two clusters of grid points (CMs low in v_gsr, with binary orbits high).
###   text position and arrow target both in data coords, hand-tuned
wide_cluster_annot = [dict(text='binary CMs',         xy=(1.2, 2.2), xytext=(1.7, 1.2)),
                      dict(text='with binary orbits', xy=(0.8, 5.6), xytext=(1.35, 4.4))]
for wa in (wide_cluster_annot if show_noiseless_binaries_wide else wide_cluster_annot[:1]):
    jarvis_texts[axs_ss[1]].append(
        axs_ss[1].annotate(wa['text'], xy=wa['xy'], xytext=wa['xytext'], textcoords='data',
                           ha='center', va='center', fontsize=single_comp_fontsize,
                           arrowprops=dict(arrowstyle='->', color='k', lw=1.5, shrinkB=4)))

# axs_ss[2].legend(loc='upper left', bbox_to_anchor=[1.02, 1], fontsize=11)
jarvis_texts[axs_ss[2]] = jarvis_texts[axs_ss[2]] + single_comp_texts
for ax, texts in jarvis_texts.items():
    keep_text_in_axes(ax, texts) #<-- after every limit is final

show_rvir_size_key=True
rvir_key_y=0.9
ax = axs_ss[0]
ax.set_ylim(top=0.39)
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


# plt.savefig("plots/jarvis_comparison_with_singlecomp_fits.pdf", dpi=300, bbox_inches='tight')
plt.savefig("plots/jarvis_comparison.pdf", dpi=300, bbox_inches='tight')

# %%
# (the single-component figure with the Jarvis+26 thin-stream box, plots/jarvis_comparison_single_component.pdf,
#   moved to single_component_comparisons_mockobs.py on 15 Nov, next to the repeat-RV experiment it plots.)
# %%
#### helpers: rebuild exactly what gmm.py fit, for any case, and evaluate a
#   saved mixture model on it. used by the v_gsr histogram, the demo panels and figure 1 below.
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
    noise_dict['v_gsr'] = noise_dict['v_gsr_'+noise] #<-- ie tack on 'via' or 'desi to get the right key here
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


def demo_data(orbit, rvir, tt, noise=None, include_binaries=False, return_mask=False):
    '''
    rebuild the data vector for one simulation exactly as gmm.py does, and
    evaluate the saved mixture model on it.

    returns phi1, ydict, p_cocoon, row -- phi1 and every ydict entry are
    already cut down to the stars that went into the fit (`use`), and
    ydict holds the plotted keys with the saved noise draw added.
    '''
    row = tt[(tt['orbit']==orbit) & (tt['Rvir0']==rvir)]

    filename = datapath+"%s_%.2f.pickle"%(orbit, rvir)
    with open(filename, 'rb') as handle:
        data_dict = pickle.load(handle)

    use, sc_straighter, noise_dict = gmm_selection(data_dict, noise=noise, include_binaries=include_binaries)

    #### the fit is in transverse velocities; the plot shows proper motions
    x_data = np.column_stack([observed(k, sc_straighter, noise_dict, use) for k in fit_keys])
    x_err = observed_errors(data_dict, noise_dict, noise, use)
    p_cocoon = p_cocoon_from_table(x_data, row, x_err)

    ydict = {k: observed(k, sc_straighter, noise_dict, use) for k in ['phi2','pm_phi1','pm_phi2','v_gsr']}
    if return_mask==False:
        return sc_straighter['phi1'][use], ydict, p_cocoon, row
    else:
        return sc_straighter['phi1'][use], ydict, p_cocoon, row, use

# %%
# just a histogram of radial velocities including and not including binary motions.
### just open some straightened stream data from a data_dict.
#   GD-1, rvir0 = 3 pc (second most diffuse). each histogram uses gmm.py's selection for that case (gmm_selection):
#   CMs = sc_straighter['v_gsr']; with binary orbital motion = sc_straighter_primaries['v_gsr'] (the luminous
#   component's RV), each with its own trim / catalog products. v_gsr is the residual about the straightened track.
#   hist_noise = None: every unbound star in the trim (the noiseless fit). 'desi' (or 'via'): only the stars that
#   get "observed" -- catalog-matched, Gaia pm_err < 0.5 mas/yr, and for desi the 679 brightest with RV errors.
hist_noise = 'desi' #<-- None, 'desi', 'via', 'via10hr'
hist_add_noise = False #<-- True: also add the saved noise draw to v_gsr (only does anything if hist_noise is set)
hist_orbit, hist_rvir = 'gd1', 3.0
with open(datapath+"%s_%.2f.pickle"%(hist_orbit, hist_rvir), 'rb') as handle:
    dd_hist = pickle.load(handle)

use_cm, sc_cm, nd_cm = gmm_selection(dd_hist, noise=hist_noise, include_binaries=False)
use_bin, sc_bin, nd_bin = gmm_selection(dd_hist, noise=hist_noise, include_binaries=True)
v_cm = observed('v_gsr', sc_cm, nd_cm if hist_add_noise else None, use_cm)
v_bin = observed('v_gsr', sc_bin, nd_bin if hist_add_noise else None, use_bin)
print("selection:", hist_noise, "; noise added:", hist_add_noise and hist_noise is not None)
print("N (CMs, with binaries) =", len(v_cm), len(v_bin))
print("std [km/s] (CMs, with binaries) = %.2f, %.2f" % (np.std(v_cm), np.std(v_bin)))

# vlim = np.nanmax(np.abs(np.concatenate([v_cm, v_bin])))
vlim=20
vbins = np.linspace(-vlim, vlim, 40) #<-- same bins for both

fig, ax = plt.subplots()
ax.hist(v_bin, bins=vbins, histtype='step', lw=2, color='0.5', label='with binary orbital motion',
        density=True)
ax.hist(v_cm, bins=vbins, histtype='step', lw=2, color=gd1_color, label='binary CMs',
        density=True)
ax.set_yscale('log') #<-- the binary orbital motion is in the tails
ax.set_xlabel(r'$v_{\rm GSR}~[\rm km~s^{-1}]$')
ax.set_ylabel('pdf')
ax.legend(loc='upper right', fontsize=11)
# ax.text(0.05, 0.95, r'GD-1, $R_{\rm vir,0}=%g$ pc' % hist_rvir
#         + ('' if hist_noise is None else '\n%s-observed' % hist_noise.upper()
#            + (', with noise' if hist_add_noise else '')),
#         ha='left', va='top', transform=ax.transAxes)
# plt.savefig("plots/gd1_vgsr_hist_binaries_vs_CMs.pdf", dpi=300, bbox_inches='tight')


# %%
# #-----------------------------------------------------#
# #   binary fractions in thin vs wide component        #
# #-----------------------------------------------------#
case = "noiseless_CoM"
tt = Table.read(table_path+case+".fits", format="fits")
# c_labels = ["#CCC9E7", "#2F2F2F"]
c_labels = ['orange','white','midnightblue']
cocoon_cmap = LinearSegmentedColormap.from_list('cocoon_cmap', c_labels)

rvir0s = [0.75, 1.5, 3.0, 6.0]

fig, ax = plt.subplots()

# for ii, orbit in enumerate(tqdm(orbits[reordered])): #<--- this i can do later i think. 

fbins_ts = []
fbls_ts = []
fbus_ts = []

fbins_c = []
fbls_c = []
fbus_c = []

for rvir in rvir0s:
    orbit = 'gd1' #<-- idk. 
    #### extract info about the mixture modele from the saved table:
    print(orbit, rvir)
    row = tt[(tt['orbit']==orbit) & (tt['Rvir0']==rvir)]

    means_fit = np.array([
        row['M_ts'][0], row['M_c'][0]
    ])
    sigmas_fit = np.array([
        row['S_ts'][0], row['S_c'][0]
    ])
    fracs_fit = np.array([
        1-row['f_cocoon'][0], row['f_cocoon'][0]
    ])

    print(sigmas_fit[-1])

    ##### let's open all of the dictionaries also to get like a median distance. use the most diffuse guy.
    filename = datapath+"%s_%.2f.pickle"%(orbit, rvir) #<-- go for the 
    with open(filename, 'rb') as handle:
        data_dict = pickle.load(handle)

    coords_obs = data_dict['coords_obs']
    kk = 'sc_straighter'
    tn = 'trim_new'
    if 'binaries' in case:
        kk+='_primaries'
        tn+='_primaries' #<-- binaries cases are trimmed with binary orbital motion included, as in gmm.py
    sc_straighter = data_dict[kk]

    distances = coords_obs.distance.to(u.kpc).value

    nsingles = data_dict['nsingles']

    # all_IDs = data_dict['IDs']

    unbound, trim_new = data_dict['unbound'], data_dict[tn]

    #### put things into thin vs wide component:
    keys = ['phi2','v_phi1','v_phi2','v_gsr']
    use = unbound & trim_new
    bound = ~unbound

    x_data = np.column_stack([
        sc_straighter[k][use] for k in keys
    ])

    pcs = np.full(len(bound), fill_value = np.nan)

    ncomponents = 2
    p1, p2 = [gmm.component_membership_probability(x_data, fracs_fit[:-1], means_fit, sigmas_fit, component=cc_i) for cc_i in range(ncomponents)]
    p_thin = p1
    ts = p1>0.5
    p_cocoon = 1-p_thin

    pcs[use] = p_cocoon

    # single/binary info is contained in the ordering. [:nsingles] are single and [nsingles:] are the binaries. 
    n_bound = len(pcs[bound])
    binaries_bound = np.sum(bound.astype(int)[nsingles:])
    fbin_bound = binaries_bound/n_bound

    p_cocoon_singles = pcs[:nsingles]
    p_cocoon_binaries = pcs[nsingles:]

    n_ts = len(pcs[(pcs<0.5) & (~np.isnan(pcs))])
    n_c = len(pcs[(pcs>0.5) & (~np.isnan(pcs))])



    nbin_c = len(p_cocoon_binaries[(p_cocoon_binaries>0.5) & (~np.isnan(p_cocoon_binaries))])
    nbin_ts = len(p_cocoon_binaries[(p_cocoon_binaries<0.5) & (~np.isnan(p_cocoon_binaries))])



    print(orbit)
    fbin_ts = nbin_ts / n_ts
    fbin_c = nbin_c / n_c
    print("\tthin component binary fraction: ", nbin_ts / n_ts)
    print("\twide component binary fraction: ", nbin_c / n_c)
    print("\tbound fbin", fbin_bound)


    p_ts, P_ts = paf.Prob_of_frac(nbin_ts, n_ts)
    lo_ts,m_ts,up_ts = paf.percentile(p_ts, P_ts)
    xerr_l, xerr_u = m_ts-lo_ts, up_ts-m_ts
    fbins_ts.append(m_ts)
    fbls_ts.append(xerr_l)
    fbus_ts.append(xerr_u)

    p_c, P_c = paf.Prob_of_frac(nbin_c, n_c)
    lo_c,m_c,up_c = paf.percentile(p_c, P_c)
    yerr_l, yerr_u = m_c-lo_c, up_c-m_c
    fbins_c.append(m_c)
    fbls_c.append(yerr_l)
    fbus_c.append(yerr_u)


    # ax.errorbar([m_ts], [m_c], c=ccc[ii],
    #             xerr=[[xerr_l], [xerr_u]], yerr=[[yerr_l], [yerr_u]], 
    #             markersize=5, marker='o', markeredgecolor='k', ls='', capsize=3,
    #            label=orbit)#+r"; $f_{\rm bin, bound}=%.2f$"%fbin_bound)

xx_fbin = x_axis_values(rvir0s) #<-- same x-axis as the summary figure (follows x_is_density)
cocoon_fbin_color = "#EE9998"
ax.errorbar(xx_fbin, fbins_c, yerr=[fbls_c, fbus_c], label='wide component', capsize=3, marker='o',
            color=cocoon_fbin_color, ls='-',
            markerfacecolor=mcolors.to_rgba(cocoon_fbin_color, 0.7), markeredgecolor=mcolors.to_rgba('k', 0.7))
ax.errorbar(xx_fbin, fbins_ts, yerr=[fbls_ts, fbus_ts], label='thin component', capsize=3, marker='o',
            color=gd1_color, ls='-', markeredgecolor='k')
ax.set_xlabel(x_label)
if x_is_density:
    ax.set_xscale('log')
    ax.set_xticks(density_fracs)
    ax.set_xticklabels(['1']+[r'$2^{%d}$'%round(np.log2(d)) for d in density_fracs[1:]])
    ax.invert_xaxis() # densest (rho/rho_0 = 1) on the left, as the smallest Rvir0 is
else:
    ax.set_xticks([.75, 1.5, 3., 6.])
ax.minorticks_off() #<-- after set_xscale, which turns the log minor ticks back on

### pink labels with arrows (solid for the thin component, dashed for the wide component, like the curves).
### both point at the midpoint of the segment between the middle two points (indices 1 and 2) of each curve;
### wide label above-left of the arrow tip, thin label below-right. each is coloured like its curve.
i_lo, i_hi = 1, 2
# on the log density axis the segment is straight in log x, so its midpoint is at the geometric mean in x
x_mid = np.sqrt(xx_fbin[i_lo]*xx_fbin[i_hi]) if x_is_density else 0.5*(xx_fbin[i_lo]+xx_fbin[i_hi])
y_mid_c = 0.5*(fbins_c[i_lo]+fbins_c[i_hi])
y_mid_ts = 0.5*(fbins_ts[i_lo]+fbins_ts[i_hi])
# (label, arrow tip y, arrow linestyle, text offset from the tip [points], ha, va, color -- same as its curve)
for text, y_mid, ls, offset, ha, va, annot_color in [('wide component', y_mid_c, '-', (-50, 70), 'right', 'bottom', cocoon_fbin_color),
                                                     ('thin component', y_mid_ts, '-', (50, -35), 'left', 'top', gd1_color)]:
    ax.annotate(text, xy=(x_mid, y_mid), xycoords='data',
                xytext=offset, textcoords='offset points', #<-- text position relative to the arrow tip [points]
                ha=ha, va=va, color=annot_color, fontsize=20,
                arrowprops=dict(arrowstyle='->', color=annot_color, lw=1.5, ls=ls, shrinkA=2, shrinkB=6))
ax.set_ylabel(r'$f_{\rm bin}$')
# ax.set_title(orbit)
ax.set_ylim(bottom=0, top=0.29)
# ax.legend(loc='lower right')
l = [0,0.4]
# ax.set_xlim(l)
# ax.set_ylim(l)
# ax.plot(l,l, c='k', lw=1)
# ax.set_xlabel(r'$f_{\rm bin, ts}$')
# ax.set_ylabel(r'$f_{\rm bin, c}$')
# ax.set_title(r'$R_{\rm vir, 0}=%.2f$'%rvir)
fbin0 = 0.21606940165396465 # from initial condition generation output. 
ax.axhline(fbin0, c='k', ls=':', lw=1)
ax.text(1, fbin0+0.001, r"$f_{\rm bin, 0}$", ha='left', va='bottom', fontsize=18)


plt.savefig("plots/gd1_binary_fractions.pdf", dpi=300, bbox_inches='tight')
# %%
#-----------------------------------------------------#
#   mean Gaia G of the catalog-matched stars in the   #
#   thin vs wide component                            #
#-----------------------------------------------------#
### same membership as the binary fraction cell above (the `case` fit, p_cocoon > 0.5 = wide component), but only the stars
### that were given catalog photometry, i.e. the stars a Gaia-like survey would see. G is the apparent catalog G.
### error bars are the standard error of the mean. needs gd1_color, cocoon_fbin_color, x_axis_values, x_label, density_fracs.
case = "noiseless_CoM"
tt = Table.read(table_path+case+".fits", format="fits")
sfx = '_primaries' if 'binaries' in case else '' #<-- as in gmm.py: coords, trim and catalog products all follow the case

rvir0s = [0.75, 1.5, 3.0, 6.0]
orbit = 'gd1'
keys = ['phi2','v_phi1','v_phi2','v_gsr']

mG_mean_ts, mG_err_ts, mG_n_ts = [], [], []
mG_mean_c, mG_err_c, mG_n_c = [], [], []

for rvir in rvir0s:
    row = tt[(tt['orbit']==orbit) & (tt['Rvir0']==rvir)]
    means_fit = np.array([row['M_ts'][0], row['M_c'][0]])
    sigmas_fit = np.array([row['S_ts'][0], row['S_c'][0]])
    fracs_fit = np.array([1-row['f_cocoon'][0], row['f_cocoon'][0]])

    filename = datapath+"%s_%.2f.pickle"%(orbit, rvir)
    with open(filename, 'rb') as handle:
        data_dict = pickle.load(handle)

    sc_straighter = data_dict['sc_straighter'+sfx]
    use = data_dict['unbound'] & data_dict['trim_new'+sfx] #<-- the stars the (noiseless) fit was made on

    x_data = np.column_stack([sc_straighter[k][use] for k in keys])
    pcs = np.full(len(use), fill_value=np.nan)
    pcs[use] = 1 - gmm.component_membership_probability(x_data, fracs_fit[:-1], means_fit, sigmas_fit, component=0)

    mG = data_dict['catalog_photometry'+sfx]['mG'] #<-- apparent G; NaN where no catalog row was assigned
    matched = np.isfinite(mG)
    assert np.all(np.isfinite(pcs[matched])), "some catalog-matched stars are outside the fitted sample"

    for sel, means, errs, ns in [(matched & (pcs<0.5), mG_mean_ts, mG_err_ts, mG_n_ts),
                                 (matched & (pcs>0.5), mG_mean_c, mG_err_c, mG_n_c)]:
        means.append(np.mean(mG[sel]))
        errs.append(np.std(mG[sel], ddof=1)/np.sqrt(sel.sum()))
        ns.append(sel.sum())
    print(orbit, rvir, "\tthin component: <G> = %.2f +- %.2f (N = %d)"%(mG_mean_ts[-1], mG_err_ts[-1], mG_n_ts[-1]),
          "\twide component: <G> = %.2f +- %.2f (N = %d)"%(mG_mean_c[-1], mG_err_c[-1], mG_n_c[-1]))

fig, ax = plt.subplots()
xx_mG = x_axis_values(rvir0s) #<-- same x-axis as the summary figure (follows x_is_density)
ax.errorbar(xx_mG, mG_mean_c, yerr=mG_err_c, label='wide component', capsize=5, marker='o',
            color=cocoon_fbin_color, ls='-',
            markerfacecolor=mcolors.to_rgba(cocoon_fbin_color, 0.7), markeredgecolor=mcolors.to_rgba('k', 0.7))
ax.errorbar(xx_mG, mG_mean_ts, yerr=mG_err_ts, label='thin component', capsize=3, marker='o',
            color=gd1_color, ls='-', markeredgecolor='k')
ax.set_xlabel(x_label)
if x_is_density:
    ax.set_xscale('log')
    ax.set_xticks(density_fracs)
    ax.set_xticklabels(['1']+[r'$2^{%d}$'%round(np.log2(d)) for d in density_fracs[1:]])
    ax.invert_xaxis() # densest (rho/rho_0 = 1) on the left, as the smallest Rvir0 is
else:
    ax.set_xticks([.75, 1.5, 3., 6.])
ax.minorticks_off() #<-- after set_xscale, which turns the log minor ticks back on
ax.invert_yaxis() #<-- magnitudes: brighter is up

### labels with arrows, as in the binary fraction cell: each points at the midpoint of the segment between the
### middle two points of its curve, wide label above-left of the tip, thin label below-right.
i_lo, i_hi = 1, 2
x_mid = np.sqrt(xx_mG[i_lo]*xx_mG[i_hi]) if x_is_density else 0.5*(xx_mG[i_lo]+xx_mG[i_hi])
y_mid_c = 0.5*(mG_mean_c[i_lo]+mG_mean_c[i_hi])
y_mid_ts = 0.5*(mG_mean_ts[i_lo]+mG_mean_ts[i_hi])
# (label, arrow tip y, arrow linestyle, text offset from the tip [points], ha, va, color -- same as its curve)
for text, y_mid, ls, offset, ha, va, annot_color in [('wide component', y_mid_c, '-', (50, 70), 'right', 'bottom', cocoon_fbin_color),
                                                     ('thin component', y_mid_ts, '-', (25, -70), 'left', 'top', gd1_color)]:
    ax.annotate(text, xy=(x_mid, y_mid), xycoords='data',
                xytext=offset, textcoords='offset points', #<-- text position relative to the arrow tip [points]
                ha=ha, va=va, color=annot_color, fontsize=20,
                arrowprops=dict(arrowstyle='->', color=annot_color, lw=1.5, ls=ls, shrinkA=2, shrinkB=6))
ax.set_ylabel(r'$\langle G \rangle$')

plt.savefig("plots/gd1_mean_G.pdf", dpi=300, bbox_inches='tight')
# %%
#-----------------------------------------------------#
#   log mean system mass in thin vs wide component    #
#-----------------------------------------------------#
### same membership as the two cells above. "system" mass = data_dict['CoM']['mass']: one row per system, and a
### binary's row is the combined (present-day) mass of both components (checked: == p1 + p2 from the companions dict).
### toggle which stars go into the mean:
###   'matched' -> only the catalog-matched stars, as in the <G> plot above (remnants already excluded by the catalog cut)
###   'fitted'  -> every star the fit was made on (unbound & trim_new), remnants included
### and toggle which average is plotted:
###   'mean_log' -> <log10 M_sys> (log of the geometric mean), error bar = standard error of the mean of log10 M_sys.
###                 the same treatment as <G> above (G is already a log quantity); a typical system, not pulled up
###                 much by a few heavy systems/remnants.
###   'log_mean' -> log10 <M_sys>, error bar = standard error of the mean in M_sys, propagated to log10 to first order
###                 (sigma_log = SEM / (<M> ln 10)). dominated by the heavy tail; the original version (5 Nov).
mass_sample = 'fitted' # 'matched' or 'fitted'
assert mass_sample in ['matched', 'fitted'], mass_sample
mass_stat = 'mean_log' #'mean_log' # 'mean_log' or 'log_mean'
assert mass_stat in ['mean_log', 'log_mean'], mass_stat
logM_ylabel = {'mean_log': r'$\langle\log_{10}\,(M_{\rm sys}/M_\odot)\rangle$',
               'log_mean': r'$\log_{10}\,\langle M_{\rm sys}\rangle~[M_\odot]$'}[mass_stat] #<-- reused by the combined figure
mass_stat_tag = '' if mass_stat == 'log_mean' else '_meanlog' #<-- filename suffix; log_mean keeps the original filenames

case = "noiseless_CoM"
tt = Table.read(table_path+case+".fits", format="fits")
sfx = '_primaries' if 'binaries' in case else ''

rvir0s = [0.75, 1.5, 3.0, 6.0]
orbit = 'gd1'
keys = ['phi2','v_phi1','v_phi2','v_gsr']

logM_ts, logM_err_ts = [], []
logM_c, logM_err_c = [], []

for rvir in rvir0s:
    row = tt[(tt['orbit']==orbit) & (tt['Rvir0']==rvir)]
    means_fit = np.array([row['M_ts'][0], row['M_c'][0]])
    sigmas_fit = np.array([row['S_ts'][0], row['S_c'][0]])
    fracs_fit = np.array([1-row['f_cocoon'][0], row['f_cocoon'][0]])

    filename = datapath+"%s_%.2f.pickle"%(orbit, rvir)
    with open(filename, 'rb') as handle:
        data_dict = pickle.load(handle)

    sc_straighter = data_dict['sc_straighter'+sfx]
    use = data_dict['unbound'] & data_dict['trim_new'+sfx]

    x_data = np.column_stack([sc_straighter[k][use] for k in keys])
    pcs = np.full(len(use), fill_value=np.nan)
    pcs[use] = 1 - gmm.component_membership_probability(x_data, fracs_fit[:-1], means_fit, sigmas_fit, component=0)

    system_mass = data_dict['CoM']['mass'].to(u.Msun).value
    if mass_sample == 'matched':
        base = np.isfinite(data_dict['catalog_photometry'+sfx]['mG'])
    else:
        base = use

    for sel, logs, errs in [(base & (pcs<0.5), logM_ts, logM_err_ts),
                            (base & (pcs>0.5), logM_c, logM_err_c)]:
        m = system_mass[sel]
        if mass_stat == 'mean_log':
            logm = np.log10(m)
            logs.append(np.mean(logm))
            errs.append(np.std(logm, ddof=1)/np.sqrt(len(logm)))
        else:
            mean_m = np.mean(m)
            sem_m = np.std(m, ddof=1)/np.sqrt(len(m))
            logs.append(np.log10(mean_m))
            errs.append(sem_m/(mean_m*np.log(10)))
    print(orbit, rvir, mass_sample, mass_stat, "\tthin component: %.3f +- %.3f"%(logM_ts[-1], logM_err_ts[-1]),
          "\twide component:%.3f +- %.3f"%(logM_c[-1], logM_err_c[-1]))

fig, ax = plt.subplots()
xx_M = x_axis_values(rvir0s) #<-- same x-axis as the summary figure (follows x_is_density)
ax.errorbar(xx_M, logM_c, yerr=logM_err_c, label='wide component', capsize=5, marker='o',
            color=cocoon_fbin_color, ls='-',
            markerfacecolor=mcolors.to_rgba(cocoon_fbin_color, 0.7), markeredgecolor=mcolors.to_rgba('k', 0.7))
ax.errorbar(xx_M, logM_ts, yerr=logM_err_ts, label='thin component', capsize=3, marker='o',
            color=gd1_color, ls='-', markeredgecolor='k')
ax.set_xlabel(x_label)
if x_is_density:
    ax.set_xscale('log')
    ax.set_xticks(density_fracs)
    ax.set_xticklabels(['1']+[r'$2^{%d}$'%round(np.log2(d)) for d in density_fracs[1:]])
    ax.invert_xaxis() # densest (rho/rho_0 = 1) on the left, as the smallest Rvir0 is
else:
    ax.set_xticks([.75, 1.5, 3., 6.])
ax.minorticks_off() #<-- after set_xscale, which turns the log minor ticks back on

### labels with arrows, as in the cells above
i_lo, i_hi = 1, 2
x_mid = np.sqrt(xx_M[i_lo]*xx_M[i_hi]) if x_is_density else 0.5*(xx_M[i_lo]+xx_M[i_hi])
y_mid_c = 0.5*(logM_c[i_lo]+logM_c[i_hi])
y_mid_ts = 0.5*(logM_ts[i_lo]+logM_ts[i_hi])
# (label, arrow tip y, arrow linestyle, text offset from the tip [points], ha, va, color -- same as its curve)
for text, y_mid, ls, offset, ha, va, annot_color in [('wide component', y_mid_c, '-', (-30, -70.), 'center', 'top', cocoon_fbin_color),
                                                     ('thin component', y_mid_ts, '-', (-30., 70), 'center', 'top', gd1_color)]:
    ax.annotate(text, xy=(x_mid, y_mid), xycoords='data',
                xytext=offset, textcoords='offset points', #<-- text position relative to the arrow tip [points]
                ha=ha, va=va, color=annot_color, fontsize=20,
                arrowprops=dict(arrowstyle='->', color=annot_color, lw=1.5, ls=ls, shrinkA=2, shrinkB=6))
ax.set_ylabel(logM_ylabel)

plt.savefig("plots/gd1_mean_system_mass_"+mass_sample+mass_stat_tag+".pdf", dpi=300, bbox_inches='tight')
# %%
# now actually ONE MORE, which is all three of the above panels together in subplots.
# i would like msys on the left, fbin in the center, and mean mag on the right.
#-----------------------------------------------------#
#   the three panels above in one figure:             #
#   log <M_sys> | f_bin | <G>                         #
#-----------------------------------------------------#
### reuses the numbers computed in the three cells above (run those first): logM_* (follows mass_sample and mass_stat),
### fbins_* / fbls_* / fbus_*, mG_mean_* / mG_err_*. every per-panel choice (capsizes, label offsets/alignment,
### ylim, f_bin,0 line, inverted G axis) is copied from its own cell.
fig, axs_3 = plt.subplots(1, 3, figsize=[24,7]) #<-- same layout as the other 1x3 figure, so the panels stay ~square
plt.subplots_adjust(wspace=0.25)
xx_3 = x_axis_values(rvir0s) #<-- same x-axis as the summary figure (follows x_is_density)

# (axis, wide y, wide yerr, thin y, thin yerr, wide capsize, ylabel,
#  [(label, arrow tip y, text offset [points], ha, va, color), ...])
# arrow tips: midpoint of the segment between the middle two points (indices 1 and 2) of each curve
i_lo, i_hi = 1, 2
def seg_mid(y):
    return 0.5*(y[i_lo]+y[i_hi])
panels_3 = [
    (axs_3[0], logM_c, logM_err_c, logM_ts, logM_err_ts, 5, logM_ylabel,
     [('wide component', seg_mid(logM_c), (-30, -70.), 'center', 'top', cocoon_fbin_color),
      ('thin component', seg_mid(logM_ts), (-30., 70), 'center', 'top', gd1_color)]),
    (axs_3[1], fbins_c, [fbls_c, fbus_c], fbins_ts, [fbls_ts, fbus_ts], 3, r'$f_{\rm bin}$',
     [('wide component', seg_mid(fbins_c), (-40, 70), 'right', 'bottom', cocoon_fbin_color),
      ('thin component', seg_mid(fbins_ts), (40, -45), 'left', 'top', gd1_color)]),
    (axs_3[2], mG_mean_c, mG_err_c, mG_mean_ts, mG_err_ts, 5, r'$\langle G \rangle$',
     [('wide component', seg_mid(mG_mean_c), (30, 70), 'left', 'bottom', cocoon_fbin_color),
      ('thin component', seg_mid(mG_mean_ts), (25, -80), 'left', 'top', gd1_color)]),
]

# on the log density axis the segment is straight in log x, so its midpoint is at the geometric mean in x
x_mid = np.sqrt(xx_3[i_lo]*xx_3[i_hi]) if x_is_density else 0.5*(xx_3[i_lo]+xx_3[i_hi])

for ax, y_c, yerr_c, y_ts, yerr_ts, capsize_c, ylabel, annots in panels_3:
    ax.errorbar(xx_3, y_c, yerr=yerr_c, label='wide component', capsize=capsize_c, marker='o',
                color=cocoon_fbin_color, ls='-',
                markerfacecolor=mcolors.to_rgba(cocoon_fbin_color, 0.7), markeredgecolor=mcolors.to_rgba('k', 0.7))
    ax.errorbar(xx_3, y_ts, yerr=yerr_ts, label='thin component', capsize=3, marker='o',
                color=gd1_color, ls='-', markeredgecolor='k')
    ax.set_xlabel(x_label)
    if x_is_density:
        ax.set_xscale('log')
        ax.set_xticks(density_fracs)
        ax.set_xticklabels(['1']+[r'$2^{%d}$'%round(np.log2(d)) for d in density_fracs[1:]])
        ax.invert_xaxis() # densest (rho/rho_0 = 1) on the left, as the smallest Rvir0 is
    else:
        ax.set_xticks([.75, 1.5, 3., 6.])
    ax.minorticks_off() #<-- after set_xscale, which turns the log minor ticks back on
    for text, y_mid, offset, ha, va, annot_color in annots:
        ax.annotate(text, xy=(x_mid, y_mid), xycoords='data',
                    xytext=offset, textcoords='offset points', #<-- text position relative to the arrow tip [points]
                    ha=ha, va=va, color=annot_color, fontsize=20,
                    arrowprops=dict(arrowstyle='->', color=annot_color, lw=1.5, ls='-', shrinkA=2, shrinkB=6))
    ax.set_ylabel(ylabel)

# panel-specific extras
axs_3[1].set_ylim(bottom=0, top=0.29)
axs_3[1].axhline(fbin0, c='k', ls=':', lw=1)
axs_3[1].text(1, fbin0+0.001, r"$f_{\rm bin, 0}$", ha='left', va='bottom', fontsize=18)
axs_3[2].invert_yaxis() #<-- magnitudes: brighter is up

plt.savefig("plots/gd1_combined_msys_fbin_meanG_"+mass_sample+"_"+mass_stat+".pdf", dpi=300, bbox_inches='tight') #<-- e.g. ..._fitted_mean_log.pdf

# %%
# --------------------------------------------------------#
#       plots to demonstrate the need for matching       #
#   to catalog photometry and the associated binary      #
#   selection effects.                                   #
# --------------------------------------------------------#
orbit = 'gd1'
rvir_index=0
filename = datapath+"%s_%.2f.pickle"%(orbit, rvirs[rvir_index])
with open(filename, 'rb') as handle:
    data_dict = pickle.load(handle)

phot = data_dict['phot']
catphot = data_dict['catalog_photometry']
alive = data_dict['alive']


ttgd1 = n.load_gaia_catalog(orbit)

bins = np.arange(12, 23, 1)

fig, ax = plt.subplots()#1,2,figsize=[14,7])
N_jarvis = 679

mGphot_cat_argsort = np.argsort(ttgd1['phot_g_mean_mag'])
mGphot_cat = np.sort(ttgd1['phot_g_mean_mag'])

mgPhot_argsort = np.argsort(phot['mG'][alive])
mGphot_brightsort = np.sort(phot['mG'][alive])

# ax = axs[0]
ax.scatter(ttgd1['bp_rp'][mGphot_cat_argsort][:N_jarvis], 
           ttgd1['phot_g_mean_mag'][mGphot_cat_argsort][:N_jarvis], c=ccc[-2],
           label='brightest stars\nin catalog', zorder=1, rasterized=True)
ax.scatter(phot['BP_RP'][alive][mgPhot_argsort][:N_jarvis],
           phot['mG'][alive][mgPhot_argsort][:N_jarvis], c='0.2', 
           label='brightest stars\nfrom isochrone\nmapping', zorder=2, rasterized=True)
ax.scatter(phot['BP_RP'], phot['mG'], c='0.8', 
           label='all stars\nfrom isochrone\nmapping', zorder=0, rasterized=True)


ax.invert_yaxis()
ax.set_ylim(25, 11)
ax.set_xlim(0, 2)
ax.set_xlabel(r'$G_{B_P} - G_{R_P}$')
ax.set_ylabel(r'$G$')
ax.legend(loc='center right', markerscale=2, fontsize=15)
plt.savefig("plots/matching_catalog_mags.pdf", dpi=300, bbox_inches='tight')
# %%
t_jarvis = Table.read(repo_path+"/data/jarvis26_Table7.fits", format='fits')
orbit = 'gd1'
rvir_index=0
filename = datapath+"%s_%.2f.pickle"%(orbit, rvirs[rvir_index])
with open(filename, 'rb') as handle:
    data_dict = pickle.load(handle)

phot = data_dict['phot']
catphot = data_dict['catalog_photometry']
z = catphot['mz']
g = catphot['mG']
desi_rverr = n.desi_RVerr(z)

fig, ax = plt.subplots()
ax.scatter(g, desi_rverr, c='k', label='$\\it{Gaia}$ catalog with\nKoposov+26 relation', s=5, rasterized=True)
ax.scatter(t_jarvis['GMAG0'], t_jarvis['V_ERR'], label='Jarvis+26 catalog', c='cornflowerblue', s=5, rasterized=True)
ax.legend(loc='upper left', markerscale=4)
# ax.set_ylim(5e-1, 1.5e1)
# ax.set_xlim(16,22)
ax.set_yscale('log')
ax.set_xlabel(r'$G$')
ax.set_ylabel(r'$\sigma_v~[\rm km~s^{-1}]$')
# plt.savefig("plots/rverr_comparison.pdf", dpi=300, bbox_inches='tight')
# %%
#


#### (the gmm.py-selection helpers -- fit_keys, case_label, gmm_selection, observed, observed_errors,
#   p_cocoon_from_table, demo_data -- moved up, to just before the v_gsr histogram cell, which uses them)
# %%
#
#--------------------------------------------------------#
#       plots to demonstrate the GMM results             #
#       for individuaal simulations (success and fails)  #
#    uncomment below when i want to redo these ltr
#--------------------------------------------------------#

# %%
c_labels = ["#FBBA72","#F5AE66","#EFA15A","#E9944E","#E38741","#DD7A35","#D76D29","#D1601D","#CA5310"]
noise = None #<-- None, 'via', 'via10hr', 'desi'
include_binaries = False
case_name = case_label(noise, include_binaries) #<-- e.g. desi_noise_CoM; can't disagree with the flags any more
tt = Table.read(table_path+case_name+".fits", format="fits")
c_labels = ["#E84856", "#F6D4BA"]
# c_labels = ['orange','white','midnightblue']
cocoon_cmap = LinearSegmentedColormap.from_list('cocoon_cmap', c_labels)
# cocoon_cmap = cm.get_sub_cmap(cm.bubblegum, 0.4,1.).reversed()
# cocoon_cmap = cm.get_sub_cmap(cm.sapphire, 0.2,0.8)#.reversed()
# horizn


orbit = 'gd1'
rvir_indices = [0, 3] #<-- any subset of range(len(rvirs)), one column each

keys = ['phi2','pm_phi1','pm_phi2','v_gsr']
key_labels = [
    r'$\phi_2~[\degree]$',
    r'$\mu_{\phi_1}~[\rm mas~yr^{-1}]$',
    r'$\mu_{\phi_2}~[\rm mas~yr^{-1}]$',
    r'$v_{\rm GSR}~[\rm km~s^{-1}]$'
]

# the noisy samples are ~1e2-1e3 stars, the noiseless ones ~1e4: bigger, outlined points for "observed" data
point_kw = dict(s=10) if noise is None else dict(s=50, edgecolor='k', lw=.25)

ncols = len(rvir_indices)
fig = plt.figure(figsize=[5*ncols+1, 8])
# outer grid: the panels, plus a thin column on the far right for the colorbar
outer = fig.add_gridspec(1, 2, width_ratios=[ncols, 0.05], wspace=0.03)
axs = outer[0].subgridspec(len(keys), ncols, hspace=0.03, wspace=0.03).subplots(
    sharex=True, sharey='row', squeeze=False)
cax = fig.add_subplot(outer[1])

norm_pc = Normalize(vmin=0, vmax=1)
ylims = np.zeros(len(keys)) #<-- per row, the widest of the columns

for ii, rvir_index in enumerate(rvir_indices):
    rvir = rvirs[rvir_index]
    phi1, ydict, p_cocoon, row = demo_data(orbit, rvir, tt, noise=noise, include_binaries=include_binaries)
    order = np.argsort(p_cocoon) # plot wide component on top.
    cocoon_selection = p_cocoon>0.5

    for jj, key in enumerate(keys):
        y = ydict[key]
        ax = axs[jj, ii]
        ax.scatter(phi1[order], y[order],
                   c=p_cocoon[order], cmap=cocoon_cmap, norm=norm_pc,
                   edgecolor='k', lw=0.25,
                   rasterized=True, **point_kw)

        # 3 sigma of the wide component stars (or of everything, if there's no wide component)
        ysel = y[cocoon_selection] if cocoon_selection.sum()>1 else y
        ylims[jj] = max(ylims[jj], 3*np.std(ysel))

    if noise is None:
        axs[0, ii].set_title(r'Progenitor $R_{\rm vir,0}=%.2f$ pc'%(rvir), fontsize=13)

    if noise is not None:
        axs[0, ii].set_title(
            r'$f_{\rm w}=%.2f, \sigma_{\phi_2, w} = %.2f~\degree, \sigma_{v_{\rm GSR}, w} = %.2f~\mathrm{km~s^{-1}} $'%(row['f_cocoon'][0], row['S_c'][:,0][0], row['S_c'][:,-1][0]))


    axs[-1, ii].set_xlabel(r'$\phi_1~[\degree]$')

for jj in range(len(keys)):
    axs[jj, 0].set_ylim(-ylims[jj], ylims[jj]) #<-- shared across the row
    axs[jj, 0].set_ylabel(key_labels[jj], fontsize=15)
axs[0, 0].set_xlim(orbit_lim_map[orbit]) #<-- sharex, so this sets every panel

cb = fig.colorbar(ScalarMappable(norm=norm_pc, cmap=cocoon_cmap), cax=cax)
cb.set_label(r'$p_{\rm wide}$', fontsize=15)

# keep the old filename for the noiseless CoM panels; every other case gets its own file
plot_name = "demo_cocoon_separation_rvir0" if case_name=='noiseless_CoM' else "demo_cocoon_separation_"+case_name
if orbit!='gd1':
    plot_name += "_"+orbit
plt.savefig("plots/"+plot_name+".pdf", dpi=300, bbox_inches='tight')

# %%
#--------------------------------------------------------#
#   getting stuff together for a table summarizing a     #
#   comparison between the raw N-body models and         #
#   mock-observed data.                                  #
#--------------------------------------------------------#
### will be looping through all of these gmm_tables
cases = [
    'noiseless_CoM',
    'noiseless_binaries',
    'desi_noise_CoM',
    'desi_noise_binaries',
    'via_noise_CoM',
    'via_noise_binaries'
]
labels = [
    r'Raw $N$-body (CM)',
    r'Raw $N$-body (binaries)',
    r'DESI-like noise (CM)',
    r'DESI-like noise (binaries)',
    r'Via-like noise (CM)',
    r'Via-like noise (binaries)',
]
noises = [None, None, 'desi','desi','via','via']
orbit = 'gd1'
rvir=0.75

filename = datapath+"%s_%.2f.pickle"%(orbit, rvir)
with open(filename, 'rb') as handle:
    data_dict = pickle.load(handle)
nsys = len(data_dict['CoM']['pos'])
nsingles = data_dict['nsingles']
nbinaries = nsys - nsingles
# print(nsingles, nbinaries, nsingles+nbinarie)
isbinary = np.concatenate([np.zeros(nsingles, dtype=int), np.ones(nbinaries, dtype=int)])#.astype(bool)
# ^ 1 if binary, 0 if single


fbins = []
Nsys = []
f_cocoons = []
sigphi2_ts = []
sigphi2_cs = []
sigvr_ts = []
sigvr_cs = []

for ii, case in enumerate(cases):
    noise = noises[ii]
    tt = Table.read(repo_path+"/data/gmm_tables/%s.fits"%case)


    include_binaries=True if "binaries" in case else False

    phi1, ydict, p_cocoon, row, use = demo_data(orbit, rvir, tt, noise=noise, 
                                                include_binaries=include_binaries,
                                                return_mask=True)
    print(case)
    order = np.argsort(p_cocoon) # plot wide component on top.
    cocoon_selection = p_cocoon>0.5

    isbinary_use = isbinary[use]
    nsys = len(isbinary[use])
    fbin = np.sum(isbinary_use) / nsys
    fbins.append(fbin)

    f_c = row['f_cocoon'][0]
    sphi2ts, _, _, svrts = row['S_ts'][0]
    sphi2c, _, _, svrc = row['S_c'][0]

    # print(svrts, svrc)

    f_cocoons.append(f_c)
    sigphi2_ts.append(sphi2ts)
    sigphi2_cs.append(sphi2c)
    sigvr_ts.append(svrts)
    sigvr_cs.append(svrc)


    Nsys.append(nsys)

f_cocoons = np.array(f_cocoons)
sigvr_ts = np.array(sigvr_ts)
sigvr_cs = np.array(sigvr_cs)
fbins = np.array(fbins)

tdict = {
    "Noise case":labels,
    r"$f_{\rm wide}$":np.round(f_cocoons, 2),
    r"$\sigma_{v_{\rm GSR}, t}$":np.round(sigvr_ts,2),
    r"$\sigma_{v_{\rm GSR}, w}$":np.round(sigvr_cs,2),
    r"$f_{\rm bin}$":np.round(fbins, 2),
    r"$N_{\rm sys}$":Nsys
}

t = Table(tdict)


# t.write("table2", format='ascii.latex', overwrite=True)


# %%
