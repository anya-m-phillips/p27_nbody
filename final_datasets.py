#--------------------------------------------------------------#
#  save dictionaries that are [final data dict] plus observed  #
#   coordinates, both with and without noise/binary motions    #
#--------------------------------------------------------------#
# %%
import sys
soft_path = '/n/home02/amphillips/software/'
repo_path = "/n/home02/amphillips/p27_nbody"
script_path = repo_path+"/scripts"
import petar
import numpy as np

from scipy.stats import binned_statistic, norm, multivariate_normal
from scipy.optimize import curve_fit, minimize, Bounds
# from scipy.ndimage import gaussian_filter1d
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
# from mpl_toolkits.axes_grid1 import make_axes_locatable
# import matplotlib.colors as mcolors
# import matplotlib.cm as cm
# from matplotlib.gridspec import GridSpec
# from matplotlib.lines import Line2D
# plt.style.use(script_path+'/vedant.mplstyle')
# # %config InlineBackend.figure_format='retina'
# from matplotlib.cm import ScalarMappable
# from matplotlib.colors import Normalize
# from matplotlib.colors import LinearSegmentedColormap

from tqdm import tqdm
import pickle

sys.path.append(script_path)
sys.path.append(repo_path)
sys.path.append(soft_path+'viamock')
from streamframe_EDIT import StreamFrame
import artpop
import viamock
from pygaia.errors.astrometric import parallax_uncertainty, proper_motion_uncertainty, total_proper_motion_uncertainty, total_position_uncertainty

import PETAR_ANALYSIS_FUNCTIONS as paf
import inspect_new_sims as simspect 
import noise as noise #<-- for like isochrone stuff. 

import argparse
import cmasher as cmr

# %%
def trim_obstream_percentile(sc, p=[1,99],
                            trim_keys=['phi1','d_phi2','v_phi1','v_phi2','v_gsr','distance']):
    criteria = []
    for key in trim_keys:
        key_low, key_high = np.percentile(sc[key], q=p)
        key_crit = (sc[key]<=key_high) & (sc[key]>=key_low)
        criteria.append(key_crit)

    trim_criteria = np.logical_and.reduce(criteria)
    return trim_criteria


def survey_noise(mG, mz, log_Teff, rng):
    """
    DESI / Via (1 hr, 10 hr) RV errors and Gaia DR3 position + PM errors from
    apparent mags (+ log_Teff for viamock), and one noise draw from each.
    draw order on `rng` is via, via10hr, desi, pm_phi1, pm_phi2, phi1, phi2 --
    don't reorder, or every downstream realization changes.
    """
    # rverr_desi = noise.desi_RVerr(zmag=mz, feh=-2.0)
    rverr_desi = noise.desi_RVerr_from_jarvis(mG) #<-- jarvis+26 V_ERRs by G rank: brightest 679 finite mG get them, everything else nan (and so nan desi noise).

    acceptable_G_viamock = (mG>5) & (mG<30) #<-- viamock table range; outside it the via errors are nan.
    rverr_via = np.full(len(mG), fill_value = np.nan)
    rverr_via[acceptable_G_viamock] = noise.via_RVerr(
        G = mG[acceptable_G_viamock],
        feh = -2.0,
        log_Teff=log_Teff[acceptable_G_viamock],
        exptime_s = 3600,
        nexp=1 #<-- a choice to make
        ### could also add seeing, airmass, moon, etc.
    )

    rverr_via_10hr = np.full(len(mG), fill_value = np.nan)
    rverr_via_10hr[acceptable_G_viamock] = noise.via_RVerr(
        G = mG[acceptable_G_viamock],
        feh=-2.0,
        log_Teff=log_Teff[acceptable_G_viamock],
        exptime_s=int(3600*10),
        nexp=10
    )

    vgsr_noise_via = rng.normal(0, rverr_via)
    vgsr_noise_via_10hr = rng.normal(0, rverr_via_10hr)
    vgsr_noise_desi = rng.normal(0, rverr_desi)

    pm_err = total_proper_motion_uncertainty(mG, 'dr3') / np.sqrt(2) #<-- we'll add some in two dimensions
    pos_err = total_position_uncertainty(mG, 'dr3') / np.sqrt(2)

    pmphi1_noise = (rng.normal(0, pm_err) * u.microarcsecond / u.yr).to(u.mas/u.yr)
    pmphi2_noise = (rng.normal(0, pm_err) * u.microarcsecond / u.yr).to(u.mas/u.yr)
    phi1_noise = (rng.normal(0, pos_err) * u.microarcsecond).to(u.degree)
    phi2_noise = (rng.normal(0, pos_err) * u.microarcsecond).to(u.degree)

    noise_dict = {
        'phi1': phi1_noise.to(u.degree).value,
        'phi2': phi2_noise.to(u.degree).value,
        'pm_phi1': pmphi1_noise.to(u.mas/u.yr).value,
        'pm_phi2': pmphi2_noise.to(u.mas/u.yr).value,
        'v_gsr_via': vgsr_noise_via,#<-- the sampled RV noise from a gausian of std rverr_[survey]
        'v_gsr_desi':vgsr_noise_desi,#<-- the sampled RV noise from a gausian of std rverr_[survey]
        'rverr_via': rverr_via, #<-- the rv uncertainties
        'rverr_desi': rverr_desi, #<-- the rv uncertainties
        'pm_err_gaia': pm_err, #<-- pm uncertainty ( total / sqrt2 ), microarcsec/yr
        'rverr_via10hr':rverr_via_10hr,
        'v_gsr_via10hr':vgsr_noise_via_10hr
        }
    return noise_dict, acceptable_G_viamock

# %%

# if __name__=="__main__": #<-- i think these dictionaries should have _all_ the info I need, so will just run as a notebook, once which gives me the data I need for every "case"
print("rng prep")
rng = np.random.default_rng(seed=0)

#### load 12 Gyr feh=-2.0 isocshrone with artpop:
print("preparing CMD")
isocmd = artpop.fetch_mist_iso_cmd(
    log_age=np.log10(12e9),
    feh=-2.0,
    phot_system='UBVRIplus',
    #v_over_vcrit=0.0 #<-- idk
)
m0_grid, iso_table = noise.build_isochrone_table(isocmd) #<-- will do gaia bands + teff automatically; max_eep=POST_AGB_EEP removes post-AGB/WD (max_phase=5 does not on artpop)
min_m0, max_m0 = m0_grid[0], m0_grid[-1]


print("outside of loop -- loading info about simulation grid. ")
grid_info = paf.extended_grid_info(scratch=False) 
lm_colors, hm_colors, simcolors = paf.define_simcolors()
reordered_colors = hm_colors + lm_colors[::-1]
cc = reordered_colors[:-1]
prog_tab = Table.read(repo_path+'/data/FINAL_ics_nolmc.csv')

# ordering decided here. M3 is getting IGNORED :P
orbits = ['gd1','aau','pa5','jet','c19']
init_displacements = [
    grid_info.gd1_init_displacement, 
    grid_info.aau_init_displacement,
    grid_info.pa5_init_displacement,
    grid_info.jet_init_displacement,
    grid_info.c19_init_displacement]
masses = ['lm','hm']
rvirs = [0.75, 1.5, 3, 6]


def build_data_dict(orbit, prepared, catalog, rng):
    """
    everything after loading one sim: observed-frame coords, straightening, the percentile
    trims, isochrone photometry + noise, and catalog photometry + noise (once per trim).
    `prepared` is the (core, data_dict, CMdict, lumdict, inMW, trim) tuple from 
    simspect.prepare_nbody_data[_anycopy/_supplemental]; `catalog` is noise.load_gaia_catalog(orbit).
    draws on `rng` in the order described in the readme. returns data_dict, updated in place.
    """
    core, data_dict, CMdict, lumdict, inMW, trim = prepared
    t = catalog


    # print("getting stream coordinates")
    coords_obs, sf = simspect.streamframe_coords_observed(orbit, CMdict, prog_tab) #<-- i think i straight up never actually need these.
    distances = coords_obs.distance
    data_dict['coords_obs'] = coords_obs

    # ** this is always going to be centers of mass. gets returned as an immutible coordinate object, idk.
    coords_obs, sf = simspect.streamframe_coords_observed(orbit, CMdict, prog_tab)


    # print("getting m0s and types")
    stellar_types = lumdict['type']
    nonrem = stellar_types<10
    unbound = ~CMdict['in_rtid'] #<-- flag what's unbound from the cluster. 
    data_dict['unbound'] = unbound
    data_dict['nonrem'] = nonrem
    m0s = np.asarray(lumdict['m0_zams'], dtype=np.float64) #<-- use masses from beginning of simulations
    # L, R = lumdict['L'].to(u.Lsun), lumdict['R'].to(u.Rsun)
    # Teff = noise.get_Teff(R, L).to(u.K)

    # straightened coords. first with an orbit,
    # print("straightening coords")
    sc = simspect.straightened_obscoords_orbit_interp(orbit, CMdict, prog_tab) #<-- sc is returned as a DICTIONARY!


    # print("loading info about binaries")
    # straightened coords with primaries
    PM_treatment = 'CoM'#<-- DECISION ABOUT PROPER MOTIONS BEING MADE HERE!!! 'CoM' or 'primary
    sc_primaries = simspect.straightened_obscoords_orbit_interp(orbit, CMdict, prog_tab,
                                                                lumdict=lumdict,
                                                                PM_treatment=PM_treatment
                                                                )


    # print("trimming and saving criteria:")
    ### NEW scheme for trimming the stream just dropped, no 'inMW' necessary now.
    inMW_na = np.ones(len(sc['phi1']), dtype=bool) #<-- i don't actually want to do a "inMW" trim here. keep everything true but make the mask so functions downstream still work.
    trim_new = trim_obstream_percentile(sc)
    trim_new_primaries = trim_obstream_percentile(sc_primaries) # oops i actually do still care about this......
    data_dict['inMW_na'] = inMW_na
    data_dict['trim_new'] = trim_new
    data_dict['trim_new_primaries'] = trim_new_primaries


    # print("straightening with polynomial")
    sc_straighter = simspect.poly_straightening(sc, tc=[inMW_na, trim_new], degree=8) #<-- provide tc (trim criteria) so that the fitter doesn't lock to outliers but they're still included in the dataset. can exclude them later.
    sc_straighter_primaries = simspect.poly_straightening(sc_primaries, tc=[inMW_na, trim_new], degree=8) #<-- *not trim_new_primaries.





    ##### GETTING A HANDLE ON THE CM VS PRIMARY TREATMENT FOR WHAT PROPER MOTIONS 

    # use = unbound & trim_new
    # fig, ax = plt.subplots(figsize=[9,3])
    # ax.scatter(sc_straighter['phi1'][use], sc_straighter['v_gsr'][use], 
    #             c='k', s=.01)
    # ax.set_xlim(-20,20)

    #   THE BINARIES GET: 
    # fig, ax = plt.subplots()
    # nsin = data_dict['nsingles']

    # ## plot binaries
    # ts = trim_new[:nsin] #<-- note that the "trim" criteria with primary treatment will be different from the CM treatment and therefore also change depending on the PM treatment. 
    # tb = trim_new[nsin:] #<-- note that the "trim" criteria with primary treatment will be different from the CM treatment and therefore also change depending on the PM treatment. 

    # if PM_treatment=='primary':
    #     ax.set_title("binaries have instantaneous proper motion")
    # if PM_treatment=='CoM':
    #     ax.set_title("binaries have cm proper motion")
    # ax.scatter(sc_straighter_primaries['v_gsr'][nsin:][tb], sc_straighter_primaries['pm_phi2'][nsin:][tb],
    #            c='k', label='binaries')

    # ## plot singles
    # ax.scatter(sc_straighter_primaries['v_gsr'][:nsin][ts], sc_straighter_primaries['pm_phi2'][:nsin][ts],
    #            c='tomato', label='single stars')
    # ax.set_xlabel(r'$\Delta v_{\rm GSR}~[\rm km~s^{-1}]$')
    # ax.set_ylabel(r'$\Delta \mu_{\phi_2}~[\rm mas~yr^{-1}]$')
    # ax.set_ylim(-0.45, 0.45)
    # ax.set_xlim(-20,20)
    # ax.legend(loc='upper left', bbox_to_anchor=(1,1))

    # print("saving straightened coords")
    data_dict['sc_straighter'] = sc_straighter # <--- same length as coords_obs. 
    data_dict['sc_straighter_primaries'] = sc_straighter_primaries
    ###### get noise: 
    

    #   "rigorous" and solid way to get photometry by mapping zams masses to 
    #   a MIST isochrone:
    # print("isochrone-based photometry sampling")
    iso_phot, on_iso = noise.isochrone_photometry(m0s, m0_grid, iso_table)
    G  = iso_phot['Gaia_G_EDR3']
    BP = iso_phot['Gaia_BP_EDR3']
    RP = iso_phot['Gaia_RP_EDR3']
    log_Teff = iso_phot['log_Teff']
    BP_RP = BP-RP
    z = noise.gaia_g_to_lsst_z(G, BP_RP)


    mz = paf.m_from_M(z, dist=distances)
    mG = paf.m_from_M(G, dist=distances)


    alive = on_iso #<-- removes high mass things that are remnants; should already be removed by remnants cut tho? 
    acceptable_G_viamock = (mG>5) & (mG<30)
    data_dict['alive'] = alive
    data_dict['acceptable_G'] = acceptable_G_viamock

    photdict = {
        "G":G,
        "BP_RP":BP_RP,
        "z":z,
        'mG':mG,
        'mz':mz,
        'log_Teff':log_Teff
    }
    data_dict['phot'] = photdict #<-- add a bunch more numbers

    #### RV, POSITION, and PM errors
    # print("getting noise")
    noise_dict, _ = survey_noise(mG, mz, log_Teff, rng)
    data_dict['noise'] = noise_dict


    #------------------------------------------------------------#
    #   also want to save info using the updated                 #
    #   photometry protocol, i.e., matching to a                 #
    #   catalog.                                                 # 
    #------------------------------------------------------------#
    isotrack = noise.isochrone_cmd_track(isocmd) #<-- make a teff query-able track from the cmd. 
    # N_jarvis = 679 #<-- length of jarvis catalog. 
    N = len(t) # if orbit != 'gd1' else N_jarvis #<-- **going to impose this later!!! 

    # done twice: once with the CoM trim (keys as before) and once with the
    #   trim that includes binary orbital motion (keys get '_primaries'), so
    #   gmm.py can pick both the trim and the noise products with one suffix.
    #   CoM goes first so its noise draw on `rng` is the same as before.
    for trim, suffix in [(trim_new, ''), (trim_new_primaries, '_primaries')]:
        # filtering out bound/trimmed stars so we don't waste good photometry on them idk.
        #   NO velocity cut here: the |v_gsr| < 30 km/s on-track cut is made on the OBSERVED (noisy) velocities,
        #   per survey, after the noise draw below (ontrack_velocity_<survey>[_primaries]).
        cut = unbound & trim & nonrem
        iso_phot_use = {key:iso_phot[key][cut] for key in iso_phot.keys()} #<---- trim it down here maybe. same w distances eventually.
        distances_use = distances[cut]
        phot_cheating, matched_flag = noise.assign_photometry_from_catalog(iso_phot_use,
                                                                           distances_use,
                                                                           catalog=t,
                                                                           track=isotrack,
                                                                           N=N)

        # placeholder dictionary with all the keys but empty arrays
        full_phot_dict = {
            k:np.full(len(photdict['G']), fill_value=np.nan) for k in phot_cheating.keys()
        }

        ### go throught and replace all of the filled nans with the matched values:
        for key in phot_cheating.keys():
            full_phot_dict[key][cut] = phot_cheating[key]

        data_dict['catalog_photometry'+suffix] = full_phot_dict
        data_dict['cut_for_catalog_photometry'+suffix] = cut
        data_dict['matched_to_catalog_photometry'+suffix] = matched_flag  #<-- length determined after catalog photometry (cut.sum()).

        ### THEN get the noise based on fudged stellar population.
        noise_dict_cat, _ = survey_noise(full_phot_dict['mG'], full_phot_dict['mz'], full_phot_dict['log_Teff'], rng)
        data_dict['noise_catalog_photometry'+suffix] = noise_dict_cat

        ### the on-track velocity cut, consistent w jarvis+26: keep only stars whose OBSERVED v_gsr (true residual
        #   about the track + this survey's single-epoch noise draw) is within 30 km/s of the stream track.
        #   one mask per survey, since each has its own noise draw. CoM v_gsr for '', the primary's for '_primaries'.
        #   NaN noise (no error for that survey) -> False.
        #   (this is the velocity part only. the full selection, including the rest of the Jarvis+26 on-track cuts
        #   for DESI (|phi2| < 6 deg, |pm| < 2 mas/yr on the observed residuals) and keeping a random 608 of those that
        #   pass, is gmm.noisy_selection, made from the residuals + this noise draw at fit time.)
        vgsrs = data_dict['sc_straighter'+suffix]['v_gsr']
        for survey in ['desi', 'via', 'via10hr']:
            with np.errstate(invalid='ignore'):
                data_dict['ontrack_velocity_'+survey+suffix] = np.abs(vgsrs + noise_dict_cat['v_gsr_'+survey]) < 30.0
    return data_dict

datapath='/n/netscratch/conroy_lab/Lab/amphillips/p27_data_dicts/' #<-- dump everything in scratch until I figure out how large the files will be all together...
def dump_data_dict(data_dict, name, rvir):
    """pickle to <datapath>/<name>_<rvir:.2f>.pickle. name is the orbit for the grid, the sim name for supplemental sims."""
    with open(datapath+'%s_%.2f.pickle'%(name, rvir), 'wb') as handle:
        pickle.dump(data_dict, handle, protocol=pickle.HIGHEST_PROTOCOL)


### which sims to (re)make: the main grid, the supplemental sims (simspect.supplemental_sims), or both.
#   parse_known_args so this still runs as a notebook (default 'all').
parser = argparse.ArgumentParser()
parser.add_argument('--which', choices=['all', 'grid', 'supplemental','jarvis'], default='all')
# supplemental sims only: which sims and which copies. copy 0 -> <sim>_<rvir>.pickle, copy k -> <sim>_copy<k>_<rvir>.pickle
parser.add_argument('--sims', nargs='+', default=list(simspect.supplemental_sims))
parser.add_argument('--copies', nargs='+', type=int, default=[0])
args, _ = parser.parse_known_args()

if args.which in ['all', 'grid']:
    print("beginning loop...")
    for ii, orbit in enumerate(orbits): #<--- this i can do later i think. 
        # if orbit !='gd1': #<-- hello me coming back and redoing this later..
        #     continue

        if orbit !='aau':
            copy_options = [0,1,2,3,4] #<-- order in which to try out copies. in practice there are <=5x copies per sim.
        else:
            copy_options = [4,3,2,1,0] #<-- a misbehaving copy of AAU.... 

        mass_index = 1 # <-- HIGH mass stellar population... should maximize cocoon contributions from stellar evolution-related kicks i think, and also in general give us clusters that dissolve more quickly (ie more stars to work with in the stream)

        pr = prog_tab[prog_tab['name']==orbit] #<-- prog row
        disp = [pr['x'][0], pr['y'][0], pr['z'][0], pr['vx'][0], pr['vy'][0], pr['vz'][0]]
        orbit_obj = paf.integrate_prog_orbit(disp, steps=10000, dt=1*u.Myr)

        peri = orbit_obj.pericenter().to(u.kpc).value
        apo = orbit_obj.apocenter().to(u.kpc).value


        x,y,z = disp[:3]
        r = np.sqrt(x**2 + y**2 + z**2)

        orbital_phase = (r - peri) / (apo - peri)

        # if orbital_phase<0.5:
        #     tidal_boundary = 2.0 #<-- if we're closer to pericenter, make the tidal boundary 2 rtid since things will be recaptured. this would be gd1 and jet.
        #     print("orbital phase = ", orbital_phase, "; using boundary of %.1f rtid"%tidal_boundary)

        # if orbital_phase>0.5:
        #     tidal_boundary = 1.0
        # if orbital_phase>1:
        #     print("something's wrong dawg")

        ### actually, determining that I always want to 
        # cut at 2x the tidal radius to completely remove the progenitor. 
        # will just have to deal with the fact that AAU is messed up :/ 
        tidal_boundary = 2.0

        print(orbit)#, ": orbital phase = ", orbital_phase, "; using boundary of %.1f rtid"%tidal_boundary) #<--- init orbital phase, not actually what i want to use!!
        t = noise.load_gaia_catalog(orbit)


        for rvir_index in tqdm(range(4)):
            # if rvir_index!=0:
            #     continue
            # print(rvir_index)


            # print("loading data")
            (core, data_dict, CMdict, lumdict, inMW, trim), path, apo, age, init_displacement, copy = \
                simspect.prepare_nbody_data_anycopy(
                    orbit, stellar_pop=masses[mass_index], rvir_index=rvir_index, copies=copy_options,
                    include_photometry=False, N_rtid_boundary = tidal_boundary, #<--- not sure what i'm going to use for tthis: 
                    verbose=False #<-- just prints which copy
                )
            data_dict = build_data_dict(orbit, (core, data_dict, CMdict, lumdict, inMW, trim), t, rng)
            dump_data_dict(data_dict, orbit, rvirs[rvir_index])

#### SUPPLEMENTAL SIMS: copy 0 by default (--sims, --copies). same pipeline (and 2 rtid boundary) as the grid.
if args.which in ['all', 'supplemental']:
    print("supplemental sims...")
    for sim in args.sims:
        sim_info = simspect.supplemental_sims[sim]
        orbit = sim_info['orbit']
        for copy in args.copies:
            rng_supplemental = np.random.default_rng(seed=42) #<-- own generator per sim/copy, so its noise draw doesn't depend on what ran before it.
            prepared, path, apo, age, init_displacement, copy = simspect.prepare_nbody_data_supplemental(
                sim, copies=[copy], include_photometry=False, N_rtid_boundary=2.0, verbose=True
            )
            data_dict = build_data_dict(orbit, prepared, noise.load_gaia_catalog(orbit), rng_supplemental)
            dump_data_dict(data_dict, sim if copy==0 else sim+"_copy%i"%copy, sim_info['rvir'])


if args.which in ['all','jarvis']:
    print("jarvis+26 data")
    # also making a data_dict for the jarvis table so that I can run my fit on that data and 
    # make sure i get consitent-ish parameters. 
    t_jarvis = Table.read(repo_path+"/data/jarvis26_Table7.fits", format='fits')
    # gd1_tracks = Table.read(repo_path+"/data/jarvis26_table3.fits", format='fits') #<-- don't need this, just want distances. 
    t_jarvis['P_CONTAMINANT'] = 1-(t_jarvis['P_THIN']+t_jarvis['P_COCOON'])
    sel = t_jarvis['P_CONTAMINANT']<0.5

    phi1_jarvis = np.array([-90, -70, -50, -35, -20, 0, 25, 40]) * u.degree
    d_jarvis = np.array([9.12, 8.32, 7.76, 7.59, 8.32, 9.77, 14.45, 19.95]) * u.kpc
    distance_spline = CubicSpline(phi1_jarvis.to(u.degree).value, d_jarvis.to(u.kpc).value)

    t_jarvis['dkpc_from_track'] = distance_spline(t_jarvis['phi1'])

    def v_from_pm(pm_mas_yr, d_kpc): #<-- translating proper motions -> transverse velocities with the distance track. a little hand-wavey.
        v = pm_mas_yr*(u.mas/u.yr).to(u.radian/u.s) * d_kpc*(u.kpc).to(u.km)
        return v


    t_jarvis['v_phi1'] = v_from_pm(t_jarvis['DELTA_PM_PHI1'], t_jarvis['dkpc_from_track'])
    t_jarvis['v_phi1_err'] = v_from_pm(t_jarvis['PM_PHI1_ERR'], t_jarvis['dkpc_from_track'])

    t_jarvis['v_phi2'] = v_from_pm(t_jarvis['DELTA_PM_PHI2'], t_jarvis['dkpc_from_track'])
    t_jarvis['v_phi2_err'] = v_from_pm(t_jarvis['PM_PHI2_ERR'], t_jarvis['dkpc_from_track'])

    sc_jarvis = {
        "phi1":np.asarray(t_jarvis['phi1']),
        "phi2":np.asarray(t_jarvis['DELTA_PHI2']),
        "pm_phi1":np.asarray(t_jarvis['DELTA_PM_PHI1']),
        "pm_phi2":np.asarray(t_jarvis['DELTA_PM_PHI2']),
        "v_gsr":np.asarray(t_jarvis['DELTA_VGSR']),
        "v_phi1":np.asarray(t_jarvis['v_phi1']),
        "v_phi2":np.asarray(t_jarvis['v_phi2'])
    }

    ### 1 sd uncertainties, NOT a noise draw (the data are real, so they already contain the noise).
    #   same keys as sc_jarvis; gmm.py hands these to the likelihood as x_err.
    errors_jarvis = {
        "phi1":np.zeros(len(t_jarvis)), # ra/dec errors aren't provided; hopefully this is okay... 
        "phi2":np.zeros(len(t_jarvis)), # ra/dec errors aren't provided; hopefully this is okay... 
        "pm_phi1":np.asarray(t_jarvis['PM_PHI1_ERR']),
        "pm_phi2":np.asarray(t_jarvis['PM_PHI2_ERR']),
        "v_gsr":np.asarray(t_jarvis['V_ERR']),
        "v_phi1":np.asarray(t_jarvis['v_phi1_err']),
        "v_phi2":np.asarray(t_jarvis['v_phi2_err'])
    }


    data_dict_jarvis = {"sc_straighter":sc_jarvis, "errors":errors_jarvis} #<-- sc_straighter matches the n-body pickles' key
    data_dict_jarvis['p_contam'] = t_jarvis['P_CONTAMINANT']

    filename = "/n/netscratch/conroy_lab/Lab/amphillips/p27_data_dicts/jarvis26.pickle"
    with open(filename, 'wb') as handle:
            pickle.dump(data_dict_jarvis, handle, protocol=pickle.HIGHEST_PROTOCOL)

    # %%