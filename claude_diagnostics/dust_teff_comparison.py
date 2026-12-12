#--------------------------------------------------------------#
#  what the SFD dust correction does to the catalog Teffs      #
#  (BPW25 GD-1 members; noise.deredden_gaia_catalog)           #
#--------------------------------------------------------------#
# log Teff from noise.Teff_from_gaia_color_temp_relation on the observed BP-RP
# vs on the dereddened (BP-RP)_0, for every star of the catalog (no N-body
# involved). also prints what that does to the Via RV errors.
# %%
import sys
repo_path = "/n/home02/amphillips/p27_nbody"
script_path = repo_path+"/scripts"
sys.path.append(repo_path)
sys.path.append(script_path)

import numpy as np
import matplotlib.pyplot as plt
import artpop
import noise

plt.style.use(script_path+'/vedant.mplstyle')
plot_path = repo_path+"/plots/"

orbit = 'gd1'
color_obs = '#f47230'   #<-- observed colour (orange)
color_dered = '#257de0' #<-- dereddened (blue)

# %%
### the catalog, with the extinction columns, and the isochrone track
cat = noise.load_gaia_catalog(orbit, deredden=True)
isocmd = artpop.fetch_mist_iso_cmd(log_age=np.log10(12e9), feh=-2.0, phot_system='UBVRIplus') #<-- same call as final_datasets.py
track = noise.isochrone_cmd_track(isocmd)

bp_rp = np.ma.filled(np.ma.asarray(cat['bp_rp'], dtype=float), np.nan)
G = np.ma.filled(np.ma.asarray(cat['phot_g_mean_mag'], dtype=float), np.nan)
logT_obs = noise.Teff_from_gaia_color_temp_relation(track, bp_rp)
logT_dered = noise.Teff_from_gaia_color_temp_relation(track, np.asarray(cat['bp_rp0']))
T_obs, T_dered = 10**logT_obs, 10**logT_dered
dT = T_dered - T_obs
ebv = np.asarray(cat['ebv_sfd'])
both = np.isfinite(T_obs) & np.isfinite(T_dered)

print(f'{orbit}: {len(cat)} stars, {both.sum()} with a Teff both ways '
      f'(NaN: {(~np.isfinite(T_obs)).sum()} observed, {(~np.isfinite(T_dered)).sum()} dereddened)')
print('E(B-V)_SFD  median %.3f, 95%% %.3f, max %.3f'%(np.median(ebv), np.percentile(ebv, 95), ebv.max()))
print('A_G         median %.3f, 95%% %.3f, max %.3f'%tuple(np.percentile(cat['A_G'], [50, 95, 100])))
print('E(BP-RP)    median %.3f, 95%% %.3f, max %.3f'%tuple(np.percentile(bp_rp - cat['bp_rp0'], [50, 95, 100])))
print('Teff obs    median %.0f K, dereddened %.0f K'%(np.nanmedian(T_obs), np.nanmedian(T_dered)))
print('dTeff [K]   median %.0f, 5-95%% %.0f-%.0f, max %.0f'%(np.median(dT[both]), *np.percentile(dT[both], [5, 95]), dT[both].max()))
print('dlogTeff    median %.4f, max %.4f'%(np.median((logT_dered-logT_obs)[both]), (logT_dered-logT_obs)[both].max()))

### what that does to the Via 1 hr RV errors (observed G either way: the S/N is set by the extincted flux)
ok = both & (G > 5) & (G < 30)
via_obs = noise.via_RVerr(G=G[ok], feh=-2.0, log_Teff=logT_obs[ok], exptime_s=3600, nexp=1)
via_dered = noise.via_RVerr(G=G[ok], feh=-2.0, log_Teff=logT_dered[ok], exptime_s=3600, nexp=1)
ratio = via_dered/via_obs
print('Via rverr dereddened/observed: median %.3f, 5-95%% %.3f-%.3f, min %.3f'%(np.median(ratio), *np.percentile(ratio, [5, 95]), ratio.min()))
print('Via rverr median %.3f -> %.3f km/s'%(np.median(via_obs), np.median(via_dered)))

### ranking: the DESI stars are the brightest 679 in observed G, the catalog is matched to the N-body by dereddened G
n_desi = 679
top_obs = set(np.argsort(G)[:n_desi])
top_dered = set(np.argsort(np.asarray(cat['phot_g_mean_mag0']))[:n_desi])
rank_obs = np.argsort(np.argsort(G))
rank_dered = np.argsort(np.argsort(np.asarray(cat['phot_g_mean_mag0'])))
print(f'brightest {n_desi}: {len(top_obs & top_dered)} in common between observed and dereddened G')
print('|rank change| median %.0f, 95%% %.0f, max %.0f'%tuple(np.percentile(np.abs(rank_obs - rank_dered), [50, 95, 100])))

# %%
### FIGURE: Teff distribution both ways (left), and the shift per star vs E(B-V) (right). two square panels.
fig, axs = plt.subplots(1, 2, figsize=(16, 7.5), gridspec_kw={'wspace': 0.3})

ax = axs[0]
bins = np.arange(np.floor(np.nanmin([T_obs, T_dered])/50)*50, np.nanmax([T_obs, T_dered]) + 50, 50)
ax.hist(T_dered[np.isfinite(T_dered)], bins=bins, color=color_dered, alpha=0.5,
        label='dereddened (SFD)')
ax.hist(T_obs[np.isfinite(T_obs)], bins=bins, histtype='step', color=color_obs, lw=2,
        label='observed colour')
for T, c in [(T_obs, color_obs), (T_dered, color_dered)]:
    ax.axvline(np.nanmedian(T), color=c, ls='--', lw=2)
ax.set_xlabel(r'$T_{\rm eff}$ [K]')
ax.set_ylabel('stars')
ax.set_ylim(0, ax.get_ylim()[1]*1.25) #<-- headroom for the legend
ax.legend(loc='upper left', frameon=False)
ax.set_title('GD-1 (BPW25), %i stars'%len(cat))

ax = axs[1]
ax.scatter(ebv[both], dT[both], s=12, color=color_dered, alpha=0.6, lw=0)
ax.axhline(0, color='0.6', lw=1)
ax.set_xscale('log')
ax.set_xlabel(r'$E(B-V)_{\rm SFD}$')
ax.set_ylabel(r'$T_{\rm eff,\,dereddened} - T_{\rm eff,\,observed}$ [K]')
ax.set_title(r'median $\Delta T_{\rm eff}$ = %.0f K'%np.median(dT[both]))

fig.savefig(plot_path+'%s_teff_dereddening.pdf'%orbit)
plt.show()

# %%
