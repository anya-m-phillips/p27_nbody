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
#     - rejecting RV-variable stars, Via errors, every star with a ~5 yr second epoch (appendix.py section B,
#       f_repeat = 1): the median and sum_q percentiles over appendix.py B4's 50 RV-noise redraws.
#     - the truth: std of the noiseless CoM v_gsr of that same Via sample (B4's S_true; one number for the whole
#       stream, not per phi1 bin).
# reads only the three tables above, no pickles. output: plots/dispersion_summary.pdf

# %%
import numpy as np
from astropy.table import Table
import matplotlib.pyplot as plt

repo_path = "/n/home02/amphillips/p27_nbody"
script_path = repo_path+"/scripts"
plt.style.use(script_path+'/vedant.mplstyle')

plot_path = repo_path+"/paper/plots/"
jake_samples_path = repo_path+"/data/jake_samples/"
resamp_dir = repo_path+"/data/noise_resampling/" #<------- THIS IS OK FOR DESI-LIKE STUFF BUT NOT NECESSARILY VIA YET

# %%
#=====================================================================#
#   settings + literature values                                     #
#=====================================================================#
sum_rvir = 3                 #<-- [pc] the samples exist for 0.75 and 3
sum_q = (16, 84)             #<-- percentiles for our error bars (pooled NUTS samples; B4's noise redraws)
show_truth_line = True       #<-- dotted horizontal line at the truth across our cases
flag_file = resamp_dir+"via_noise_flag_avg_frepeat1_resampled_n50_dt5yr_sd0.5yr.fits" #<-- appendix.py B4's output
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

# rejecting variables (Via, f_repeat = 1) and the truth
t_flag = Table.read(flag_file, format='fits')
assert t_flag.meta['SURVEY'] == 'via' and t_flag.meta['SBMODE'] == 'flag' and np.isclose(t_flag.meta['FREPEAT'], 1.0)
t_flag = t_flag[np.isclose(t_flag['Rvir0'], sum_rvir)]
assert len(t_flag) > 0, "no rvir0 = %g rows in %s" % (sum_rvir, flag_file)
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
print("rejecting variables (Via, f_repeat = 1): %.3f -%.3f +%.3f km/s over %i noise draws; scan's own draw %.3f;"
      " %i stars, %i-%i kept"
      % (*flag_ours, len(t_flag), t_flag['S_vgsr_scan'][0], t_flag['N_obs'][0], t_flag['N_fit'].min(),
         t_flag['N_fit'].max()))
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
