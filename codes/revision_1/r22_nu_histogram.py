"""R2.2: distribution of Vp/Vs and Poisson's ratio used in the variable-nu test (amplified power-law model).
Uses the DeShon et al. (2006) tomography nodes (mesh independent), z <= 0, and the same formulas as
utils.build_poisson_ratio_hull(scaling='powerlaw', contrast_factor=2.5, clip=(0.05, 0.45)).
Style follows plt_1Dmodel_profile.ipynb (Figure S2).
usage: python r22_nu_histogram.py
"""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

veldir = '/home/staff/chao/SSEinv/Nicoya/DeShon_2006GJI/'
outdir = '/home/staff/chao/SSEinv/Nicoya/codes/revision_1/'
c_amp, clip = 2.5, (0.05, 0.45)

vel3d = pd.read_csv(veldir + 'DeShon2006_3Dmodel.csv', sep=',')
vel3d = vel3d[vel3d['z'] >= 0].reset_index(drop=True)      # same subset as the inversions (z <= 0 after the sign flip)
vel1d = pd.read_csv(veldir + 'DeShon2006_1Dmodel.csv', sep=r'\s+', skiprows=1, names=['z', 'vp', 'vs', 'vp_vs_ratio'])
r1 = float(vel1d['vp_vs_ratio'].iloc[0]); assert vel1d['vp_vs_ratio'].nunique() == 1


def nu_of_r(r):
    return (r**2 - 2.) / (2.*(r**2 - 1.))


nu_bar = nu_of_r(r1)
r = vel3d['vp_vs_ratio'].values
depth = vel3d['z'].values                                   # km, positive down
pert = np.abs(r - r1) > 1e-6
r_amp = r1 * (r / r1)**c_amp
nu_orig = nu_of_r(r)
nu_raw = nu_of_r(r_amp)
nu_amp = np.clip(nu_raw, *clip)
n_all, n_pert = len(r), pert.sum()
n_clip = int(np.sum((nu_raw < clip[0]) | (nu_raw > clip[1])))
print(f"nodes {n_all}, perturbed {n_pert} ({100*n_pert/n_all:.1f}%), clipped nodes {n_clip}")
print(f"r {r[pert].min():.3f}-{r[pert].max():.3f}; r' {r_amp[pert].min():.3f}-{r_amp[pert].max():.3f}")
print(f"nu(orig) {nu_orig[pert].min():.3f}-{nu_orig[pert].max():.3f}; nu(amp, unclipped) {nu_raw[pert].min():.3f}-{nu_raw[pert].max():.3f}; "
      f"nu_bar {nu_bar:.4f}")

panel_labels = ["(a)", "(b)", "(c)"]
c_orig, c_amp_col = 'gray', 'steelblue'
fig, axes = plt.subplots(1, 3, figsize=(11, 4.2))
fig.subplots_adjust(wspace=0.28)


def label(ax, k):
    ax.text(0.98, 0.92, panel_labels[k], transform=ax.transAxes, fontsize=14, fontweight="bold",
            fontname="Nimbus Sans", color='k', ha='right', va='bottom')


# (a) Vp/Vs
ax = axes[0]
bins = np.arange(1.35, 2.16, 0.02)
ax.hist(r[pert], bins=bins, color=c_orig, alpha=0.6, edgecolor='white', label="Tomography")
ax.hist(r_amp[pert], bins=bins, color=c_amp_col, alpha=0.6, edgecolor='white', label=f"Amplified ($\\times${c_amp})")
ax.axvline(r1, color='k', lw=1.8, label=f"1D ({r1:.2f})")
ax.set_xlabel("$V_p/V_s$", fontsize=11); ax.set_ylabel("Number of tomography nodes", fontsize=11)
ax.set_xlim(1.35, 2.15); ax.set_ylim(0, 440)
ax.xaxis.set_major_locator(ticker.MultipleLocator(0.1)); ax.xaxis.set_minor_locator(ticker.MultipleLocator(0.05))
ax.grid(True, which='major', ls='--', alpha=0.4)
ax.legend(fontsize=9, loc='upper left', framealpha=0.9, edgecolor='0.7', handlelength=1.2)
label(ax, 0)

# (b) Poisson's ratio
ax = axes[1]
bins = np.arange(0.0, 0.401, 0.01)
ax.hist(nu_orig[pert], bins=bins, color=c_orig, alpha=0.6, edgecolor='white', label="Tomography")
ax.hist(nu_amp[pert], bins=bins, color=c_amp_col, alpha=0.6, edgecolor='white', label=f"Amplified ($\\times${c_amp})")
ax.axvline(nu_bar, color='k', lw=1.8, label=fr"$\bar\nu$ = {nu_bar:.3f}")
ax.axvline(0.25, color='firebrick', lw=1.5, ls='-', label=r"$\nu$ = 0.25")
ax.axvline(clip[0], color='firebrick', lw=1.2, ls='--', label=f"Clip at {clip[0]}")
ax.set_xlabel(r"Poisson's ratio $\nu$", fontsize=11); ax.set_ylabel("Number of tomography nodes", fontsize=11)
ax.set_xlim(0.0, 0.40); ax.set_ylim(0, 440)
ax.xaxis.set_major_locator(ticker.MultipleLocator(0.05)); ax.xaxis.set_minor_locator(ticker.MultipleLocator(0.01))
ax.grid(True, which='major', ls='--', alpha=0.4)
ax.legend(fontsize=9, loc='upper left', framealpha=0.9, edgecolor='0.7', handlelength=1.2)
ax.annotate(f"{n_clip} nodes clipped\nat {clip[0]}", xy=(clip[0], 15), xytext=(0.075, 120), fontsize=9,
            color='firebrick', ha='left', va='bottom', arrowprops=dict(arrowstyle='->', color='firebrick', lw=1))
label(ax, 1)

# (c) nu vs depth
ax = axes[2]
dmax = 60
ax.scatter(nu_orig[pert], depth[pert], color=c_orig, s=10, alpha=0.5, linewidths=0, zorder=1, label="Tomography")
ax.scatter(nu_amp[pert], depth[pert], color=c_amp_col, s=10, alpha=0.5, linewidths=0, zorder=1, label=f"Amplified ($\\times${c_amp})")
ax.axvline(nu_bar, color='k', lw=1.8, zorder=2, label=fr"$\bar\nu$ = {nu_bar:.3f}")
ax.axvline(0.25, color='firebrick', lw=1.5, zorder=2, label=r"$\nu$ = 0.25")
ax.set_xlabel(r"Poisson's ratio $\nu$", fontsize=11); ax.set_ylabel("Depth (km)", fontsize=11)
ax.set_xlim(0.0, 0.40); ax.set_ylim(dmax, 0)
ax.xaxis.set_major_locator(ticker.MultipleLocator(0.05)); ax.xaxis.set_minor_locator(ticker.MultipleLocator(0.01))
ax.yaxis.set_major_locator(ticker.MultipleLocator(10)); ax.yaxis.set_minor_locator(ticker.MultipleLocator(5))
ax.grid(True, which='major', ls='--', alpha=0.4)
ax.legend(fontsize=9, loc='lower left', framealpha=0.9, edgecolor='0.7', markerscale=2, handlelength=1.2)
label(ax, 2)

fig.suptitle(f"Poisson's ratio from the DeShon et al. (2006) $V_p/V_s$ model: perturbed nodes only "
             f"(n = {n_pert} of {n_all}; {100*(n_all-n_pert)/n_all:.0f}% equal the 1D value)", fontsize=12, y=0.99)
plt.tight_layout()
fig.savefig(outdir + 'r22_nu_histogram.pdf', bbox_inches='tight')
fig.savefig(outdir + 'r22_nu_histogram.png', dpi=200, bbox_inches='tight')
print("saved")
