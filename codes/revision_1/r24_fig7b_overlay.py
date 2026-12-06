# R2.4 (part 2): overlay the tomography-perturbed nodes on the 3D-H difference field of Fig. 7b (irregular interface).
# Difference field = |slip|(ampl. 3D inversion) - |slip|(H inversion), synthetic data from the amplified 3D model,
# nearest saved run to Fig. 7b (range here -0.11..0.19 vs -0.10..0.20 in the figure).
import pandas as pd, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
res = "/home/staff/chao/SSEinv/Nicoya/syn_slip/"; veldir = "/home/staff/chao/SSEinv/Nicoya/DeShon_2006GJI/"
outdir = "/home/staff/chao/SSEinv/Nicoya/codes/revision_1/"
def ckm2LLd(xx, yy, lon0, lat0, rot):
    R = 6378137.0; ff = 1 / 298.257; r = R * (1 - ff * np.sin(np.radians(lat0))**2); mpd = r * np.pi / 180
    c, s = np.cos(np.radians(rot)), np.sin(np.radians(rot)); xr = xx * c + yy * s; yr = -xx * s + yy * c
    return lon0 + xr / (mpd * np.cos(np.radians(lat0))), lat0 + yr / mpd
km2m = 1e3; lon0, lat0, rot, x0, y0 = -84, 7, 45, 130e3, 350e3
loc = pd.read_csv(res + 'fault_geometry_nicoyaCKden_une_sm.txt', sep=r'\s+', skiprows=lambda x: x % 3 != 1, names=['xf', 'yf', 'zf']) / km2m
loc['lon'], loc['lat'] = ckm2LLd(loc.xf * km2m + x0, loc.yf * km2m + y0, lon0, lat0, -rot)
base = 'm_s_fault_nicoyaCKden_une_sm_stripe_x0_y-45_lx80_dx35_rot0_ms0.0785_az45_pou_DeShon3D_ref1D_2_hull_CG2_synlockbd_azbd_w945390_gs2.5e+02_ds2.5e-07_'
L = lambda f: np.sqrt((pd.read_csv(res + f, sep=r'\s+', header=None)**2).sum(axis=1)) / 0.0785
d = (L(base + 'DeShon3D_ref1D_2_hull_CG2.txt') - L(base + 'mul40u40.txt')).values
print('diff range %.3f %.3f' % (d.min(), d.max()), ' n fault vertices', len(d))

v = pd.read_csv(veldir + 'DeShon2006_3Dmodel.csv'); o = pd.read_csv(veldir + 'DeShon2006_1Dmodel.csv', sep=r'\s+', skiprows=1, names=['z', 'vp1', 'vs1', 'vpvs1'])
m = v.merge(o, on='z'); m['pert'] = ((m.vp / m.vp1 - 1).abs() > 2e-3) | ((m.vp_vs_ratio / m.vpvs1 - 1).abs() > 2e-3)
m = m[(m.z >= 0) & (m.z <= 65)]
# columns (lon, lat) of tomography nodes; for each fault vertex take nodes within 0.15 deg and above the fault (+10 km)
tree = cKDTree(m[['lon', 'lat']].values)
frac = np.full(len(d), np.nan)
for i in np.where(d >= 0.10)[0]:
    idx = tree.query_ball_point([loc.lon[i], loc.lat[i]], 0.15)
    sub = m.iloc[idx]; sub = sub[sub.z <= -loc.zf[i] + 10]
    if len(sub): frac[i] = sub.pert.mean()
# reference: same metric for all fault vertices beneath the peninsula window
ref = np.full(len(d), np.nan)
pen = (loc.lon.between(-86.0, -84.8)) & (loc.lat.between(9.6, 10.7))
for i in np.where(pen)[0][::5]:
    idx = tree.query_ball_point([loc.lon[i], loc.lat[i]], 0.15)
    sub = m.iloc[idx]; sub = sub[sub.z <= -loc.zf[i] + 10]
    if len(sub): ref[i] = sub.pert.mean()
print('reference, fault vertices beneath the peninsula window: mean perturbed fraction %.2f (n=%d)' % (np.nanmean(ref), np.isfinite(ref).sum()))
hi = d >= 0.10
circ = (loc.lon.between(-86.75, -85.7)) & (loc.lat.between(9.8, 10.85))
print('fault vertices with 3D-H >= 0.10: %d' % hi.sum())
print('  inside circled area: %d, mean perturbed fraction of nearby nodes %.2f' % ((hi & circ).sum(), np.nanmean(frac[hi & circ])))
print('  strongest (>=0.15): %d, mean perturbed fraction %.2f' % ((d >= 0.15).sum(), np.nanmean(frac[d >= 0.15])))
for lo, hi_ in [(-86.75, -86.2), (-86.2, -85.7)]:
    s = hi & circ & loc.lon.between(lo, hi_)
    print('  circled area, lon %.2f..%.2f: %d vertices, mean perturbed fraction %.2f' % (lo, hi_, s.sum(), np.nanmean(frac[s])))

fig, ax = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
for a, z in zip(ax, [13, 20]):
    sc = a.scatter(loc.lon, loc.lat, c=d, s=6, cmap='RdBu', vmin=-.2, vmax=.2)
    dd = m[m.z == z]
    a.scatter(dd.lon[dd.pert], dd.lat[dd.pert], s=38, facecolor='none', edgecolor='k', lw=.8, marker='s', label='tomography perturbed (z=%d km)' % z)
    th = np.linspace(0, 2 * np.pi, 100); a.plot(-86.22 + 0.52 * np.cos(th), 10.33 + 0.52 * np.sin(th), 'm-', lw=2, label='circled area (approx.)')
    a.set_xlim(-87.2, -84.4); a.set_ylim(8.75, 11.25); a.legend(loc='lower right', fontsize=8); a.set_title('3D-H on the fault; nodes at %d km' % z)
plt.colorbar(sc, ax=ax[-1], label='3D - H locking ratio'); plt.tight_layout(); plt.savefig(outdir + 'r24_fig7b_overlay.png', dpi=100)


# ---- final scope (Chao's circle, SE edge trimmed): dark-blue part of the circle, i.e. 3D-H deeper than cyan
def in_circ(lon, lat): return ((lon + 86.22) / 0.52)**2 + ((lat - 10.31) / 0.51)**2 <= 1
from scipy.spatial import ConvexHull
circ_sel = in_circ(loc.lon.values, loc.lat.values)
print('--- target region = circle & 3D-H >= thr (dark blue); perturbed fraction = nodes within 0.15 deg and above the fault + 10 km')
for thr in [0.08, 0.10, 0.12, 0.15]:
    sel = circ_sel & (d >= thr)
    fr = np.full(len(d), np.nan)
    for i_ in np.where(sel)[0]:
        idx = tree.query_ball_point([loc.lon[i_], loc.lat[i_]], 0.15); sub = m.iloc[idx]; sub = sub[sub.z <= -loc.zf[i_] + 10]
        if len(sub): fr[i_] = sub.pert.mean()
    # also: share of those vertices whose nearby nodes are all unperturbed / mostly (<= 20%) unperturbed
    print('thr %.2f: %3d vertices, lon %.2f..%.2f, lat %.2f..%.2f, depth %.0f..%.0f km, mean perturbed frac %.2f, frac of vertices with <=20%% perturbed %.2f' % (
        thr, sel.sum(), loc.lon[sel].min(), loc.lon[sel].max(), loc.lat[sel].min(), loc.lat[sel].max(), -loc.zf[sel].max(), -loc.zf[sel].min(),
        np.nanmean(fr), np.nanmean(fr[sel] <= 0.2)))
sel = circ_sel & (d >= 0.10)
fig, ax = plt.subplots(1, 1, figsize=(8.5, 7.5))
sc = ax.scatter(loc.lon, loc.lat, c=d, s=7, cmap='RdBu', vmin=-.2, vmax=.2)
dd = m[m.z == 20]
ax.scatter(dd.lon[dd.pert], dd.lat[dd.pert], s=40, facecolor='none', edgecolor='k', lw=.8, marker='s', label='tomography perturbed (20 km)')
th = np.linspace(0, 2 * np.pi, 200); ax.plot(-86.22 + 0.52 * np.cos(th), 10.31 + 0.51 * np.sin(th), 'm--', lw=1.5, label='circled region (rough)')
pts = np.c_[loc.lon[sel], loc.lat[sel]]; h = ConvexHull(pts); hp = np.r_[h.vertices, h.vertices[0]]
ax.plot(pts[hp, 0], pts[hp, 1], 'g-', lw=2.5, label='target: circle & 3D-H >= 0.10')
ax.set_xlim(-87.2, -84.4); ax.set_ylim(8.75, 11.25); ax.set_aspect(1 / np.cos(np.radians(10.0)))  # map view: 1 deg lon = cos(lat) deg lat
ax.legend(loc='lower right', fontsize=8); ax.set_title('Target region for the R2.4 check')
plt.colorbar(sc, label='3D - H locking ratio'); plt.tight_layout(); plt.savefig(outdir + 'r24_scope_compare.png', dpi=100)
