"""R2.2 (reply to T. Becker): why is the Poisson's ratio effect small compared with the shear modulus effect?
No PDE solve. Uses the DeShon et al. (2006) tomography nodes (mesh independent, z <= 0 as in the inversions) and compares, in the
volume that the stations sample (nodes within R_STA of a station, depth <= Z_MAX), the size, sign mix and spatial scale of
  (a) the shear-modulus anomaly dln(mu), original (x1) and amplified (x2.5, linear in the mu anomaly as scale_shear_modulus_by_1d),
  (b) the Poisson's ratio anomaly dnu = nu(r') - nu_bar, r' = r_1D (r/r_1D)^c, clipped to [0.05, 0.45] (the amp_nuPL / H_nuPL field).
The effective sensitivity of the station displacements to nu is taken from the fixed-slip forward audit
(audit_nu/fwd_ori_nu025.txt -> fwd_ori_nu0269.txt) and compared with the analytic 1/(1 - nu_bar); the sensitivity to ln(mu) is 1 (u ~ 1/mu).
usage: python r22_nu_vs_mu_size.py
"""
import sys
sys.path.insert(0, "/home/staff/chao/SSEinv/Nicoya/codes")
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
import utils as ut

c_amp, clip = 2.5, (0.05, 0.45)
R_STA, Z_MAX = 100e3, 60e3     # volume sampled by the stations: within 100 km (horizontal) of a station, 0-60 km depth
outdir = '/home/staff/chao/SSEinv/Nicoya/codes/revision_1/'

lon0, lat0, rot = -84, 7, 45
x0, y0 = 130e3, 350e3
datadir = "/home/staff/chao/SSEinv/Nicoya/data/"
veldir = "/home/staff/chao/SSEinv/Nicoya/DeShon_2006GJI/"
auddir = "/home/staff/chao/SSEinv/Nicoya/codes/revision_1/audit_nu/"

data = pd.read_csv(datadir + "CKfig6_data_final.csv", sep=",", skiprows=1,
                   names=['lon', 'lat', 'vx_Car', 'vy_Car', 'vz_Car', 'vx_std_Car', 'vy_std_Car', 'vz_std_Car'])
xs, ys = ut.LL2ckmd(data['lon'], data['lat'], lon0, lat0, rot)
sta = np.c_[np.array(xs) - x0, np.array(ys) - y0]

vel3d = pd.read_csv(veldir + "DeShon2006_3Dmodel.csv", sep=",")
x_rot, y_rot = ut.LL2ckmd(vel3d['lon'], vel3d['lat'], lon0, lat0, rot)
vel3d['x'], vel3d['y'] = x_rot - x0, y_rot - y0
vel3d['z'] = vel3d['z'] * -1 * 1e3
vel3d = vel3d[(vel3d['z'] <= 0)].reset_index(drop=True)
vel1d = pd.read_csv(veldir + "DeShon2006_1Dmodel.csv", sep=r'\s+', skiprows=1, names=['z', 'vp', 'vs', 'vp_vs_ratio'])
vel1d['z'] = vel1d['z'] * -1 * 1e3
vel1d = vel1d[(vel1d['z'] <= 0)].reset_index(drop=True)
den1d = pd.read_csv(veldir + "Density_1Dmodel.csv", sep=r'\s+', skiprows=1, names=['z', 'den'])
den1d['z'] = den1d['z'] * -1 * 1e3
den1d = den1d[(den1d['z'] <= 0)].reset_index(drop=True)
den1d['den'] = den1d['den'] * 1e3


def nu_of_r(r):
    return (r**2 - 2.) / (2.*(r**2 - 1.))


z = vel3d['z'].values
vs1 = ut.get_layered_1d_value(z, vel1d['z'].values, vel1d['vs'].values)
rho1 = ut.get_layered_1d_value(z, den1d['z'].values, den1d['den'].values)
r1 = float(vel1d['vp_vs_ratio'].iloc[0]); nu_bar = nu_of_r(r1)

# shear modulus anomaly (rho_1D * vs^2 at the nodes, as process_velocity_models_hull)
mu = rho1 * (vel3d['vs'].values*1e3)**2/1e9
mu1 = rho1 * (vs1*1e3)**2/1e9
dlnmu1 = np.log(mu/mu1)
dlnmu25 = c_amp*(mu/mu1 - 1.)                    # amplified anomaly dmu/mu_1D, linear in the mu anomaly (first-order measure of the relative change of 1/mu)
n_neg = int((1. + dlnmu25 <= 0).sum())          # nodes where mu_1D + 2.5 (mu - mu_1D) <= 0 (the mesh interpolation min is 4.0 GPa, see run logs)
# Poisson's ratio anomaly (power law on Vp/Vs, clipped)
r = vel3d['vp_vs_ratio'].values
nu_pl = np.clip(nu_of_r(r1*(r/r1)**c_amp), *clip)
dnu = nu_pl - nu_bar
nu_1 = nu_of_r(r) - nu_bar                        # unamplified (x1) for reference

# station-sampled volume
d_sta = cKDTree(sta).query(np.c_[vel3d['x'].values, vel3d['y'].values])[0]
reg = (d_sta <= R_STA) & (z >= -Z_MAX)
print(f"nu_bar = {nu_bar:.4f}; nodes total {len(z)}, in station volume {reg.sum()} (<= {R_STA/1e3:.0f} km of a station, 0-{Z_MAX/1e3:.0f} km)")

# effective sensitivities
s_nu_analytic = 1./(1. - nu_bar)
a, b = np.loadtxt(auddir + 'fwd_ori_nu025.txt'), np.loadtxt(auddir + 'fwd_ori_nu0269.txt')
dnu_bar = nu_bar - 0.25
s_nu_forward = (np.linalg.norm(b - a)/np.linalg.norm(a))/dnu_bar     # whole station vector (dominated by the large E component)
s_nu_comp = np.sqrt(((b - a)**2).mean(0))/np.sqrt((a**2).mean(0))/dnu_bar    # E, N, U separately
print(f"d ln(u)/d(nu): analytic 1/(1-nu_bar) = {s_nu_analytic:.2f}; forward audit 0.25 -> nu_bar: whole vector {s_nu_forward:.2f}, "
      f"E/N/U = {s_nu_comp[0]:.2f}/{s_nu_comp[1]:.2f}/{s_nu_comp[2]:.2f}; d ln(u)/d ln(mu) = -1")


def stats(name, v, mask):
    w = v[mask]
    return dict(name=name, n=int(mask.sum()), frac_nonzero=float((np.abs(w) > 1e-6).mean()), mean=float(w.mean()), std=float(w.std()),
                rms=float(np.sqrt((w**2).mean())), p95_abs=float(np.percentile(np.abs(w), 95)), max_abs=float(np.abs(w).max()),
                frac_pos=float((w > 1e-6).mean()), frac_neg=float((w < -1e-6).mean()))


rows = []
for name, v in (('dlnmu x1', dlnmu1), ('dmu/mu x2.5', dlnmu25), ('dnu x1 (unamplified)', nu_1), ('dnu x2.5 clipped', dnu)):
    rows.append(stats(name, v, reg))
df = pd.DataFrame(rows)
# effective relative perturbation of the displacements (first order): |dln mu| and s_nu * dnu
s_use = s_nu_comp.max()      # conservative: the most nu-sensitive component (N or U), not the whole vector
eff_mu = dlnmu25[reg]; eff_nu = s_use*dnu[reg]
ratio_rms = np.sqrt((eff_mu**2).mean())/np.sqrt((eff_nu**2).mean())
ratio_rms_ori = np.sqrt((dlnmu1[reg]**2).mean())/np.sqrt(((s_use*nu_1[reg])**2).mean())
print(f"nodes with amplified mu <= 0 in the station volume: {int(((1. + dlnmu25 <= 0) & reg).sum())} (of {reg.sum()}); all nodes: {n_neg}")
print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print(f"\n(using the most nu-sensitive component, s = {s_use:.2f}) effective relative perturbation rms (station volume): mu x2.5: {np.sqrt((eff_mu**2).mean()):.4f}, nu x2.5: {np.sqrt((eff_nu**2).mean()):.4f}, ratio {ratio_rms:.1f}")
print(f"  original (x1) amplitudes: mu: {np.sqrt((dlnmu1[reg]**2).mean()):.4f}, nu: {np.sqrt(((s_use*nu_1[reg])**2).mean()):.4f}, ratio {ratio_rms_ori:.1f}")
print(f"nu anomaly (rms) that would give the same effective perturbation as mu x2.5: {np.sqrt((eff_mu**2).mean())/s_use:.3f} (actual rms {np.sqrt((dnu[reg]**2).mean()):.3f}); "
      f"i.e. a factor {ratio_rms:.1f} stronger anomaly; the clip range allows |dnu| up to {max(nu_bar - clip[0], clip[1] - nu_bar):.2f}")

# sign cancellation / spatial coherence
cm = np.corrcoef(dlnmu25[reg], dnu[reg])[0, 1]
print(f"\ncorrelation(dmu/mu x2.5, dnu x2.5) over station-volume nodes: {cm:.3f}")
for nm, v in (('dmu/mu x2.5', dlnmu25), ('dnu x2.5', dnu)):
    w = v[reg]; print(f"  {nm}: |mean|/rms = {abs(w.mean())/np.sqrt((w**2).mean()):.3f}")

# normalised semivariogram (3-D separation) in the station volume
pts = np.c_[vel3d['x'].values, vel3d['y'].values, z][reg]
pairs = cKDTree(pts).query_pairs(r=100e3, output_type='ndarray')
h = np.linalg.norm(pts[pairs[:, 0]] - pts[pairs[:, 1]], axis=1)
edges = np.arange(0, 101e3, 10e3)
vg = []
for nm, v in (('dmu/mu x2.5', dlnmu25), ('dnu x2.5', dnu)):
    w = v[reg]; dv2 = 0.5*(w[pairs[:, 0]] - w[pairs[:, 1]])**2
    vg.append([dv2[(h >= lo) & (h < hi)].mean()/w.var() for lo, hi in zip(edges[:-1], edges[1:])])
vg = np.array(vg)
print("\nnormalised semivariogram gamma(h)/var (1 = uncorrelated):  lag bins (km): " + " ".join(f"{e/1e3:.0f}-{(e+1e4)/1e3:.0f}" for e in edges[:-1]))
print("  dmu/mu x2.5:", np.array2string(vg[0], precision=2)); print("  dnu x2.5:  ", np.array2string(vg[1], precision=2))

df.to_csv(outdir + 'r22_nu_vs_mu_size.csv', index=False)
pd.DataFrame(dict(lag_km=edges[:-1]/1e3 + 5, gamma_dlnmu=vg[0], gamma_dnu=vg[1])).to_csv(outdir + 'r22_nu_vs_mu_variogram.csv', index=False)
print("saved r22_nu_vs_mu_size.csv, r22_nu_vs_mu_variogram.csv")
