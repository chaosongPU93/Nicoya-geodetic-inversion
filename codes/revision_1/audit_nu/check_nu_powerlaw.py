"""Field check (no PDE solve) for the 3-run nu plan.
1. builder in 'anomaly' mode reproduces the saved nu_true / vpvs_true fields (c = 1, 2.5)
2. 'powerlaw' c = 2.5, clip [0.05, 0.45]: ranges, clipped DOF counts, nu outside hull == nu_bar, histograms
usage: python check_nu_powerlaw.py
"""
import os, sys, time
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[v] = '4'
sys.path.insert(0, "/home/staff/chao/SSEinv/Nicoya/codes")
import numpy as np, pandas as pd, h5py
import dolfin as dl
import utils as ut
dl.set_log_active(False)
t0 = time.time()

lon0, lat0, rot = -84, 7, 45
x0, y0 = 130e3, 350e3
veldir = "/home/staff/chao/SSEinv/Nicoya/DeShon_2006GJI/"
rstdir = "/home/staff/chao/SSEinv/Nicoya/rst_locking/"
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

meshpath = "/home/staff/chao/SSEinv/Nicoya/mesh/"
mesh = dl.Mesh(meshpath + "nicoyaCKden_une_all.xml")
_, _, mu_f, _ = ut.process_velocity_models_hull(vel3d, vel1d, den1d, mesh, CG_mu_degree=2, verbose=False)
V = mu_f.function_space()
print(f"[{time.time()-t0:.0f}s] DOFs {V.dim()}")

r1 = float(vel1d['vp_vs_ratio'].iloc[0])
nu_bar = (r1**2 - 2.) / (2.*(r1**2 - 1.))
print(f"nu_bar = {nu_bar:.9f} (r_1D = {r1})")

# ---- 1. regression: anomaly mode vs saved fields ----
for c, tag in ((1.0, "DeShon3D_ref_1_hull_CG2_nuVpVs"), (2.5, "DeShon3D_ref1D_2_hull_CG2_nuVpVs")):
    nu_f, r_f = ut.build_poisson_ratio_hull(vel3d, vel1d, V, nu_base=0.25, contrast_factor=c, verbose=False)
    for name, fun in (("nu_true_", nu_f), ("vpvs_true_", r_f)):
        h = h5py.File(rstdir + name + "nicoyaCKden_une_all_" + tag + "_dofs.h5", 'r')
        d = np.abs(fun.vector().get_local() - h['values'][:]).max()
        dc = np.abs(V.tabulate_dof_coordinates() - h['coordinates'][:]).max()
        print(f"c={c}: {name}  max|new - saved| = {d:.3e}  (coords differ by {dc:.1e})")

# ---- 2. powerlaw c = 2.5 with clipping ----
nu_f, r_f = ut.build_poisson_ratio_hull(vel3d, vel1d, V, contrast_factor=2.5, verbose=True,
                                        scaling='powerlaw', clip=(0.05, 0.45))
nu = nu_f.vector().get_local(); rr = r_f.vector().get_local()
X = V.tabulate_dof_coordinates()
changed = np.abs(nu - nu_bar) > 1e-12
print(f"DOFs with nu != nu_bar: {changed.sum()} ({100*changed.mean():.1f}%)")
print(f"max |nu - nu_bar| over DOFs where r' == r_1D: "
      f"{np.abs(nu[np.abs(rr - r1) < 1e-12] - nu_bar).max():.3e}")
at_bounds = np.sum(np.isclose(nu, 0.05)) , np.sum(np.isclose(nu, 0.45))
print(f"DOFs sitting on the clip bounds (0.05, 0.45): {at_bounds}")
# the station volume: z > -60 km and within 50 km of the stations
data = pd.read_csv("/home/staff/chao/SSEinv/Nicoya/data/CKfig6_data_final.csv", sep=",", skiprows=1,
                   names=['lon', 'lat', 'a', 'b', 'c', 'd', 'e', 'f'])
xs, ys = ut.LL2ckmd(data['lon'], data['lat'], lon0, lat0, rot)
xs, ys = xs - x0, ys - y0
dmin = np.min(np.hypot(X[:, 0:1] - np.asarray(xs)[None, :], X[:, 1:2] - np.asarray(ys)[None, :]), axis=1)
vol = (X[:, 2] > -60e3) & (dmin < 50e3)
print(f"station volume DOFs: {vol.sum()}; nu mean {nu[vol].mean():.4f}, std {nu[vol].std():.4f}, "
      f"min {nu[vol].min():.4f}, max {nu[vol].max():.4f}; perturbed {100*np.mean(changed[vol]):.1f}%")
np.save("/home/staff/chao/SSEinv/Nicoya/codes/revision_1/audit_nu/nu_powerlaw_dofs.npy", nu)

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
ax[0].hist(rr[changed], bins=60); ax[0].axvline(r1, c='k', lw=0.8)
ax[0].set_xlabel("amplified Vp/Vs r' (perturbed DOFs)"); ax[0].set_ylabel("DOFs")
ax[1].hist(nu[changed], bins=60); ax[1].axvline(nu_bar, c='k', lw=0.8)
for b in (0.05, 0.45): ax[1].axvline(b, c='r', ls='--', lw=0.8)
ax[1].set_xlabel("Poisson's ratio (perturbed DOFs)")
plt.tight_layout(); plt.savefig("/home/staff/chao/SSEinv/Nicoya/codes/revision_1/audit_nu/nu_powerlaw_hist.png", dpi=200)
print(f"[{time.time()-t0:.0f}s] done")
