import numpy as np, h5py, pandas as pd, sys
sys.path.insert(0, "/home/staff/chao/SSEinv/Nicoya/codes")
import utils as ut
R = "/home/staff/chao/SSEinv/Nicoya/rst_locking/"
M = "nicoyaCKden_une_all_"

def ld(pref, tag):
    f = h5py.File(R + f"{pref}_true_{M}{tag}_dofs.h5", "r")
    return f['coordinates'][:], f['values'][:].ravel()

print("== A. mu / density in the nu runs are identical to the paper runs")
for old, new in [("DeShon3D_ref_1_hull_CG2", "DeShon3D_ref_1_hull_CG2_nuVpVs"),
                 ("DeShon3D_ref1D_2_hull_CG2", "DeShon3D_ref1D_2_hull_CG2_nuVpVs")]:
    for pref in ["mu", "pho"]:
        c0, v0 = ld(pref, old); c1, v1 = ld(pref, new)
        print(f"  {pref} {new[:22]:24s} coords equal={np.array_equal(c0,c1)}  max|diff|={np.abs(v0-v1).max():.3e}")

print("\n== B. nu field saved by the runs: ranges, and recomputation from the raw model")
lon0, lat0, rot, x0, y0 = -84, 7, 45, 130e3, 350e3
veldir = "/home/staff/chao/SSEinv/Nicoya/DeShon_2006GJI/"
v3 = pd.read_csv(veldir + "DeShon2006_3Dmodel.csv")
xr, yr = ut.LL2ckmd(v3['lon'], v3['lat'], lon0, lat0, rot)
v3['x'], v3['y'] = xr - x0, yr - y0
v3['z'] = v3['z'] * -1e3
v3 = v3[v3['z'] <= 0].reset_index(drop=True)
nu_of = lambda r: (r**2 - 2.) / (2.*(r**2 - 1.))
nuN = nu_of(v3['vp_vs_ratio'].values)
print(f"  3D nodes (z<=0): {len(v3)}; Vp/Vs {v3['vp_vs_ratio'].min():.3f}-{v3['vp_vs_ratio'].max():.3f}")
print(f"  nodes with Vp/Vs != 1.78 (perturbed): {np.sum(np.abs(v3['vp_vs_ratio']-1.78)>1e-6)} ({100*np.mean(np.abs(v3['vp_vs_ratio']-1.78)>1e-6):.1f}%)")
for zk in sorted(v3['z'].unique(), reverse=True):
    s = v3[v3['z'] == zk]
    p = np.abs(s['vp_vs_ratio'] - 1.78) > 1e-6
    print(f"    z={-zk/1e3:6.0f} km: nodes={len(s):4d} perturbed={p.sum():4d} ({100*p.mean():5.1f}%)  dnu nodal range [{(nu_of(s['vp_vs_ratio'])-nu_of(1.78)).min():+.3f},{(nu_of(s['vp_vs_ratio'])-nu_of(1.78)).max():+.3f}]")
for tag, c in [("DeShon3D_ref_1_hull_CG2_nuVpVs", 1.0), ("DeShon3D_ref1D_2_hull_CG2_nuVpVs", 2.5)]:
    X, nu = ld("nu", tag)
    anom = (nu - 0.25) / c
    print(f"  c={c}: nu saved {nu.min():.4f}-{nu.max():.4f}; DOFs nu!=0.25: {np.sum(np.abs(nu-0.25)>1e-12)} of {len(nu)}")
    # exactly 0.25 outside the hull?
    print(f"     mean anomaly (all DOFs) {anom.mean():+.5f}; rms {np.sqrt((anom**2).mean()):.5f}")

print("\n== C. where the nu anomaly lives relative to fault/stations (c=1 anomaly, nu - 0.25)")
X, nu = ld("nu", "DeShon3D_ref_1_hull_CG2_nuVpVs")
_, mu = ld("mu", "DeShon3D_ref_1_hull_CG2_nuVpVs")
anom = nu - 0.25
st = pd.read_csv("/home/staff/chao/SSEinv/Nicoya/data/CKfig6_data_final.csv", skiprows=1,
                 names=['lon','lat','vx','vy','vz','sx','sy','sz'])
xs, ys = ut.LL2ckmd(st['lon'], st['lat'], lon0, lat0, rot)
xs, ys = np.asarray(xs) - x0, np.asarray(ys) - y0
print(f"  stations: {len(xs)}; x {xs.min()/1e3:.0f}..{xs.max()/1e3:.0f} km, y {ys.min()/1e3:.0f}..{ys.max()/1e3:.0f} km")
from scipy.spatial import cKDTree
d_sta = cKDTree(np.c_[xs, ys]).query(X[:, :2])[0]
for lab, m in [("all DOFs", np.ones(len(X), bool)),
               ("z>-60km, within 50 km of a station (xy)", (X[:, 2] > -60e3) & (d_sta < 50e3)),
               ("z>-30km, within 50 km of a station (xy)", (X[:, 2] > -30e3) & (d_sta < 50e3)),
               ("z>-15km, within 50 km of a station (xy)", (X[:, 2] > -15e3) & (d_sta < 50e3))]:
    a = anom[m]
    print(f"  {lab:44s} n={m.sum():6d}  mean={a.mean():+.4f}  rms={np.sqrt((a**2).mean()):.4f}  frac perturbed={100*np.mean(np.abs(a)>1e-12):.0f}%  frac>0={100*np.mean(a>1e-12):.0f}% <0={100*np.mean(a<-1e-12):.0f}%")
m = (X[:, 2] > -60e3) & (d_sta < 50e3) & (np.abs(anom) > 1e-12)
print(f"  corr(nu anomaly, mu) among perturbed DOFs in that volume: {np.corrcoef(anom[m], mu[m])[0,1]:+.3f}")
print(f"  depth-binned mean nu anomaly (perturbed DOFs within 50 km of stations):")
for z0, z1 in [(0, 10), (10, 20), (20, 30), (30, 40), (40, 60)]:
    mm = (X[:, 2] <= -z0*1e3) & (X[:, 2] > -z1*1e3) & (d_sta < 50e3) & (np.abs(anom) > 1e-12)
    if mm.sum(): print(f"    {z0:2d}-{z1:2d} km: n={mm.sum():5d} mean={anom[mm].mean():+.4f} rms={np.sqrt((anom[mm]**2).mean()):.4f}")
