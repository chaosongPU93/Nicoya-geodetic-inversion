# R2.3 accuracy check of the sentence "Slab2.0 lies deeper than the Kyriakopoulos et al. (2015) interface beneath the GNSS network, by about 7 km on average
# where the latter is at 10-25 km depth": independent of the mesh vertices (which are not uniformly distributed on the interface), the two published
# depth grids are sampled on a regular lon/lat grid (area-weighted by cos(lat)) inside the convex hull of the 43 GNSS stations.
import numpy as np, pandas as pd, pygmt
from scipy.spatial import Delaunay
pi = "/home/staff/chao/SSEinv/Nicoya/plateinterface/"
K = pi + "Kyriakopoulos_etal_JGR_2015_slabInterface.grd"; S = pi + "cam_slab2_dep_02.24.18.grd"
print(pygmt.grdinfo(K).strip().replace(pi, ""))
sta = pd.read_csv("/home/staff/chao/SSEinv/Nicoya/data/CKfig6_data_final.csv", skiprows=1, usecols=[0, 1], names=["lon", "lat"])
hull = Delaunay(sta[["lon", "lat"]].values)
lon, lat = np.meshgrid(np.arange(-86.6, -84.4, 0.01), np.arange(8.9, 11.2, 0.01)); lon, lat = lon.ravel(), lat.ravel()
inside = hull.find_simplex(np.c_[lon, lat]) >= 0
lon, lat = lon[inside], lat[inside]
def sample(grid, shift):
    t = pygmt.grdtrack(points=pd.DataFrame({"lon": lon + shift, "lat": lat}), grid=grid, newcolname="z"); return t["z"].values
zk = sample(K, 0.0 if True else 360.0)
if np.isnan(zk).all(): zk = sample(K, 360.0)
zs = sample(S, 360.0)
w = np.cos(np.radians(lat)); ok = ~np.isnan(zk) & ~np.isnan(zs)
dk = np.abs(zk)    # depth below sea level, km (positive down); the K grid is negative-down like Slab2.0 if values < 0
print("points inside the station hull:", len(lon), " with both grids:", ok.sum(), "  K depth range %.1f-%.1f km" % (dk[ok].min(), dk[ok].max()))
dz = np.abs(zs) - dk   # positive = Slab2.0 deeper
def st(m, lab):
    m = m & ok; d = dz[m]; ww = w[m]
    print(f"{lab}: n={m.sum():5d}  area-weighted mean {np.average(d, weights=ww):5.2f} km  median {np.median(d):5.2f}  5-95% [{np.percentile(d,5):5.2f}, {np.percentile(d,95):5.2f}]  min {d.min():5.2f} max {d.max():5.2f}  frac deeper {np.mean(d>0):.2f}")
for lo, hi in ((10, 25), (25, 40), (40, 60)):
    st((dk >= lo) & (dk < hi), f"K depth {lo}-{hi} km")
# where are the 10-25 km points?
m = ok & (dk >= 10) & (dk <= 25)
print("lon/lat extent of the 10-25 km points: lon %.2f..%.2f lat %.2f..%.2f" % (lon[m].min(), lon[m].max(), lat[m].min(), lat[m].max()))
# sensitivity: restrict to a perpendicular-distance estimate using the local dip (rise/run of the K grid), for the 10-25 km points
