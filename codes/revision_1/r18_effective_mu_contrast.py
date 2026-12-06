# R1.8: effective shear-modulus contrast across the plate interface within the station footprint
# for the slab/wedge, 1D, Orig. 3D (x1.0) and amplified 3D (x2.5) models on mesh nicoyaCKden_une_sm.
# Upper plate = subdomain blockright (9), subducting slab = blockleft (8), as in K_2LAYER of the synthetic scripts.
import sys, os
sys.path.insert(0, "/home/staff/chao/SSEinv/Nicoya/codes")
import numpy as np, pandas as pd, dolfin as dl, utils as ut
from scipy.spatial import Delaunay, cKDTree
dl.set_log_active(False)

meshname = "nicoyaCKden_une_sm"
meshpath = "/home/staff/chao/SSEinv/Nicoya/mesh/"
datadir = "/home/staff/chao/SSEinv/Nicoya/data/"
veldir = "/home/staff/chao/SSEinv/Nicoya/DeShon_2006GJI/"
outdir = "/home/staff/chao/SSEinv/Nicoya/codes/revision_1/"
mesh = dl.Mesh(meshpath + meshname + '.xml')
boundaries = dl.MeshFunction("size_t", mesh, meshpath + meshname + '_facet_region.xml')
subdomains = dl.MeshFunction("size_t", mesh, meshpath + meshname + '_physical_region.xml')
fault, blockleft, blockright = 7, 8, 9

# stations (same conversion as the synthetic/real-data scripts), km -> m
lon0, lat0, rot, x0, y0 = -84, 7, 45, 130e3, 350e3
data = pd.read_csv(datadir + "CKfig6_data_final.csv", sep=",", skiprows=1,
                   names=['lon','lat','vx','vy','vz','sx','sy','sz'])
xr, yr = ut.LL2ckmd(data['lon'], data['lat'], lon0, lat0, rot)
sx, sy = np.asarray(xr) - x0, np.asarray(yr) - y0
hull = Delaunay(np.c_[sx, sy])
print("stations:", len(sx), " x range km", sx.min()/1e3, sx.max()/1e3, " y range km", sy.min()/1e3, sy.max()/1e3)

# velocity / density inputs (as in the synthetic script)
vel3d = pd.read_csv(veldir + "DeShon2006_3Dmodel.csv", sep=",")
xr, yr = ut.LL2ckmd(vel3d['lon'], vel3d['lat'], lon0, lat0, rot)
vel3d['x'], vel3d['y'] = xr - x0, yr - y0
vel3d['z'] = vel3d['z'] * -1 * 1e3
vel3d = vel3d[vel3d['z'] <= 0].reset_index(drop=True)
vel1d = pd.read_csv(veldir + "DeShon2006_1Dmodel.csv", sep=r'\s+', skiprows=1,
                    names=['z', 'vp', 'vs', 'vp_vs_ratio'])
vel1d['z'] = vel1d['z'] * -1 * 1e3
vel1d = vel1d[vel1d['z'] <= 0].reset_index(drop=True)
den1d = pd.read_csv(veldir + "Density_1Dmodel.csv", sep=r'\s+', skiprows=1, names=['z', 'den'])
den1d['z'] = den1d['z'] * -1 * 1e3
den1d = den1d[den1d['z'] <= 0].reset_index(drop=True)
den1d['den'] = den1d['den'] * 1e3

# mu fields (GPa), CG2, same construction as the synthetic scripts; c=0 gives the 1D reference mu_ref(z)
CG_mu_deg = 2
_, _, mu_func, _ = ut.process_velocity_models_hull(vel3d, vel1d, den1d, mesh, CG_mu_degree=CG_mu_deg, verbose=False)
mu = {}
for name, c in [("1D", 0.0), ("Orig. 3D", 1.0), ("Ampl. 3D", 2.5)]:
    mu[name] = ut.scale_shear_modulus_by_1d(mu_func, vel1d, den1d, c, min_mu=None, verbose=False)

# slab/wedge: piecewise constant by subdomain (mu_expression(+-0.9730) = 20*(2+tanh(.)) GPa)
mu_lo, mu_up = 20*(2+np.tanh(0.9730)), 20*(2+np.tanh(-0.9730))
DG0 = dl.FunctionSpace(mesh, "DG", 0)
sw = dl.Function(DG0)
tags = subdomains.array()
dofmap = DG0.dofmap()
vals = np.zeros(DG0.dim())
for c in dl.cells(mesh):
    vals[dofmap.cell_dofs(c.index())[0]] = mu_lo if tags[c.index()] == blockleft else mu_up
sw.vector().set_local(vals)
mu["Slab/wedge"] = sw
print("slab/wedge mu (GPa): lower %.2f upper %.2f" % (mu_lo, mu_up))

# per-cell volume and volume-integrated mu
w = dl.TestFunction(DG0)
vol = dl.assemble(w*dl.dx)[:]
mid = np.array([c.midpoint().array() for c in dl.cells(mesh)])
cidx = np.array([dofmap.cell_dofs(i)[0] for i in range(mesh.num_cells())])
cellvol = vol[cidx]
cellmu = {k: dl.assemble(f*w*dl.dx)[:][cidx] / cellvol for k, f in mu.items()}

# distance of each cell centre to the fault surface (vertices of fault facets)
fv = set()
for f in dl.facets(mesh):
    if boundaries[f.index()] == fault:
        fv.update(f.entities(0))
fxyz = mesh.coordinates()[sorted(fv)]
dist = cKDTree(fxyz).query(mid)[0]

infoot = hull.find_simplex(mid[:, :2]) >= 0
upper = tags == blockright
lower = tags == blockleft
depth_km = -mid[:, 2] / 1e3
print("cells: %d, in footprint column: %d" % (len(tags), infoot.sum()))

# locked-patch focused regions: fault vertices at 10-25 km depth inside the station footprint
fsel = (-fxyz[:, 2] / 1e3 >= 10) & (-fxyz[:, 2] / 1e3 <= 25) & (hull.find_simplex(fxyz[:, :2]) >= 0)
patch = fxyz[fsel]
dpatch = cKDTree(patch).query(mid)[0]
dxy_patch = cKDTree(patch[:, :2]).query(mid[:, :2])[0]
print("fault vertices in 10-25 km depth within footprint:", fsel.sum())

regions = [("near locked patch (10-25 km), within 3 km", dpatch <= 3e3),
           ("near locked patch (10-25 km), within 10 km", dpatch <= 10e3),
           ("near locked patch (10-25 km), within 20 km", dpatch <= 20e3),
           ("above/below patch, xy within 15 km, z<=40 km", (dxy_patch <= 15e3) & (depth_km <= 40)),
           ("above/below patch, xy within 15 km, z<=25 km", (dxy_patch <= 15e3) & (depth_km <= 25)),
           ("column, 0-20 km depth", infoot & (depth_km <= 20)),
           ("column, 0-40 km depth", infoot & (depth_km <= 40)),
           ("column, 0-60 km depth", infoot & (depth_km <= 60)),
           ("column, within 10 km of interface", infoot & (dist <= 10e3)),
           ("column, within 20 km of interface", infoot & (dist <= 20e3)),
           ("column, within 5 km of interface", infoot & (dist <= 5e3))]
rows = []
for rname, m in regions:
    for k in ["Slab/wedge", "1D", "Orig. 3D", "Ampl. 3D"]:
        mu_u = np.sum(cellmu[k][m & upper] * cellvol[m & upper]) / cellvol[m & upper].sum()
        mu_l = np.sum(cellmu[k][m & lower] * cellvol[m & lower]) / cellvol[m & lower].sum()
        rows.append(dict(region=rname, model=k, mu_above=mu_u, mu_below=mu_l, diff=mu_l-mu_u, ratio=mu_l/mu_u,
                         dln=np.log(mu_l/mu_u), up_vs_40=mu_u/40, lo_vs_40=mu_l/40,
                         mu_both=np.sum(cellmu[k][m]*cellvol[m])/cellvol[m].sum()))
df = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(df.round(3).to_string(index=False))
df.to_csv(outdir + "r18_effective_mu_contrast_v3.csv", index=False)
