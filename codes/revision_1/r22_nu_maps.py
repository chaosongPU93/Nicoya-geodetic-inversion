"""R2.2 (reply to T. Becker): map view of the Poisson's ratio anomaly used in the amplified variable-nu tests, next to the
shear-modulus anomaly of the amplified 3D model, at the same depths (rebuttal figures; not for the manuscript).
Style follows plt_mu_slices_CG2.ipynb (plot_horizontal_slices_pygmt: 'roma', 0.02 deg blockmedian + surface, scalar 1D reference at the query depth,
coast, trench, plate-interface depth contours). Fields are the saved CG2 DOF values on the inversion mesh (rst_locking/*_dofs.h5), so the maps show
exactly what entered the PDE. Outside the tomography hull the anomalies are zero by construction (nu = nu_bar, mu = mu_1D).
Also along-dip vertical sections (plot_vertical_slices_dip_pygmt of the notebook: 1-km blockmedian + surface, +-0.5 km slab, per-DOF 1D reference
for mu, plate interface, mesh top boundary mask from r22_mesh_top.npy made by r22_dump_top.py in the fenics environment).
usage (pygmt environment): conda activate fenics_pygmt; python r22_nu_maps.py
"""
import numpy as np, pandas as pd, h5py, meshio, pygmt
import sys
from scipy.interpolate import LinearNDInterpolator, griddata
sys.path.insert(0, "/home/staff/chao/SSEinv/Nicoya/codes")
import utils_plot as utp

lon0, lat0, rot = -84, 7, 45
x0, y0 = 130e3, 350e3
region = [-86.75, -84.4, 8.75, 11.25]
lon_spacing = lat_spacing = 0.02
tolerance = 500.             # slab half-thickness (m), as Figures S4-S5
depths_km = [20, 30, 40, 50]       # as Figure S4
y_slices = [-10, 10, 30, 50]          # km along strike, as Figure S5
root = "/home/staff/chao/SSEinv/Nicoya/"
rst = root + "rst_locking/"
outdir = root + "codes/revision_1/"
tag = "nicoyaCKden_une_all_DeShon3D_ref1D_2_hull_CG2"


top = np.load(outdir + "r22_mesh_top.npy")
z_top_interp = LinearNDInterpolator(top[:, :2], top[:, 2])


def load_dofs(name):
    with h5py.File(rst + name, 'r') as f:
        return f['coordinates'][:], f['values'][:]


xyz_nu, nu = load_dofs(f"nu_true_{tag}_nuVpVsPL_dofs.h5")
xyz_mu, mu = load_dofs(f"mu_true_{tag}_nuVpVsPL_dofs.h5")
assert np.allclose(xyz_nu, xyz_mu)
vel1d = pd.read_csv(root + "DeShon_2006GJI/DeShon2006_1Dmodel.csv", sep=r'\s+', skiprows=1, names=['z', 'vp', 'vs', 'vp_vs_ratio'])
vel1d['z'] = vel1d['z'] * -1 * 1e3
vel1d = vel1d[(vel1d['z'] <= 0)].reset_index(drop=True)
den1d = pd.read_csv(root + "DeShon_2006GJI/Density_1Dmodel.csv", sep=r'\s+', skiprows=1, names=['z', 'den'])
den1d['z'] = den1d['z'] * -1 * 1e3
den1d = den1d[(den1d['z'] <= 0)].reset_index(drop=True)
den1d['den'] = den1d['den'] * 1e3
r1 = float(vel1d['vp_vs_ratio'].iloc[0]); nu_bar = (r1**2 - 2.)/(2.*(r1**2 - 1.))


def layered(z, zl, vl):
    """step lookup of a layered 1D model (layer j covers (zl[j+1], zl[j]], the deeper layer at a boundary), as ut.get_layered_1d_value"""
    zl = np.asarray(zl); vl = np.asarray(vl)
    return vl[np.sum(np.asarray(z)[:, None] <= zl[None, 1:], axis=1)]


def mu1d_at(z_m):
    return float(layered(np.array([z_m]), den1d['z'].values, den1d['den'].values)[0] *
                 (layered(np.array([z_m]), vel1d['z'].values, vel1d['vs'].values)[0]*1e3)**2/1e9)


lon, lat = utp.ckm2LLd(xyz_nu[:, 0] + x0, xyz_nu[:, 1] + y0, lon0, lat0, -rot)

# overlays
data = pd.read_csv(root + "data/CKfig6_data_final.csv", sep=",", skiprows=1,
                   names=['lon', 'lat', 'vx_Car', 'vy_Car', 'vz_Car', 'vx_std_Car', 'vy_std_Car', 'vz_std_Car'])
trench = pd.read_csv(root + "Kyriakopoulos2016JGR/trench_xyz.txt", sep=r'\s+', names=['x', 'y'])
trench['lon'], trench['lat'] = utp.ckm2LLd(trench['x'], trench['y'], lon0, lat0, -rot)
plate = pd.DataFrame(meshio.read(root + "Kyriakopoulos2016JGR/Nicoya_interface.e").points, columns=['x', 'y', 'z'])
plate['lon'], plate['lat'] = utp.ckm2LLd(plate['x'], plate['y'], lon0, lat0, -rot)
plate_grd = pygmt.xyz2grd(x=plate['lon'], y=plate['lat'], z=plate['z']/1e3, region=region, spacing=(0.05, 0.05))


def slice_grid(vals, depth_m):
    m = (np.abs(xyz_nu[:, 2] - depth_m) <= tolerance) & (lon >= region[0]) & (lon <= region[1]) & (lat >= region[2]) & (lat <= region[3])
    xyz = np.column_stack([lon[m], lat[m], vals[m]])
    bm = pygmt.blockmedian(data=xyz, region=region, spacing=f"{lon_spacing}d")
    return pygmt.surface(data=bm, region=region, spacing=(lon_spacing, lat_spacing), tension=0.25)


def maps(kind, filename):
    """2 x 2 horizontal slices at 20, 30, 40, 50 km, same style and settings as Figure S4 (plot_horizontal_slices_pygmt of the notebook)"""
    if kind == 'nu':
        series, cbar_label, ext = [-0.20, 0.20], "@~D@~@~n@~ = @~n@~ - @~n@~@-1D@- (amplified x2.5, clipped)", "a0.10f0.05"
    else:
        series, cbar_label, ext = [-100, 100], "@~m@~ anomaly rel. 1D (%) (amplified x2.5)", "a50f10"
    pw, ph, mx, my = 7., 8., 0.1, 0.4
    nrows, ncols = 2, 2
    fw, fh = ncols*pw + (ncols - 1)*mx, nrows*ph + (nrows - 1)*my
    fig = pygmt.Figure()
    pygmt.makecpt(cmap='roma', series=series, background=True)
    labels = ['(a)', '(b)', '(c)', '(d)']
    with fig.subplot(nrows=nrows, ncols=ncols, figsize=(f"{fw}c", f"{fh}c"), autolabel=False, sharex=True, sharey=True,
                     margins=f"{mx}c/{my}c", frame=["WSne"]):
        pygmt.config(MAP_FRAME_TYPE="plain", FONT_TITLE="10p,Helvetica-Bold", MAP_TITLE_OFFSET="-0.15c", FONT_ANNOT_PRIMARY="8p")
        for ip, dkm in enumerate(depths_km):
            dm = -dkm*1e3
            with fig.set_panel(panel=[ip // ncols, ip % ncols]):
                fig.basemap(region=region, projection="M?", frame=["a1f0.2"])
                if kind == 'nu':
                    vals = nu - nu_bar
                    txt = f"Depth = {dkm:.0f} km"
                else:
                    m1 = mu1d_at(dm); vals = (mu - m1)/m1*100
                    txt = f"Depth = {dkm:.0f} km (1D ref={m1:.1f} GPa)"
                g = slice_grid(vals, dm)
                lon_g, lat_g = np.meshgrid(g.x.values, g.y.values)      # mask above the mesh top (uneven top boundary)
                xr_, yr_ = utp.LL2ckmd(lon_g.ravel(), lat_g.ravel(), lon0, lat0, rot)
                zt = z_top_interp(np.column_stack([xr_ - x0, yr_ - y0])).reshape(lon_g.shape)
                g.values[(dm > zt) | np.isnan(zt)] = np.nan
                fig.grdimage(grid=g, cmap=True, nan_transparent=True)
                fig.coast(shorelines="0.5p,black", area_thresh=100)
                fig.grdcontour(grid=plate_grd, levels=5, limit="-100/-10", annotation="20+f6p", pen="0.4p,darkgray")
                fig.grdcontour(grid=plate_grd, levels=[-dkm], annotation="20+f6p", pen="1.5p,darkgray")
                fig.plot(x=trench['lon'], y=trench['lat'], pen="1.5p,dimgray", style="f0.4i/0.075i+l+t", fill="dimgray")
                for ykm in y_slices:            # locations of the vertical sections
                    xl = np.linspace(-100e3, 80e3, 5)
                    lo, la = utp.ckm2LLd(xl + x0, np.full_like(xl, ykm*1e3) + y0, lon0, lat0, -rot)
                    fig.plot(x=lo, y=la, pen="0.8p,white,--")
                    fig.text(x=lo[-1], y=la[-1], text=f"{ykm:.0f} km", font="7p,Helvetica-Bold,white", justify="LM", offset="0.08c/0")
                fig.text(x=region[1] - 0.05, y=region[3] - 0.05, text=txt, font="9p,Helvetica-Bold,white", justify="TR",
                         fill="gray60", offset="0.1c/0.1c")
                fig.text(text=labels[ip], x=region[0] + 0.1, y=region[3] - 0.08, font="11p,Helvetica-Bold,black", justify="CM")
    with pygmt.config(FONT_ANNOT_PRIMARY="8p", FONT_LABEL="10p"):
        fig.colorbar(frame=[ext, f"x+l{cbar_label}"], position=f"x{fw/2}c/{fh/2 + 0.5}c+w{fw*0.7:.1f}c/0.25c+h+jTC+e0.2c")
    fig.savefig(filename, dpi=600)
    print("Saved:", filename)


# ---------------- vertical sections along dip (as Figures of the mu slices, notebook cells 37-39) ----------------
x_range, z_range = (-100, 80), (-60, 0)
tol_v = 500.                          # slab half-thickness (m)
xr, yr = utp.LL2ckmd(plate['lon'].values, plate['lat'].values, lon0, lat0, rot)
plate_xy = np.column_stack([(xr - x0)/1e3, (yr - y0)/1e3]); plate_z = plate['z'].values/1e3
mu1d_dof = (layered(xyz_mu[:, 2], den1d['z'].values, den1d['den'].values) *
            (layered(xyz_mu[:, 2], vel1d['z'].values, vel1d['vs'].values)*1e3)**2/1e9)      # per-DOF 1D mu (step lookup), as the notebook


def vsections(kind, filename):
    if kind == 'nu':
        vals_all, series, cbar_label, ext = nu - nu_bar, [-0.20, 0.20], "@~D@~@~n@~ = @~n@~ - @~n@~@-1D@- (amplified x2.5, clipped)", "a0.10f0.05"
    else:
        vals_all, series, cbar_label, ext = (mu - mu1d_dof)/mu1d_dof*100, [-100, 100], "@~m@~ anomaly rel. 1D (%) (amplified x2.5)", "a50f10"
    xmin, xmax = x_range; zmin, zmax = z_range
    region_xz = [xmin, xmax, zmin, zmax]
    ph = 4.0; pw = ph*(xmax - xmin)/(zmax - zmin); nrows = len(y_slices); my = 0.1
    fh = nrows*ph + (nrows - 1)*my
    fig = pygmt.Figure()
    pygmt.makecpt(cmap='roma', series=series, background=True)
    labels = ['(a)', '(b)', '(c)', '(d)']
    with fig.subplot(nrows=nrows, ncols=1, figsize=(f"{pw}c", f"{fh}c"), autolabel=False, sharex=True, sharey=True,
                     margins=f"0.15c/{my}c", frame=["WSne"]):
        pygmt.config(MAP_FRAME_TYPE="plain", FONT_ANNOT_PRIMARY="8p", MAP_FRAME_PEN='0.5p,black')
        for ip, ykm in enumerate(y_slices):
            ym = ykm*1e3
            with fig.set_panel(panel=[ip, 0]):
                xlab = ["xa20f10+lAlong-dip (km)", "ya20f10", "WSne"] if ip == nrows - 1 else ["xa20f10", "ya20f10", "Wsne"]
                with pygmt.config(FONT_LABEL="9p"):
                    fig.basemap(region=region_xz, projection="X?", frame=xlab)
                m = (np.abs(xyz_nu[:, 1] - ym) <= tol_v) & (xyz_nu[:, 0]/1e3 >= xmin) & (xyz_nu[:, 0]/1e3 <= xmax) & (xyz_nu[:, 2]/1e3 >= zmin)
                xk, zk = xyz_nu[m, 0]/1e3, xyz_nu[m, 2]/1e3
                ztop = z_top_interp(np.column_stack([xyz_nu[m, 0], np.full(m.sum(), ym)]))/1e3
                ok = ~np.isnan(ztop) & (zk <= ztop + 1e-6)
                bm = pygmt.blockmedian(data=np.column_stack([xk[ok], zk[ok], vals_all[m][ok]]), region=region_xz, spacing="1k/1k")
                g = pygmt.surface(data=bm, region=region_xz, spacing=(1, 1), tension=0.25)
                xx, zz = np.meshgrid(g.x.values, g.y.values)
                zt = z_top_interp(np.column_stack([xx.ravel()*1e3, np.full(xx.size, ym)])).reshape(xx.shape)/1e3
                g.values[(zz > zt) | np.isnan(zt)] = np.nan
                fig.grdimage(grid=g, cmap=True, nan_transparent=True)
                for d in (-20, -30, -40, -50):
                    fig.plot(x=[xmin, xmax], y=[d, d], pen="0.5p,white,--")
                xl = np.linspace(xmin, xmax, 400); zt1 = z_top_interp(np.column_stack([xl*1e3, np.full_like(xl, ym)]))/1e3
                v = ~np.isnan(zt1) & (zt1 >= zmin)
                if v.sum() > 2: fig.plot(x=xl[v], y=zt1[v], pen="1.2p,black")
                xl2 = np.linspace(xmin, xmax, 200)
                pz = griddata(plate_xy, plate_z, np.column_stack([xl2, np.full_like(xl2, ykm)]), method='linear')
                v = ~np.isnan(pz)
                if v.sum() > 2: fig.plot(x=xl2[v], y=pz[v], pen="2p,darkgray")
                with pygmt.config(FONT_LABEL="9p"):
                    fig.basemap(frame=["y+lDepth (km)"])
                fig.text(x=xmax - 2, y=zmax - 2, text=f"Along-strike = {ykm:.0f} km", font="10p,Helvetica-Bold,white",
                         justify="TR", fill="gray60", offset="0.1c/0.1c")
                fig.text(text=labels[ip], x=xmin + 1, y=zmin + 3, font="11p,Helvetica-Bold,black", justify="LB")
    with pygmt.config(FONT_ANNOT_PRIMARY="9p", FONT_LABEL="11p"):
        fig.colorbar(frame=[ext, f"x+l{cbar_label}"], position=f"x{pw + 0.4}c/{fh/2}c+w{fh*0.7:.1f}c/0.3c+v+jML+o2.0c/0+e0.2c")
    fig.savefig(filename, dpi=600)
    print("Saved:", filename)


maps('nu', outdir + "r22_nu_maps_horizontal.png")
vsections('nu', outdir + "r22_nu_vdip.png")
# mu versions (not needed: the mu slices are Figures S4-S5): maps('mu', ...) and vsections('mu', ...) still work
