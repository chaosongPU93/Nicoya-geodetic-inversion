"""Forward-only audit: station displacements for a FIXED slip under different nu fields.
Mirrors slip_inv_hetmu3Dnu_nicoyaCK_locking_both.py (PDEVarf weak form, mesh, mu, quadrature).
usage: python audit_forward.py <variant>
variants: ori_nu025, ori_nuvar, ori_nu0269, ori_nu030, amp_nu025, amp_nuvar, ... H_nuPL, H_nuPL_c5, H_nuPL_self
"""
import os, sys, time
os.environ['OMP_NUM_THREADS'] = '10'; os.environ['OPENBLAS_NUM_THREADS'] = '10'; os.environ['MKL_NUM_THREADS'] = '10'
sys.path.insert(0, "/home/staff/chao/SSEinv/Nicoya/codes")
import numpy as np, pandas as pd
import dolfin as dl, ufl
import utils as ut
dl.parameters["form_compiler"]["quadrature_degree"] = 5
dl.parameters["form_compiler"]["optimize"] = True
import logging
logging.getLogger('FFC').setLevel(logging.WARNING); logging.getLogger('UFL').setLevel(logging.WARNING)
dl.set_log_active(False)

variant = sys.argv[1]
t0 = time.time()
def tp(msg): print(f"[{time.time()-t0:7.1f}s] {msg}", flush=True)

cfg = {  # (mu contrast, slip tag, nu spec)
    "ori_nu025": (1.0, "DeShon3D_ref_1_hull_CG2", ("const", 0.25)),
    "ori_nuvar": (1.0, "DeShon3D_ref_1_hull_CG2", ("var", 1.0)),
    "ori_nu0269": (1.0, "DeShon3D_ref_1_hull_CG2", ("const", 0.269415237)),
    "ori_nu030": (1.0, "DeShon3D_ref_1_hull_CG2", ("const", 0.30)),
    "amp_nu025": (2.5, "DeShon3D_ref1D_2_hull_CG2", ("const", 0.25)),
    "amp_nuvar": (2.5, "DeShon3D_ref1D_2_hull_CG2", ("var", 2.5)),
    "amp_nubar": (2.5, "DeShon3D_ref1D_2_hull_CG2", ("const", 0.269415237)),
    "amp_nuPL": (2.5, "DeShon3D_ref1D_2_hull_CG2", ("powerlaw", 2.5)),   # r' = r_1D (r/r_1D)^2.5, clip [0.05, 0.45]
    # self-consistency: forward of each new inversion's OWN slip, to be compared with its d_cal
    "amp_nubar_self": (2.5, "DeShon3D_ref1D_2_hull_CG2_nu0.269", ("const", 0.269415237)),
    "amp_nuPL_self": (2.5, "DeShon3D_ref1D_2_hull_CG2_nuVpVsPL", ("powerlaw", 2.5)),
    "H_nubar_self": (None, "mul40u40_nu0.269", ("const", 0.269415237)),   # homogeneous mu = 40 GPa
    "H_nuPL": (None, "mul40u40_nu0.269", ("powerlaw", 2.5)),    # H mu + PL nu x2.5 on the H(nu_bar) slip: prediction for run 4
    "H_nuPL_c5": (None, "mul40u40_nu0.269", ("powerlaw", 5.0)),  # same, nu anomaly x5 (bounding test, clip [0.05, 0.45] active)
    "H_nuPL_self": (None, "mul40u40_nuVpVsPL", ("powerlaw", 2.5)),   # run 4 own slip, to compare with its d_cal
    "H_nu025_old": (None, "mul40u40", ("const", 0.25)),   # OLD H slip (paper), nu = 0.25: compare with old d_cal_..._mul40u40.txt
}[variant]
contrast, slip_tag, nu_spec = cfg
dim = 3; k = 2

# ---------- data / models (as in the inversion script) ----------
lon0, lat0, rot = -84, 7, 45
x0, y0 = 130e3, 350e3
datadir = "/home/staff/chao/SSEinv/Nicoya/data/"
data = pd.read_csv(datadir + "CKfig6_data_final.csv", sep=",", skiprows=1,
                   names=['lon', 'lat', 'vx_Car', 'vy_Car', 'vz_Car', 'vx_std_Car', 'vy_std_Car', 'vz_std_Car'])
x_rot, y_rot = ut.LL2ckmd(data['lon'], data['lat'], lon0, lat0, rot)
data['x'], data['y'] = (x_rot - x0) / 1e3, (y_rot - y0) / 1e3
targets = np.zeros([len(data), 3])
targets[:, 0] = np.array(data['x']) * 1e3; targets[:, 1] = np.array(data['y']) * 1e3

veldir = "/home/staff/chao/SSEinv/Nicoya/DeShon_2006GJI/"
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

meshname = "nicoyaCKden_une_all"
meshpath = "/home/staff/chao/SSEinv/Nicoya/mesh/"
mesh = dl.Mesh(meshpath + meshname + '.xml')
boundaries = dl.MeshFunction("size_t", mesh, meshpath + meshname + '_facet_region.xml')
top, bottom, fault = 1, 2, 7
n = dl.FacetNormal(mesh)
ds = dl.Measure("ds")(domain=mesh, subdomain_data=boundaries)
dS = dl.Measure("dS")(domain=mesh, subdomain_data=boundaries)

if contrast is None:     # homogeneous model
    mu = dl.Constant(40.0)
else:
    vs_f, den_f, mu_f, _ = ut.process_velocity_models_hull(vel3d, vel1d, den1d, mesh, CG_mu_degree=2, verbose=False)
    mu = ut.scale_shear_modulus_by_1d(mu_f, vel1d, den1d, contrast, min_mu=None, verbose=False)
if nu_spec[0] == "var":
    nu, _ = ut.build_poisson_ratio_hull(vel3d, vel1d, mu.function_space(), nu_base=0.25,
                                        contrast_factor=nu_spec[1], verbose=False)
    tp(f"nu field: {nu.vector().min():.4f} to {nu.vector().max():.4f}")
elif nu_spec[0] == "powerlaw":
    Vnu = mu.function_space() if contrast is not None else dl.FunctionSpace(mesh, "CG", 2)   # H mu is a constant: CG2 as in the inversion
    nu, _ = ut.build_poisson_ratio_hull(vel3d, vel1d, Vnu, contrast_factor=nu_spec[1],
                                        verbose=False, scaling='powerlaw', clip=(0.05, 0.45))
    tp(f"nu field (powerlaw, clipped): {nu.vector().min():.4f} to {nu.vector().max():.4f}")
else:
    nu = dl.Constant(nu_spec[1]); tp(f"nu constant {nu_spec[1]}")
if contrast is not None: tp(f"mu {mu.vector().min():.2f}-{mu.vector().max():.2f} GPa")
else: tp("mu homogeneous 40 GPa")

# ---------- operators (copied from the inversion script) ----------
def AEsigma(s, mu, nu):
    return 1./(2.*mu)*(s - nu/(1 + nu*(dim-2))*ufl.tr(s)*ufl.Identity(dim))
def asym(s):
    return ufl.as_vector([s[1, 2] - s[2, 1], s[2, 0] - s[0, 2], s[0, 1] - s[1, 0]])
def dir_strike(n):
    z_dir = dl.Constant((0., 0., 1.)); nz = ufl.cross(n, z_dir)
    return nz / ufl.sqrt(ufl.dot(nz, nz))
def dir_dip(n):
    return ufl.cross(dir_strike(n), n)

BDM = dl.VectorFunctionSpace(mesh, "BDM", k)
DGv = dl.VectorFunctionSpace(mesh, "DG", k-1)
DGr = dl.VectorFunctionSpace(mesh, "DG", k-1)
Vu = dl.FunctionSpace(mesh, dl.MixedElement([BDM.ufl_element(), DGv.ufl_element(), DGr.ufl_element()]))
Vm = dl.VectorFunctionSpace(mesh, "CG", degree=1, dim=2)
tp(f"state dofs {Vu.dim()}, slip dofs {Vm.dim()}")

slip_vec = np.loadtxt("/home/staff/chao/SSEinv/Nicoya/rst_locking/slip_inferred_" + meshname +
                      f"_lockboth_w11_gs3e+03_ds1e-05_{slip_tag}.txt")
assert slip_vec.shape[0] == Vm.dim(), (slip_vec.shape, Vm.dim())
m = dl.Function(Vm); m.vector().set_local(slip_vec); m.vector().apply("")
tp(f"slip |max| = {np.abs(slip_vec).max():.5f} m/yr")

u = dl.TrialFunction(Vu); p = dl.TestFunction(Vu)
sigma, uu, r = dl.split(u); tau, w, q = dl.split(p)
m_strike, m_dip = dl.split(m)
F = ufl.inner(AEsigma(sigma, mu, nu), tau)*ufl.dx \
    + ufl.inner(ufl.div(tau), uu)*ufl.dx \
    + ufl.inner(asym(tau), r)*ufl.dx \
    + ufl.inner(ufl.div(sigma), w)*ufl.dx \
    + ufl.inner(asym(sigma), q)*ufl.dx \
    - ufl.inner(dir_strike(n('+')) * ufl.avg(m_strike) + dir_dip(n('+')) * ufl.avg(m_dip),
                tau('+')*n('+'))*dS(fault)
a, L = dl.lhs(F), dl.rhs(F)
zero_tensor = dl.Expression((("0.", "0.", "0."), ("0.", "0.", "0."), ("0.", "0.", "0.")), degree=0)
bc = dl.DirichletBC(Vu.sub(0), zero_tensor, boundaries, top)
A, b = dl.assemble_system(a, L, bc)
tp("assembled")
solver = dl.PETScLUSolver("mumps")
sol = dl.Function(Vu)
solver.solve(A, sol.vector(), b)
tp("solved")

disp = sol.sub(1)
out = np.zeros((len(targets), 3))
for i, t in enumerate(targets):
    try:
        out[i] = disp(t[0], t[1], t[2])
    except RuntimeError:
        out[i] = disp(t[0], t[1], t[2] - 1.0)   # 1 m below, if the point sits exactly on the boundary
np.savetxt(f"/home/staff/chao/SSEinv/Nicoya/codes/revision_1/audit_nu/audit_fwd_{variant}.txt", out)
tp(f"done; max |u| = {np.abs(out).max():.5f} m/yr")
