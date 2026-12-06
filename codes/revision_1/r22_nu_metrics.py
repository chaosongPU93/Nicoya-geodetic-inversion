"""R2.2: metrics of the Poisson's-ratio tests, for Table 1 / Table S1 rows and the response.
Locking ratio = |s| / sqrt(78.5^2 + 16^2) over all fault nodes (as in plt_slip_inv_hetmu_nicoyaCK_locking_both.ipynb).
Table 1 / S1 convention in the submitted MS: percentages are computed from values ROUNDED to 2 decimals (peaks 0.96, 0.94, ...);
this script reports both that convention ('rounded') and unrounded values.
Output: r22_nu_metrics.csv
usage: python r22_nu_metrics.py
"""
import numpy as np, pandas as pd
rst = "/home/staff/chao/SSEinv/Nicoya/rst_locking/"
M = "nicoyaCKden_une_all"; b = "_lockboth_w11_gs3e+03_ds1e-05_"
amp = "DeShon3D_ref1D_2_hull_CG2"
models = {                      # label: (tag, mu family)
    "H":              "mul40u40",
    "S":              "mul55u25",
    "1D":             "DeShon1Dref",
    "Orig. 3D":       "DeShon3D_ref_1_hull_CG2",
    "3D":             amp,
    "H, nubar":       "mul40u40_nu0.269",
    "3D, nubar":      amp + "_nu0.269",
    "3D, nu(Vp/Vs)":  amp + "_nuVpVsPL",
    "H, nu(Vp/Vs)":   "mul40u40_nuVpVsPL",      # run 4 (reply to T. Becker): homogeneous mu, amplified variable nu
}
import os
models = {k: t for k, t in models.items() if os.path.exists(f"{rst}m_s_fault_{M}{b}{t}.txt")}     # skip runs not finished yet


def lock(t):
    m = np.loadtxt(f"{rst}m_s_fault_{M}{b}{t}.txt")
    return np.hypot(m[:, 0], m[:, 1]) / np.hypot(78.5e-3, 16e-3)


def potency(t):
    return np.loadtxt(f"{rst}moment_dip_{M}{b}{t}.txt")[2]


def misfit(t):
    import os
    if not os.path.exists(f"{rst}Lcurvelockboth_rs2e+08_{M}__{t}.txt"):
        return np.nan           # e.g. the 1D run has no L-curve file under this name
    L = np.loadtxt(f"{rst}Lcurvelockboth_rs2e+08_{M}__{t}.txt", ndmin=2)
    return L[L[:, 2] == 3e3][0, 0]


L = {k: lock(t) for k, t in models.items()}
P = {k: potency(t) for k, t in models.items()}
D = {k: misfit(t) for k, t in models.items()}
rows = []
for ref in ("H", "H, nubar"):
    for k in models:
        d = L[k] - L[ref]; N = L[ref].max()
        r2 = lambda x: np.round(x, 2)
        rows.append(dict(ref=ref, model=k, peak=L[k].max(), potency=P[k], misfit=D[k],
                         dMax_pct=100*(L[k].max()-N)/N, range_pct=100*(d.max()-d.min())/N,
                         dmin=d.min(), dmax=d.max(),
                         dMax_pct_rounded=100*(r2(L[k].max())-r2(N))/r2(N),
                         range_pct_rounded=100*(r2(d.max())-r2(d.min()))/r2(N),
                         potency_pct=100*(P[k]/P[ref]-1),
                         potency_pct_rounded=100*(np.round(P[k]/1e8, 2)/np.round(P[ref]/1e8, 2)-1)))
df = pd.DataFrame(rows)
df.to_csv("/home/staff/chao/SSEinv/Nicoya/codes/revision_1/r22_nu_metrics.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.float_format", lambda x: f"{x:.4f}")
print(df[df.ref == "H"][["model", "peak", "potency", "misfit", "dMax_pct", "range_pct", "dMax_pct_rounded",
                          "range_pct_rounded", "potency_pct", "potency_pct_rounded"]].to_string(index=False))
print()
print(df[df.ref == "H, nubar"][["model", "dMax_pct", "range_pct", "dMax_pct_rounded", "range_pct_rounded", "potency_pct"]].to_string(index=False))
print("\nsame-mu nu effect (new - same mu with nu=0.25):")
pairs = [("H, nubar", "H"), ("3D, nubar", "3D"), ("3D, nu(Vp/Vs)", "3D"), ("3D, nu(Vp/Vs)", "3D, nubar")]
if "H, nu(Vp/Vs)" in L:
    pairs += [("H, nu(Vp/Vs)", "H, nubar"), ("H, nu(Vp/Vs)", "H")]
for new, old in pairs:
    d = L[new] - L[old]
    print(f"  {new:14s} - {old:10s}: dLock [{d.min():+.4f}, {d.max():+.4f}] rms {d.std():.4f}  "
          f"dMax {100*(L[new].max()-L[old].max())/L['H'].max():+.2f}% of H peak  dPotency {100*(P[new]/P[old]-1):+.2f}%  "
          f"dMisfit {100*(D[new]/D[old]-1):+.2f}%")

if "H, nu(Vp/Vs)" in L:
    # can a variable nu in a homogeneous-mu model mimic the mu heterogeneity? and is the lateral-nu effect independent of mu?
    dnuH = L["H, nu(Vp/Vs)"] - L["H, nubar"]       # lateral nu only, mu homogeneous
    dnu3 = L["3D, nu(Vp/Vs)"] - L["3D, nubar"]     # lateral nu only, amplified 3D mu
    dmu = L["3D, nubar"] - L["H, nubar"]           # amplified 3D mu only, constant nu_bar
    N = L["H"].max()
    print("\npattern tests over %d fault nodes (locking-ratio differences):" % len(dmu))
    for nm, a, c in (("lateral nu in H vs mu effect (3D nubar - H nubar)", dnuH, dmu),
                     ("lateral nu in H vs lateral nu in 3D", dnuH, dnu3)):
        print(f"  {nm}: corr = {np.corrcoef(a, c)[0, 1]:+.3f}, rms ratio = {a.std()/c.std():.3f}, "
              f"range ratio = {(a.max()-a.min())/(c.max()-c.min()):.3f}")
    print(f"  ranges (% of H peak): lateral nu in H {100*(dnuH.max()-dnuH.min())/N:.1f}, lateral nu in 3D {100*(dnu3.max()-dnu3.min())/N:.1f}, "
          f"mu {100*(dmu.max()-dmu.min())/N:.1f}")
    # amplitude of the mu pattern explained by the nu pattern (least squares projection of dmu onto dnuH)
    g = (dnuH*dmu).sum()/(dnuH**2).sum(); res = dmu - g*dnuH
    print(f"  fraction of the mu-effect variance reproduced by the best-fit scaled nu pattern: {1 - res.var()/dmu.var():.3f} (scale {g:.2f})")
