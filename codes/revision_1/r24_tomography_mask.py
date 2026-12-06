# R2.4: where is the DeShon et al. (2006) model perturbed from its 1D starting model?
# A node is "perturbed" if Vp or Vp/Vs differs from the 1D value at the same depth by more than 0.2%.
import pandas as pd, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

veldir = "/home/staff/chao/SSEinv/Nicoya/DeShon_2006GJI/"
datadir = "/home/staff/chao/SSEinv/Nicoya/data/"
outdir = "/home/staff/chao/SSEinv/Nicoya/codes/revision_1/"

v = pd.read_csv(veldir + "DeShon2006_3Dmodel.csv")
o = pd.read_csv(veldir + "DeShon2006_1Dmodel.csv", sep=r'\s+', skiprows=1, names=['z', 'vp1', 'vs1', 'vpvs1'])
m = v.merge(o, on='z')
m['dvs'] = m.vs / m.vs1 - 1
m['pert'] = ((m.vp / m.vp1 - 1).abs() > 2e-3) | ((m.vp_vs_ratio / m.vpvs1 - 1).abs() > 2e-3)
st = pd.read_csv(datadir + "CKfig6_data_final.csv")

# summary of perturbed nodes in boxes (0-65 km depth); NW box = region of the dark-blue anomaly in Fig 7b
mm = m[(m.z >= 0) & (m.z <= 65)]
def frac(name, lo, hi, la, lb):
    d = mm[mm.lon.between(lo, hi) & mm.lat.between(la, lb)]
    print('%-28s nodes %4d  perturbed %4d (%.0f%%)  max|dlnVs| %.3f' % (name, len(d), d.pert.sum(), 100 * d.pert.mean(), (d.vs / d.vs1 - 1).abs().max()))
frac('NW box (Fig 7b dark blue)', -86.9, -86.2, 10.1, 10.8)
frac('N of peninsula (lat>10.8)', -87.2, -84.4, 10.8, 11.6)
frac('offshore SW (lat<9.6)', -87.2, -84.4, 8.4, 9.6)
frac('peninsula window', -86.0, -84.8, 9.6, 10.7)
frac('whole model', -90, -80, 0, 20)

fig, ax = plt.subplots(1, 3, figsize=(16, 5.5), sharey=True)
for a, z in zip(ax, [13, 20, 35]):
    d = m[m.z == z]
    a.scatter(d.lon[~d.pert], d.lat[~d.pert], s=28, c='lightgray', marker='s', label='equal to 1D model')
    sc = a.scatter(d.lon[d.pert], d.lat[d.pert], s=40, c=d.dvs[d.pert], cmap='RdBu', vmin=-.25, vmax=.25, marker='s', edgecolor='k', lw=.3)
    a.plot(st.lon, st.lat, '^', c='green', ms=5, label='GNSS')
    a.add_patch(plt.Rectangle((-86.9, 10.1), 0.7, 0.7, fill=False, ec='m', lw=2))
    a.set_title('z = %d km' % z); a.set_xlim(-87.5, -84); a.set_ylim(8.4, 11.6); a.grid(alpha=.3)
ax[0].legend(loc='lower left', fontsize=8); plt.colorbar(sc, ax=ax[-1], label='dlnVs relative to 1D')
plt.tight_layout(); plt.savefig(outdir + 'r24_tomography_mask.png', dpi=100)
