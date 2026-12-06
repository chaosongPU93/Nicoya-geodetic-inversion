"""Dump the top-boundary (marker 1) vertices of the inversion mesh to r22_mesh_top.npy (m), for masking the vertical sections in r22_nu_maps.py
(which runs in the pygmt environment without dolfin). usage (fenics env): python r22_dump_top.py"""
import numpy as np, dolfin as dl
mp = "/home/staff/chao/SSEinv/Nicoya/mesh/"; name = "nicoyaCKden_une_all"
mesh = dl.Mesh(mp + name + '.xml'); bd = dl.MeshFunction("size_t", mesh, mp + name + '_facet_region.xml')
idx = set(v.index() for f in dl.facets(mesh) if bd[f] == 1 for v in dl.vertices(f))
top = mesh.coordinates()[sorted(idx)]
np.save("/home/staff/chao/SSEinv/Nicoya/codes/revision_1/r22_mesh_top.npy", top)
print(len(top), top[:, 2].min(), top[:, 2].max())
