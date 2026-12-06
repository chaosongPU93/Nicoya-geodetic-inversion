# R1.6 / R2.3: Figure 2 of the manuscript (cell 44 of plt_mu_slices_CG2.ipynb) with
#   (R1.6) the Panel-B extent rectangle in panel (a) in different colors, and
#   (R2.3) the Slab2.0 interface added to panel (b) next to the Kyriakopoulos et al. interface (distinct line style + legend).
# The notebook's setup cells are executed unchanged; cell 44 is re-executed once per variant with only these substitutions:
#   - the rectangle pen,
#   - the Slab2.0 line + a legend in panel (b) (variants with SLAB2=True),
#   - fig3p_tri.show() removed, and the figure saved to codes/revision_1/.
# Variant "baseline" = cell 44 as it is (chartreuse rectangle, no Slab2.0): used to check that the notebook reproduces the submitted Figure 2.
# Run in the fenics_pygmt environment:  python r16_r23_fig2_variants.py
import os, sys, json, time
os.environ.setdefault("MPLBACKEND", "Agg")
t0 = time.time()
nbpath = "/home/staff/chao/SSEinv/Nicoya/codes/plt_mu_slices_CG2.ipynb"
outdir = "/home/staff/chao/SSEinv/Nicoya/codes/revision_1/"
slab2_grd = "/home/staff/chao/SSEinv/Nicoya/plateinterface/cam_slab2_dep_02.24.18.grd"
nb = json.load(open(nbpath))
src = lambda i: "".join(nb["cells"][i]["source"])

ns = {"__name__": "__main__"}
for i in (1, 3, 4, 5, 7, 8, 11, 13, 33, 41):          # imports, paths, helpers, mu grids, plate interface, slices, mesh cut
    print(f"--- executing notebook cell {i}  ({time.time()-t0:.0f} s)", flush=True)
    exec(compile(src(i), f"cell{i}", "exec"), ns)

import re
import pygmt
cell42 = src(42)   # the submitted Figure 2 comes from cell 42 (cut polygons); cell 44 is the triangulated comparison variant
assert "fig3p.show()" in cell42 and "pen='0.8p,chartreuse,-.'" in cell42 and "_elem_pen = '0.12p,black'" in cell42   # cell 42 uses the black pen of the submitted figure (it had gray35 until 2026-11-02)
base = re.sub(r"\bfig3p\b", "fig3p_tri", cell42.replace("fig3p.show()", ""))

# Slab2.0 along the same along-dip profile as the Kyriakopoulos et al. interface of panel (b); depth in km (negative down)
slab2_code = '''
    if SLAB2:
        _lon_s, _lat_s = utp.ckm2LLd(x_line*1e3 + x0, np.full_like(x_line, y_m_slice) + y0, lon0, lat0, -rot)
        _trk = pygmt.grdtrack(points=pd.DataFrame({"lon": _lon_s + 360.0, "lat": _lat_s}), grid=slab2_grd, newcolname="z")
        _vs = ~np.isnan(_trk["z"].values)
        print("Slab2.0 profile points:", _vs.sum(), " depth range (km):", np.nanmin(_trk["z"]), np.nanmax(_trk["z"]))
        fig3p_tri.plot(x=x_line[_vs], y=_trk["z"].values[_vs], pen=SLAB2_PEN)
'''
anchor = "        fig3p_tri.plot(x=x_line[valid], y=p_at_y[valid], pen='2p,darkgray')\n"
assert anchor in base
with_slab = base.replace(anchor, anchor + slab2_code, 1)
# the inserted block is at 4-space indentation inside "if len(x_dip) > 0:", i.e. after the "if valid.sum() > 2:" block
legend_code = '''
if SLAB2:
    _leg_b = '/tmp/gmt_3p_legend_B.txt'
    with open(_leg_b, 'w') as _f:
        _f.write('S 0.4c - 0.7056c - 2p,darkgray 0.9c Plate interface (irregular)\\n'
                 'S 0.4c - 0.7056c - ' + SLAB2_PEN + ' 0.9c Slab2.0 interface (regular)\\n')
    with pygmt.config(FONT_ANNOT_PRIMARY="6p"):
        fig3p_tri.legend(spec=_leg_b, position='jBL+o1.6c/0.1c', box='+gwhite+p0.4p,gray60')
'''
anchor2 = "# ═══ Shift up to Panel A"
assert anchor2 in with_slab
with_slab = with_slab.replace(anchor2, legend_code + "\n" + anchor2, 1)

OLD_CONT = """        fig3p_tri.grdcontour(grid=plate_grd, levels=5, limit='-100/-10',
                         annotation='20+f6p', pen='0.4p,darkgray')
        fig3p_tri.grdcontour(grid=plate_grd, levels=[-depth_km_h], pen='1.5p,darkgray')
"""
NEW_CONT = """        fig3p_tri.grdcontour(grid=plate_grd, levels=5, limit='-100/-10', pen='0.4p,darkgray')
        fig3p_tri.grdcontour(grid=plate_grd, levels=[-depth_km_h], pen='1.5p,darkgray')
        if CONT_SLAB2:   # Slab2.0 every 10 km except the slice depth, which gets its own (thicker) line with the same dash pattern
            if CONT_SLAB2 == "all":
                fig3p_tri.grdcontour(grid=slab2_shift, levels="-10,-30,-40,-50,-60,-70,-80,-90,-100", pen='0.3p,black,3_3:0')
            fig3p_tri.grdcontour(grid=slab2_shift, levels=[-depth_km_h], pen='0.8p,black,3_3:0')
        fig3p_tri.grdcontour(grid=plate_grd, levels=5, limit=CONT_LIMIT, annotation=CONT_ANNOT, pen='0.4p,darkgray', label_placement=CONT_LABELS)
"""
assert OLD_CONT in base
_g = pygmt.load_dataarray(slab2_grd); slab2_shift = _g.assign_coords(x=_g.x - 360.0)   # Slab2.0 grid in -180..180 longitudes
ns["slab2_shift"] = slab2_shift

def run_variant(name, rect_pen, slab2, slab2_pen="1.5p,black,-", dpi=300, elem_pen=None, cont=None):
    code = (with_slab if slab2 else base).replace("pen='0.8p,chartreuse,-.'", "pen=RECT_PEN")
    # cont: None = contours of panel (c) as in the submitted figure; "annot" = annotated like Figure 1 (every 10 km, 7 p, white@20 label box,
    # label placement "lLB/CT", black text, labels only for -10 to -60 km because the deeper contours are too close together); "annot_slab2" = same + Slab2.0 contours (black dashed)
    if cont:
        code = code.replace(OLD_CONT, NEW_CONT)
        ns.update(CONT_ANNOT="10+f5p,black+gwhite@20", CONT_LABELS="lLB/CT", CONT_LIMIT="-60/-10", CONT_SLAB2={"annot_slab2": "all", "annot_slab20": "20only"}.get(cont, False))
    if elem_pen: code = code.replace("_elem_pen = '0.12p,black'", f"_elem_pen = '{elem_pen}'")
    ns.update(RECT_PEN=rect_pen, SLAB2=slab2, SLAB2_PEN=slab2_pen, slab2_grd=slab2_grd)
    exec(compile(code, f"cell44_{name}", "exec"), ns)
    for ext, kw in (("png", dict(dpi=dpi)), ("pdf", {})):
        fn = outdir + f"r16_fig2_{name}.{ext}"
        ns["fig3p_tri"].savefig(fn, **kw)
    print(f"saved r16_fig2_{name}  ({time.time()-t0:.0f} s)", flush=True)

import sys
mode = sys.argv[1] if len(sys.argv) > 1 else "all"
if mode == "meshpen":     # which mesh edge pen reproduces the submitted Figure 2a?
    for nm, ep in (("base_gray35", "0.12p,gray35"), ("base_black012", "0.12p,black"), ("base_black025", "0.25p,black")):
        run_variant(nm, "0.8p,chartreuse,-.", False, dpi=600, elem_pen=ep)
elif mode == "final":     # chosen by Chao: solid gold rectangle (R1.6) + black dashed Slab2.0 line (R2.3); same base as the submitted figure
    # final (Chao, 2026-11-01): contour labels in (c) + the Slab2.0 -20 km contour only; the other variants were for comparison ("annot", "annot_slab2")
    for nm, ct in (("final", "annot_slab20"),):
        run_variant(nm, "1.5p,gold", True, slab2_pen="1.5p,black,8_4:0", dpi=600, elem_pen="0.12p,black", cont=ct)  # 8 pt dash / 4 pt gap = the white 1p "--" line of panel (b); a "-" at 1.5p would be 12/6 pt
else:
    ep = sys.argv[2] if len(sys.argv) > 2 else None
    run_variant("baseline", "0.8p,chartreuse,-.", False, dpi=600, elem_pen=ep)
    for nm, pen in (("orange", "1.5p,orange,-."), ("gold", "1.5p,gold,-."), ("white", "1.5p,white,-."), ("orange_solid", "1.5p,orange")):
        run_variant(nm, pen, True, elem_pen=ep)
print("done", f"{time.time()-t0:.0f} s")
