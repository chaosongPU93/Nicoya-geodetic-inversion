# Coauthor request (final round): Figure 9d (3D coseismic slip) with the same color range and ticks as Figure 9b (Kyriakopoulos and Newman, 2016):
# 0-4 m, annotation and ticks every 1 m. The (c)-(d) pair is made by cell 20 of plt_slip_inv_hetmu_nicoyaCK_coseis.ipynb
# (output nicoyaCKden_une_all_inter_and_coseis_preferred.pdf), which the author combines with panels (a)-(b) of K&N (2016) in Illustrator.
# Setup cells of the notebook are executed unchanged; cell 20 is re-executed with only these substitutions: no fig.show(), the output path, and (mode "final")
# maxslip 3.6 -> 4.0, the slip colorbar frame "a1f1", and "(3D)" added to both panel titles (as in the combined Figure 9).
# Run from codes/ in the fenics_pygmt environment:  python revision_1/r25_fig9cd_cbar4m.py [baseline|final]
import os, sys, json, time
os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, "/home/staff/chao/SSEinv/Nicoya/codes")
mode = sys.argv[1] if len(sys.argv) > 1 else "final"
nb = json.load(open("/home/staff/chao/SSEinv/Nicoya/codes/plt_slip_inv_hetmu_nicoyaCK_coseis.ipynb"))
src = lambda i: "".join(nb["cells"][i]["source"])
ns = {"__name__": "__main__"}
t0 = time.time()
for i in range(1, 13):
    print(f"--- cell {i} ({time.time()-t0:.0f} s)", flush=True)
    exec(compile(src(i), f"cell{i}", "exec"), ns)
code = src(20)
assert "fig.show()" in code and "maxslip = 3.6  # used for gamma=2.5e2/3e2" in code
out = {"baseline": "/tmp/r25_baseline_preferred.pdf", "final": "/home/staff/chao/SSEinv/Nicoya/figures/coseis/nicoyaCKden_une_all_inter_and_coseis_preferred_cbar4m.pdf"}[mode]
code = code.replace("fig.show()", "")
code = code.replace('    if flag_savefig:\n        figname = meshname + "_inter_and_coseis_preferred.pdf"\n        fig.savefig(figpath + figname)\n        print(figpath + figname)',
                    f'    fig.savefig({out!r})\n    print({out!r})')
assert f"fig.savefig({out!r})" in code
if mode == "final":
    a = 'frame=[f"a{slip_step*5}f{slip_step}", "x+lCoseismic slip magnitude", "y+l(m)"]'
    assert a in code
    code = code.replace(a, 'frame=["a1f1", "x+lCoseismic slip magnitude", "y+l(m)"]')
    code = code.replace("maxslip = 3.6  # used for gamma=2.5e2/3e2", "maxslip = 4.0  # same range as Figure 9b (K&N 2016)")
    s = 'mu_model_strings = ["Interseismic locking ratio", "Coseismic slip magnitude"]'
    assert s in code
    code = code.replace(s, 'mu_model_strings = ["Interseismic locking ratio (3D)", "Coseismic slip magnitude (3D)"]')   # panel titles only; colorbar labels keep their text
exec(compile(code, "cell20", "exec"), ns)
print("done", f"{time.time()-t0:.0f} s")
