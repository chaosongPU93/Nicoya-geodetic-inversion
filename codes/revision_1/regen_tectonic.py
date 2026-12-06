# Regenerate figures/nicoya_tectonic.pdf (Figure 1) from codes/plt_nicoya_tectonic.ipynb, cell 8, with a chosen legend label.
# Usage: python regen_tectonic.py <outfile> [old_label new_label]
import os, sys, json
os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, "/home/staff/chao/SSEinv/Nicoya/codes")
nb = json.load(open("/home/staff/chao/SSEinv/Nicoya/codes/plt_nicoya_tectonic.ipynb"))
src = lambda i: "".join(nb["cells"][i]["source"])
ns = {"__name__": "__main__"}
for i in (0, 1, 2, 3, 4, 7):
    exec(compile(src(i), f"cell{i}", "exec"), ns)
code = src(8)
out = sys.argv[1]
if len(sys.argv) > 3:
    assert sys.argv[2] in code
    code = code.replace(sys.argv[2], sys.argv[3])
assert "fig.show()" in code and "fig.savefig(figpath + figname)" in code
code = code.replace("fig.show()", "").replace("fig.savefig(figpath + figname)", f"fig.savefig({out!r})")
exec(compile(code, "cell8", "exec"), ns)
print("saved", out)
