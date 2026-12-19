import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
b = {}; g = {}
for f in ["qual_base224.npy", "qual2_base224.npy"]: b.update(np.load(f, allow_pickle=True).item())
for f in ["qual_gd224.npy", "qual2_gd224.npy"]: g.update(np.load(f, allow_pickle=True).item())
CLS = ['bottle','cable','capsule','carpet','grid','hazelnut','leather','metal_nut','pill','screw','tile','toothbrush','transistor','wood','zipper']
print(sorted(b), len(b), len(g))
def fig(cl, out):
    fg, ax = plt.subplots(4, len(cl), figsize=(1.0*len(cl)+0.5, 4.3), dpi=200)
    rows = ["Input", "GT", "SimpleNet", "SSIDAR"]
    for j, c in enumerate(cl):
        ims, ms = b[c]["images"][0], b[c]["masks"][0]
        for i, p in enumerate([ims, ms, b[c]["maps"][0], g[c]["maps"][0]]):
            a = ax[i, j]; a.set_xticks([]); a.set_yticks([])
            if i == 0: a.imshow(p)
            elif i == 1: a.imshow(p > 0.5, cmap="gray", vmin=0, vmax=1)
            else: a.imshow(ims); a.imshow(p, cmap="jet", alpha=0.55, vmin=0, vmax=1)
            for s in a.spines.values(): s.set_visible(False)
            if i == 0: a.set_title(c.replace("_", " "), fontsize=6)
            if j == 0: a.set_ylabel(rows[i], fontsize=6)
    plt.subplots_adjust(wspace=0.03, hspace=0.03, left=0.07, right=0.995, top=0.93, bottom=0.01)
    plt.savefig(out); plt.close()
fig(CLS[:8], "qual_app1.png"); fig(CLS[8:], "qual_app2.png"); print("ok")
