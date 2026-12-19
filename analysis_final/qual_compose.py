import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
b = np.load("qual_base224.npy", allow_pickle=True).item(); g = np.load("qual_gd224.npy", allow_pickle=True).item()
cls = ["screw", "carpet", "grid", "capsule", "pill", "toothbrush"]
fig, ax = plt.subplots(4, len(cls), figsize=(7.2, 4.9), dpi=200)
rows = ["Input", "Ground truth", "SimpleNet", "SSIDAR"]
for j, c in enumerate(cls):
    ims, ms = b[c]["images"][0], b[c]["masks"][0]
    panels = [ims, ms, b[c]["maps"][0], g[c]["maps"][0]]
    for i, p in enumerate(panels):
        a = ax[i, j]; a.set_xticks([]); a.set_yticks([])
        if i == 0: a.imshow(p)
        elif i == 1: a.imshow(p > 0.5, cmap="gray", vmin=0, vmax=1)
        else: a.imshow(ims); a.imshow(p, cmap="jet", alpha=0.55, vmin=0, vmax=1)
        for s in a.spines.values(): s.set_visible(False)
        if i == 0: a.set_title(c.replace("_", " "), fontsize=8)
        if j == 0: a.set_ylabel(rows[i], fontsize=8)
plt.subplots_adjust(wspace=0.03, hspace=0.03, left=0.08, right=0.995, top=0.94, bottom=0.01)
plt.savefig("qual_fig.png"); print("ok")
