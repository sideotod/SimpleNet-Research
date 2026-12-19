import json, os, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
R = os.path.expanduser("~/Projects/SimpleNet_General15_1216/classes"); D = os.path.expanduser("~/datasets/MVTec_ad")
cls = ["screw", "carpet", "grid", "capsule", "pill", "toothbrush"]
fig, ax = plt.subplots(len(cls), 3, figsize=(4.6, 1.55*len(cls)), dpi=200)
for i, c in enumerate(cls):
    k = json.load(open(f"{R}/{c}/kept.json"))[0]; types = json.load(open(f"{R}/{c}/types.json"))
    src = Image.open(f"{D}/{c}/train/good/{k['file']}").convert("RGB")
    N = Image.open(f"{R}/{c}/main/{k['key']}N.png").convert("RGB"); Dm = Image.open(f"{R}/{c}/main/{k['key']}D.png").convert("RGB")
    sz = src.size
    for j, (im, t) in enumerate([(src, "Source (train, normal)"), (N, "Regenerated normal"), (Dm, "Generated defect: " + types[k['typ']]['name'])]):
        a = ax[i, j]; a.imshow(im.resize(sz)); a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values(): s.set_visible(False)
        if i == 0 or True: a.set_title(t if i == 0 else (types[k['typ']]['name'] if j == 2 else ""), fontsize=5.5, pad=1.5)
        if j == 0: a.set_ylabel(c, fontsize=7)
plt.subplots_adjust(wspace=0.03, hspace=0.12, left=0.09, right=0.995, top=0.94, bottom=0.01)
plt.savefig("gen_examples.png"); print("ok", [json.load(open(f"{R}/{c}/kept.json"))[0]['key'] for c in cls])
