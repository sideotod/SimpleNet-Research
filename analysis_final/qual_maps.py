"""Qualitative anomaly maps (inference only): for each class, the first test image of the first two defect types (alphabetical by path; no cherry-picking)."""
import argparse, os, sys
import numpy as np, torch, scipy.ndimage as ndimage
from types import SimpleNamespace
ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--classes", nargs="+", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args(); P = os.path.expanduser("~/Projects")
BASE, GD = P + "/simplenet_baseline", P + "/simplenet_srs_gd"
RB = BASE + "/results/MVTecAD_Results/simplenet_mvtec_paper/{r}/models/0/mvtec_{c}/"
RG = GD + "/results/MVTecAD_Results/simplenet_mvtec_srs/{r}_{c}/models/0/mvtec_{c}/"
CFG = {"base224": (BASE, RB.replace("{r}", "baseline"), 256, 224), "gd224": (GD, RG.replace("{r}", "GD"), 256, 224),
       "base288": (BASE, RB.replace("{r}", "res288"), 329, 288), "gd288": (GD, RG.replace("{r}", "GDr288"), 329, 288)}
code, R0, rt, imsz = CFG[a.config]; sys.path.insert(0, code); os.chdir(code)
import evaluate as E, analysis
dev = torch.device("cuda"); out = {}
mean = np.array([0.485, 0.456, 0.406]); std = np.array([0.229, 0.224, 0.225])
@torch.no_grad()
def run(c):
    args = SimpleNamespace(resize=rt, imagesize=imsz, seed=0, dataset="mvtec", data=os.path.expanduser("~/datasets/MVTec_ad"), batch_size=4, workers=2)
    _, te, trl, tel = E.build_data(args, c)
    net = E.build_net(dev, imsz); E.load_ckpt(net, R0.format(c=c) + "last.pth"); net.pre_projection.eval(); net.discriminator.eval()
    lo, hi, cand = 1e9, -1e9, []
    for b in tel:
        emb, (h, w) = analysis.embed(net, b["image"]); n = len(b["image"])
        s = -net.discriminator(net.pre_projection(emb)).reshape(-1)
        segs = [ndimage.gaussian_filter(m, sigma=net.anomaly_segmentor.smoothing) for m in E.upsample(s.reshape(n, h, w), imsz)]
        for k in range(n):
            lo, hi = min(lo, float(segs[k].min())), max(hi, float(segs[k].max()))
            if int(b["is_anomaly"][k]) == 1:
                img = (b["image"][k].permute(1, 2, 0).numpy() * std + mean).clip(0, 1)
                cand.append((str(b["image_path"][k]), img, b["mask"][k][0].numpy(), segs[k]))
    cand.sort(key=lambda t: t[0]); types = []; pick = []
    for t in cand:
        d = t[0].split("/")[-2]
        if d not in types: types.append(d); pick.append(t)
        if len(pick) == 2: break
    return dict(paths=[p[0] for p in pick], images=np.stack([(p[1] * 255).astype(np.uint8) for p in pick]), masks=np.stack([p[2] for p in pick]),
                maps=np.stack([((p[3] - lo) / (hi - lo + 1e-12)).astype(np.float32) for p in pick]))
for c in a.classes:
    out[c] = run(c); print(c, out[c]["paths"], flush=True); torch.cuda.empty_cache()
np.save(a.out, out, allow_pickle=True)
