"""Patch-level correlation between discriminator score s and backbone-kNN distance d_bb. Inference only. See README.md."""
import argparse, csv, json, os, sys
import numpy as np, torch, scipy.ndimage as ndimage
from scipy.stats import spearmanr
from types import SimpleNamespace

ap = argparse.ArgumentParser()
ap.add_argument("--configs", nargs="+", default=["base224", "gd224", "base288", "gd288"])
ap.add_argument("--classes", nargs="+", default="bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper".split())
ap.add_argument("--out", default="score_distance_corr.csv")
ap.add_argument("--bs", type=int, default=8)
a = ap.parse_args()
P = os.path.expanduser("~/Projects")
BASE, GD = P + "/simplenet_baseline", P + "/simplenet_srs_gd"
RB = BASE + "/results/MVTecAD_Results/simplenet_mvtec_paper/{r}/models/0/mvtec_{c}/"
RG = GD + "/results/MVTecAD_Results/simplenet_mvtec_srs/{r}_{c}/models/0/mvtec_{c}/"
# config -> (code dir, run dir template, resize, imagesize)
CFG = {"base224": (BASE, RB.replace("{r}", "baseline"), 256, 224), "gd224": (GD, RG.replace("{r}", "GD"), 256, 224),
       "base288": (BASE, RB.replace("{r}", "res288"), 329, 288), "gd288": (GD, RG.replace("{r}", "GDr288"), 329, 288)}
code = {c: CFG[c][0] for c in a.configs}
assert len(set(code.values())) == 1, "run one code dir per process (baseline vs srs_gd); call twice"
sys.path.insert(0, list(code.values())[0]); os.chdir(list(code.values())[0])
import evaluate as E, analysis, metrics

dev = torch.device("cuda")
cols = "config class n_patches spearman_all spearman_normal_imgs spearman_defect_imgs pearson_all i_auroc_here i_auroc_logged pixel_ap_here pixel_ap_logged".split()
out = os.path.expanduser("~/Projects/simplenet_srs_gd/analysis_final/") + a.out
done = set()
if os.path.exists(out):
    done = {(r["config"], r["class"]) for r in csv.DictReader(open(out))}
else:
    csv.writer(open(out, "w")).writerow(cols)

def corr(x, y):
    return float(spearmanr(x, y)[0]) if len(x) > 2 else float("nan")

@torch.no_grad()
def run(cfg, c, bs):
    _, _, rt, imsz = CFG[cfg]; R = CFG[cfg][1].format(c=c)
    args = SimpleNamespace(resize=rt, imagesize=imsz, seed=0, dataset="mvtec", data=os.path.expanduser("~/datasets/MVTec_ad"), batch_size=bs, workers=2)
    _, te, trl, tel = E.build_data(args, c)
    net = E.build_net(dev, imsz); E.load_ckpt(net, R + "last.pth")
    net.pre_projection.eval(); net.discriminator.eval()
    rng = np.random.RandomState(0); bank = []
    for b in trl:  # same bank recipe as evaluate.stage_analysis: 64 random patches / train image, seed 0
        emb, (h, w) = analysis.embed(net, b["image"])
        idx = np.concatenate([i * h * w + rng.choice(h * w, 64, replace=False) for i in range(len(b["image"]))])
        bank.append(emb[torch.from_numpy(idx).to(dev)])
    bank = torch.cat(bank)
    S, D, L, segs, masks, simg = [], [], [], [], [], []
    for b in tel:
        emb, (h, w) = analysis.embed(net, b["image"]); n = len(b["image"])
        s = -net.discriminator(net.pre_projection(emb)).reshape(-1)  # s = -D(adapter(feat)), patch grid
        d = analysis.nn_dist(emb, bank)                                   # d_bb: 1536-d backbone feature -> nearest bank patch
        S.append(s.reshape(n, -1).cpu()); D.append(d.reshape(n, -1).cpu())
        simg += s.reshape(n, -1).max(1).values.cpu().tolist(); L += b["is_anomaly"].tolist()
        segs += [ndimage.gaussian_filter(m, sigma=net.anomaly_segmentor.smoothing) for m in E.upsample(s.reshape(n, h, w), imsz)]
        masks += [m[0] for m in b["mask"].numpy()]
    S, D, L = torch.cat(S).numpy().astype(np.float64), torch.cat(D).numpy().astype(np.float64), np.array(L)
    nm, df = L == 0, L == 1
    hist = json.load(open(R + "training_stats.json"))["history"][-1]
    row = dict(config=cfg, **{"class": c}, n_patches=S.size, spearman_all=corr(S.ravel(), D.ravel()),
               spearman_normal_imgs=corr(S[nm].ravel(), D[nm].ravel()), spearman_defect_imgs=corr(S[df].ravel(), D[df].ravel()),
               pearson_all=float(np.corrcoef(S.ravel(), D.ravel())[0, 1]),
               i_auroc_here=metrics.compute_imagewise_retrieval_metrics(simg, L.tolist())["auroc"], i_auroc_logged=hist["i_auroc"],
               pixel_ap_here=E.pixel_metrics(segs, masks)["pixel_ap"], pixel_ap_logged=hist["pixel_ap"])
    return row

for cfg in a.configs:
    for c in a.classes:
        if (cfg, c) in done: continue
        for bs in (a.bs, 4, 2):
            try: row = run(cfg, c, bs); break
            except torch.cuda.OutOfMemoryError: torch.cuda.empty_cache(); print("OOM, retry smaller", flush=True)
        csv.DictWriter(open(out, "a"), cols).writerow(row); print(row, flush=True)
        torch.cuda.empty_cache()
