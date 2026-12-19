"""Hypothesis checks for SSIDAR (inference only): probe strength vs real defects (H0), direction vs normal-variation subspace (H1),
probe separability / regression fit of the trained discriminator (H2), adapter-space vs backbone-space distances (H3)."""
import argparse, csv, json, os, sys
import numpy as np, torch, torch.nn.functional as F
from scipy.stats import spearmanr
from types import SimpleNamespace

ap = argparse.ArgumentParser()
ap.add_argument("--configs", nargs="+", default=["gd224"])
ap.add_argument("--classes", nargs="+", default="bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper".split())
ap.add_argument("--out", default="hyp_check.csv")
ap.add_argument("--bs", type=int, default=4)
ap.add_argument("--src_per_img", type=int, default=100)
a = ap.parse_args()
P = os.path.expanduser("~/Projects")
BASE, GD = P + "/simplenet_baseline", P + "/simplenet_srs_gd"
RB = BASE + "/results/MVTecAD_Results/simplenet_mvtec_paper/{r}/models/0/mvtec_{c}/"
RG = GD + "/results/MVTecAD_Results/simplenet_mvtec_srs/{r}_{c}/models/0/mvtec_{c}/"
CFG = {"base224": (BASE, RB.replace("{r}", "baseline"), 256, 224), "gd224": (GD, RG.replace("{r}", "GD"), 256, 224),
       "base288": (BASE, RB.replace("{r}", "res288"), 329, 288), "gd288": (GD, RG.replace("{r}", "GDr288"), 329, 288)}
code = {CFG[c][0] for c in a.configs}; assert len(code) == 1
sys.path.insert(0, list(code)[0]); os.chdir(list(code)[0])
import evaluate as E, analysis
SELF_K, TRANS_K, COLL = (0.5, 2.0), (1.0, 2.5), 1.5  # synth.SRS
dev = torch.device("cuda")
out = os.path.expanduser("~/Projects/simplenet_srs_gd/analysis_final/") + a.out

def nn(q, qimg, bank, bimg, chunk=1024):
    """nearest bank entry among OTHER images (qimg=None: no exclusion)"""
    b2 = (bank ** 2).sum(1); D, I = [], []
    for s in range(0, len(q), chunk):
        x = q[s:s + chunk]; d = (x ** 2).sum(1, keepdim=True) + b2[None] - 2 * x @ bank.T
        if qimg is not None: d.masked_fill_(qimg[s:s + chunk, None] == bimg[None], float("inf"))
        m, i = d.min(1); D.append(m.clamp_min(0).sqrt()); I.append(i)
    return torch.cat(D), torch.cat(I)

def q(x, ps=(5, 25, 50, 75, 95)):
    x = np.asarray(x, dtype=np.float64); return [float(np.percentile(x, p)) for p in ps] if len(x) else [float("nan")] * len(ps)

def auroc(pos, neg):
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]; return float(roc_auc_score(y, np.r_[pos, neg])) if len(pos) and len(neg) else float("nan")

def sub_energy(V, r):  # V: 1536 x k orthonormal; r: n x 1536 -> share of squared norm inside span(V)
    return ((r @ V) ** 2).sum(1) / (r ** 2).sum(1).clamp_min(1e-12)

@torch.no_grad()
def run(cfg, c, bs):
    _, _, rt, imsz = CFG[cfg]; R = CFG[cfg][1].format(c=c)
    args = SimpleNamespace(resize=rt, imagesize=imsz, seed=0, dataset="mvtec", data=os.path.expanduser("~/datasets/MVTec_ad"), batch_size=bs, workers=2)
    _, te, trl, tel = E.build_data(args, c)
    net = E.build_net(dev, imsz); E.load_ckpt(net, R + "last.pth")
    net.pre_projection.eval(); net.discriminator.eval()
    m = float(getattr(net, "dsc_margin", 0.5))
    g = torch.Generator().manual_seed(0); gen = torch.Generator(device=dev).manual_seed(1234)
    bank, bimg, src, simg = [], [], [], []; iid = 0
    for b in trl:
        emb, (h, w) = analysis.embed(net, b["image"]); n = len(b["image"]); Pn = h * w
        for k in range(n):
            sel = torch.randperm(Pn, generator=g)[:64].to(dev); bank.append(emb[k * Pn + sel]); bimg.append(torch.full((64,), iid, device=dev))
            sl = torch.randperm(Pn, generator=g)[:a.src_per_img].to(dev); src.append(emb[k * Pn + sl]); simg.append(torch.full((len(sl),), iid, device=dev)); iid += 1
    bank, bimg, src, simg = torch.cat(bank), torch.cat(bimg), torch.cat(src), torch.cat(simg)
    ldist, _ = nn(bank, bimg, bank, bimg); r_med = ldist.median().clamp_min(1e-8)
    # SRS probes exactly as synth.srs_probes (iso_frac 0): 50/50 self-extrapolation / transplant
    N = len(src); nd, ni = nn(src, simg, bank, bimg); Ri = src - bank[ni]
    Rb = bank - bank[nn(bank, bimg, bank, bimg)[1]]; Rbn = Rb.norm(dim=1).clamp_min(1e-8)
    kind = (torch.rand(N, generator=gen, device=dev) >= 0.5).long()
    ks = SELF_K[0] + (SELF_K[1] - SELF_K[0]) * torch.rand(N, generator=gen, device=dev)
    kt = TRANS_K[0] + (TRANS_K[1] - TRANS_K[0]) * torch.rand(N, generator=gen, device=dev)
    j = torch.randint(0, len(bank), (N,), generator=gen, device=dev)
    for _ in range(50):
        bad = bimg[j] == simg
        if not bad.any(): break
        j[bad] = torch.randint(0, len(bank), (int(bad.sum()),), generator=gen, device=dev)
    delta = torch.where((kind == 0)[:, None], ks[:, None] * Ri, kt[:, None] * nd[:, None] * Rb[j] / Rbn[j, None])
    z = src + delta; dz, _ = nn(z, simg, bank, bimg); acc = dz >= COLL * nd
    y = dz / r_med
    # adapter space
    bank_ad = net.pre_projection(bank); ldist_ad, _ = nn(bank_ad, bimg, bank_ad, bimg); r_med_ad = ldist_ad.median().clamp_min(1e-8)
    z_ad = net.pre_projection(z); dz_ad, _ = nn(z_ad, simg, bank_ad, bimg); y_ad = dz_ad / r_med_ad
    s_probe = -net.discriminator(z_ad).reshape(-1)
    s_src = -net.discriminator(net.pre_projection(src)).reshape(-1)
    # normal-variation subspace from training residuals
    C = Ri.T @ Ri; ev, V = torch.linalg.eigh(C); ev, V = ev.flip(0), V.flip(1)
    cum = (ev / ev.sum()).cumsum(0); k90 = int((cum < 0.9).sum()) + 1
    V16, V64, V90 = V[:, :16], V[:, :64], V[:, :k90]
    # test patches
    nm = {"d": [], "d_ad": [], "s": [], "res": [], "pos": []}; df = {"d": [], "d_ad": [], "s": [], "res": []}; rng = np.random.RandomState(0)
    for b in tel:
        emb, (h, w) = analysis.embed(net, b["image"]); n = len(b["image"]); lab = b["is_anomaly"].numpy()
        mk = F.adaptive_avg_pool2d(b["mask"].float().to(dev), (h, w)).reshape(n, -1)  # fraction of the patch covered by the defect
        d, ix = nn(emb, None, bank, bimg); ea = net.pre_projection(emb); d_ad, _ = nn(ea, None, bank_ad, bimg)
        s = -net.discriminator(ea).reshape(-1); res = emb - bank[ix]
        for k in range(n):
            sl = slice(k * h * w, (k + 1) * h * w)
            if lab[k] == 0:
                keep = torch.from_numpy(rng.choice(h * w, 40, replace=False)).to(dev)
                for key, v in (("d", d), ("d_ad", d_ad), ("s", s), ("res", res)): nm[key].append(v[sl][keep])
            else:
                core = mk[k] >= 0.5
                for key, v in (("d", d), ("d_ad", d_ad), ("s", s), ("res", res)): df[key].append(v[sl][core])
    nm = {k: torch.cat(v) for k, v in nm.items() if v}; df = {k: torch.cat(v) for k, v in df.items() if v}
    nd_y, df_y = nm["d"] / r_med, df["d"] / r_med
    pa = acc.cpu().numpy().astype(bool); yp = y.cpu().numpy()[pa]; yad = y_ad.cpu().numpy()[pa]
    row = dict(config=cfg, **{"class": c}, n_src=N, n_def_core=len(df_y), n_norm_test=len(nd_y), accept=float(pa.mean()), r_med=float(r_med), m=m,
               # H0: distances in units of the median normal leave-image-out NN distance
               y_probe_q=q(yp), y_defect_q=q(df_y.cpu()), y_normal_test_q=q(nd_y.cpu()),
               frac_defect_below_probe_median=float((df_y.cpu().numpy() < np.median(yp)).mean()),
               frac_defect_below_probe_q25=float((df_y.cpu().numpy() < np.percentile(yp, 25)).mean()),
               # H3: same in adapter space
               yad_probe_q=q(yad), yad_defect_q=q((df["d_ad"] / r_med_ad).cpu()), yad_normal_test_q=q((nm["d_ad"] / r_med_ad).cpu()),
               frac_defect_below_probe_median_ad=float(((df["d_ad"] / r_med_ad).cpu().numpy() < np.median(yad)).mean()),
               # H1: energy of residual inside the normal-variation subspace (train residual PCA)
               k90=k90)
    for name, Vk in (("k16", V16), ("k64", V64), ("k90", V90)):
        row["en_" + name] = {"train": float(sub_energy(Vk, Ri).mean()), "normal_test": float(sub_energy(Vk, nm["res"]).mean()),
                              "defect": float(sub_energy(Vk, df["res"]).mean()), "probe": float(sub_energy(Vk, delta[acc]).mean()),
                              "random": float(Vk.shape[1] / 1536)}
    h2 = 768
    row["layer3_energy"] = {"train": float((Ri[:, h2:] ** 2).sum(1).div((Ri ** 2).sum(1)).mean()), "normal_test": float((nm["res"][:, h2:] ** 2).sum(1).div((nm["res"] ** 2).sum(1)).mean()),
                            "defect": float((df["res"][:, h2:] ** 2).sum(1).div((df["res"] ** 2).sum(1)).mean()), "probe": float((delta[acc][:, h2:] ** 2).sum(1).div((delta[acc] ** 2).sum(1)).mean())}
    cos = (df["res"] * df["res"]).sum(1)  # placeholder to keep shape logic simple; not used
    # H2: discriminator on probes vs real
    sp, sn, sd = s_probe[acc].cpu().numpy(), nm["s"].cpu().numpy(), df["s"].cpu().numpy()
    row.update(s_probe_q=q(sp), s_normal_q=q(sn), s_defect_q=q(sd), s_src_normal_train_q=q(s_src.cpu()),
               auroc_probe_vs_normal=auroc(sp, sn), auroc_defect_vs_normal=auroc(sd, sn),
               frac_defect_above_normal_p99=float((sd > np.percentile(sn, 99)).mean()), frac_probe_above_normal_p99=float((sp > np.percentile(sn, 99)).mean()),
               target_m_plus_y_median=float(np.median(m + yp)), s_probe_minus_target_median=float(np.median(sp - (m + yp))),
               spearman_s_probe_y=float(spearmanr(sp, yp)[0]), spearman_s_probe_yad=float(spearmanr(sp, yad)[0]),
               spearman_s_defect_d=float(spearmanr(sd, df["d"].cpu().numpy())[0]) if len(sd) > 2 else float("nan"))
    from scipy.stats import rankdata
    hi = (nm["d"] >= torch.quantile(nm["d"], 0.9)).cpu().numpy(); dn_, dd_ = nm["d"].cpu().numpy(), df["d"].cpu().numpy()
    row.update(auroc_defect_vs_highd_normal_s=auroc(sd, sn[hi]), auroc_defect_vs_highd_normal_d=auroc(dd_, dn_[hi]),
               auroc_defect_vs_allnormal_d=auroc(dd_, dn_), rank_s_of_highd_normals=float(rankdata(sn)[hi].mean() / len(sn)),
               median_s_highd_normal=float(np.median(sn[hi])), median_s_lowd_normal=float(np.median(sn[~hi])))
    return row

done = set()
if os.path.exists(out): done = {(json.loads(l)["config"], json.loads(l)["class"]) for l in open(out)}
for cfg in a.configs:
    for c in a.classes:
        if (cfg, c) in done: continue
        for bs in (a.bs, 2):
            try: row = run(cfg, c, bs); break
            except torch.cuda.OutOfMemoryError: torch.cuda.empty_cache(); print("OOM retry", flush=True)
        open(out, "a").write(json.dumps(row) + "\n"); print(cfg, c, "ok", flush=True); torch.cuda.empty_cache()
