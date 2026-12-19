"""E0b: layer split of deviations / discriminator sensitivity, kNN / LOF localization. Seed 0, no training."""
import json, os, time
from types import SimpleNamespace
import numpy as np, torch, torch.nn.functional as F
import scipy.ndimage as ndi
from sklearn.metrics import roc_auc_score, average_precision_score
import evaluate as E
from diag_e0 import adapt, Dval, nn_search, dev, f, RUN, DATA

OUT = "results_e0b"
CLASSES = ["screw", "grid", "cable", "bottle", "capsule", "transistor"]
METHODS = {"a_D": "-D", "b_knn_full": "kNN o", "c_knn_l2": "kNN layer2", "d_knn_l3": "kNN layer3",
           "e_lof_full": "LOF full", "f_lof_l2": "LOF layer2"}
BINS, BNAMES = E.SIZE_BINS, E.SIZE_NAMES


def grad_o(net, o, chunk=4096):
    out = []
    for i in range(0, len(o), chunk):
        x = o[i:i + chunk].detach().clone().requires_grad_(True)
        g, = torch.autograd.grad(net.discriminator(net.pre_projection(x)).sum(), x)
        out.append(g)
    return torch.cat(out)


def l2frac(v):
    return f(((v[:, :768] ** 2).sum(1) / ((v ** 2).sum(1) + 1e-30)).mean())


def run(cls):
    t0 = time.time()
    torch.manual_seed(0); rng = np.random.RandomState(0)
    net = E.build_net(dev, 224)
    E.load_ckpt(net, f"{RUN}/mvtec_{cls}/last.pth")
    net.pre_projection.eval(); net.discriminator.eval()
    args = SimpleNamespace(resize=256, imagesize=224, seed=0, dataset="mvtec", data=DATA, batch_size=16, workers=2)
    _, _, trl, tel = E.build_data(args, cls)
    bank, bank_img, n = [], [], 0
    with torch.no_grad():
        for b in trl:
            o, _ = net._embed(b["image"].to(torch.float).to(dev), provide_patch_shapes=True, evaluation=True)
            for j in range(len(o) // 784):
                idx = torch.from_numpy(rng.choice(784, 64, replace=False)).to(dev)
                bank.append(o[j * 784 + idx]); bank_img += [n] * 64; n += 1
        bank = torch.cat(bank); bank_img = torch.tensor(bank_img, device=dev)
        O, fr, anom, masks = [], [], [], []
        for b in tel:
            o, shp = net._embed(b["image"].to(torch.float).to(dev), provide_patch_shapes=True, evaluation=True)
            assert tuple(shp[0]) == (28, 28)
            O.append(o); anom += b["is_anomaly"].tolist(); masks.append(b["mask"][:, 0].numpy())
            fr.append(F.adaptive_avg_pool2d(b["mask"].float(), 28)[:, 0].to(dev))
    O = torch.cat(O); fr = torch.cat(fr); masks = np.concatenate(masks); anom_t = torch.tensor(anom, device=dev)
    n_img = len(anom)
    area = (masks.astype(int)).reshape(n_img, -1).mean(1)
    abin = np.digitize(area, BINS[1:-1])           # 0..3
    is_an = anom_t.bool()
    defect = (fr >= 0.5) & is_an[:, None, None]
    halo = (F.max_pool2d(defect[:, None].float(), 5, 1, 2)[:, 0] > 0) & (fr == 0) & is_an[:, None, None]
    normal = ~is_an[:, None, None].expand_as(defect)
    defect, halo, normal = defect.reshape(-1), halo.reshape(-1), normal.reshape(-1)
    pbin = torch.from_numpy(np.repeat(abin, 784)).to(dev)
    res = {"class": cls, "n_bank": len(bank), "n_defect": int(defect.sum()), "n_halo": int(halo.sum()), "n_normal": int(normal.sum()),
           "bins_n_images": {BNAMES[k]: int(((abin == k) & np.array(anom).astype(bool) & (area > 0)).sum()) for k in range(4)}}

    # NN in full / layer2 / layer3 spaces; leave-image-out rho of the bank
    sp = {"full": slice(0, 1536), "l2": slice(0, 768), "l3": slice(768, 1536)}
    d, ix, rho = {}, {}, {}
    for k, s in sp.items():
        bk = bank[:, s].contiguous(); q = O[:, s].contiguous()
        d[k], ix[k] = nn_search(q, bk)
        if k != "l3":
            rho[k], _ = nn_search(bk, bk, bank_img, bank_img)
    res["rho_mean"] = {k: f(v.mean()) for k, v in rho.items()}
    delta = O - bank[ix["full"]]

    # B1
    sets = {f"defect_{BNAMES[k]}": defect & (pbin == k) for k in range(4)}
    sets.update({"defect_all": defect, "halo": halo, "normal": normal})
    res["B1_l2_frac_delta"] = {k: (l2frac(delta[m]) if m.any() else None) for k, m in sets.items()}
    # B2
    sel = {}
    for k in ("normal", "defect_all", "halo"):
        i = torch.where(sets[k])[0]
        sel[k] = i[torch.from_numpy(rng.choice(len(i), min(2000, len(i)), replace=False)).to(dev)] if len(i) else i
    res["B2_l2_frac_grad"] = {k: (l2frac(grad_o(net, O[i])) if len(i) else None) for k, i in sel.items()}

    # B3
    with torch.no_grad():
        D = -Dval(net, adapt(net, O))
    P = {"a_D": D, "b_knn_full": d["full"], "c_knn_l2": d["l2"], "d_knn_l3": d["l3"],
         "e_lof_full": d["full"] / rho["full"][ix["full"]], "f_lof_l2": d["l2"] / rho["l2"][ix["l2"]]}
    yv = masks.astype(int).ravel()
    ai = [i for i in range(n_img) if anom[i] and masks[i].astype(int).sum() > 0]
    B3 = {}
    for m, p in P.items():
        pm = p.reshape(n_img, 28, 28)
        up = E.upsample(pm, 224)
        segs = np.stack([ndi.gaussian_filter(s, sigma=4) for s in up])
        sv = segs.ravel()
        r = {"pixel_ap": f(average_precision_score(yv, sv)), "p_auroc": f(roc_auc_score(yv, sv)),
             "i_auroc": f(roc_auc_score(anom, pm.reshape(n_img, -1).max(1).values.cpu().numpy()))}
        ap = np.array([average_precision_score(masks[i].astype(int).ravel(), segs[i].ravel()) for i in ai])
        ab = abin[ai]
        r["per_image_ap_by_bin"] = {BNAMES[k]: (f(ap[ab == k].mean()) if (ab == k).any() else None) for k in range(4)}
        mu, sd = p[normal].mean(), p[normal].std()
        r["z_halo"] = f((p[halo].mean() - mu) / sd) if halo.any() else None
        r["z_defect"] = f((p[defect].mean() - mu) / sd) if defect.any() else None
        B3[m] = r
        del up, segs, sv
    res["B3"] = B3
    res["wall_s"] = time.time() - t0
    json.dump(res, open(f"{OUT}/{cls}.json", "w"), indent=1)
    return res


def summary():
    R = [json.load(open(f"{OUT}/{c}.json")) for c in CLASSES]
    L = ["# E0b summary (baseline last.pth, seed 0)\n"]
    mean = lambda xs: float(np.mean([x for x in xs if x is not None])) if any(x is not None for x in xs) else float("nan")

    def table(title, cols, getter, fmt="{:.3f}"):
        L.append(f"\n## {title}\n\n| class | " + " | ".join(cols) + " |\n|" + "---|" * (len(cols) + 1))
        vals = [[getter(r, c) for c in cols] for r in R]
        for r, v in zip(R, vals):
            L.append(f"| {r['class']} | " + " | ".join("-" if x is None else fmt.format(x) for x in v) + " |")
        L.append("| **mean** | " + " | ".join(fmt.format(mean([v[j] for v in vals])) for j in range(len(cols))) + " |")
    kb = list(R[0]["B1_l2_frac_delta"])
    table("B1 mean fraction of |delta|^2 in layer2 half (o-space)", kb, lambda r, c: r["B1_l2_frac_delta"][c])
    table("B2 mean fraction of |grad_o D|^2 in layer2 half", list(R[0]["B2_l2_frac_grad"]), lambda r, c: r["B2_l2_frac_grad"][c])
    ms = list(METHODS)
    for key, name in (("pixel_ap", "Pixel-AP"), ("i_auroc", "I-AUROC"), ("p_auroc", "P-AUROC"), ("z_halo", "z(HALO) vs normal"), ("z_defect", "z(defect) vs normal")):
        table("B3 " + name, ms, lambda r, c, key=key: r["B3"][c][key])
    for k in BNAMES:
        table(f"B3 per-image AP, area bin {k}", ms, lambda r, c, k=k: r["B3"][c]["per_image_ap_by_bin"][k])
    L.append("\nimages per bin: " + "; ".join(f"{r['class']} {r['bins_n_images']}" for r in R))
    L.append("\nwall_s: " + ", ".join(f"{r['class']}={r['wall_s']:.0f}" for r in R))
    open(f"{OUT}/summary.md", "w").write("\n".join(L))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    T = time.time()
    for c in CLASSES:
        r = run(c); print(c, f"{r['wall_s']:.0f}s", flush=True); torch.cuda.empty_cache()
    summary(); print("total", time.time() - T)
