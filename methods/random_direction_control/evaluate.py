"""Evaluate a saved SimpleNet checkpoint (HW2 addition; main.py is untouched).

    python evaluate.py --run <run_dir> --data <mvtec_dir> --ckpt last [--dataset mvtec2]
        [--classes screw bottle ...] [--bench] [--layer_analysis] [--feat_dump] [--save_seg]
        [--stage_analysis] [--knn_bench]

For every class it loads <run_dir>/models/0/mvtec_<class>/<ckpt>.pth and writes
    mvtec_<class>/eval_<ckpt>/eval.json         metrics (+ efficiency with --bench)
    mvtec_<class>/eval_<ckpt>/layer.json        layer2 / layer3 kNN analysis
    mvtec_<class>/eval_<ckpt>/layer_vis/*.png   image | GT | PCA(RGB) | kNN maps | SimpleNet map
    mvtec_<class>/eval_<ckpt>/features.npz      patch features for PCA / t-SNE
    mvtec_<class>/eval_<ckpt>/output/*.png      original save_segmentation_images()
    mvtec_<class>/eval_<ckpt>/stage.json        E1: where the localization signal is lost (+ per defect size)
    mvtec_<class>/eval_<ckpt>/knn.json          E2: memory-bank kNN accuracy vs bank size / speed / memory
and a summary <run_dir>/eval_<ckpt>.csv. results.csv from training is not touched.

--ckpt collapse evaluates every collapse_epoch_*.pth of each class.
Metrics come from the original SimpleNet._predict() + SimpleNet._evaluate(),
i.e. exactly the computation used during training.
"""
import argparse
import contextlib
import glob
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.ndimage as ndimage
import torch
import torch.nn.functional as F
from sklearn import metrics as skm
from sklearn.decomposition import PCA

import analysis
import backbones
import metrics
import simplenet
import utils
from datasets.mvtec import DatasetSplit, MVTecDataset
from datasets.mvtec2 import MVTec2Dataset

CLASSES = ["screw", "pill", "capsule", "carpet", "grid", "tile", "wood", "zipper", "cable",
           "toothbrush", "transistor", "metal_nut", "bottle", "hazelnut", "leather"]
DATASETS = {"mvtec": (MVTecDataset, CLASSES),
            "mvtec2": (MVTec2Dataset, ["can", "fabric", "fruit_jelly", "rice",
                                       "sheet_metal", "vial", "wallplugs", "walnuts"])}

# Same model settings as run_paper.sh / run_baseline.sh
NET = dict(
    backbone="wideresnet50", layers=["layer2", "layer3"],
    pretrain_embed_dimension=1536, target_embed_dimension=1536, patchsize=3,
    embedding_size=256, meta_epochs=40, gan_epochs=4, noise_std=0.015,
    dsc_hidden=1024, dsc_layers=2, dsc_margin=0.5, pre_proj=1,
)


# ---------------------------------------------------------------- model / data
def build_net(device, imagesize):
    backbone = backbones.load(NET["backbone"])
    backbone.name, backbone.seed = NET["backbone"], None
    net = simplenet.SimpleNet(device)
    net.load(
        backbone=backbone, layers_to_extract_from=NET["layers"], device=device,
        input_shape=(3, imagesize, imagesize),
        pretrain_embed_dimension=NET["pretrain_embed_dimension"],
        target_embed_dimension=NET["target_embed_dimension"], patchsize=NET["patchsize"],
        embedding_size=NET["embedding_size"], meta_epochs=NET["meta_epochs"],
        gan_epochs=NET["gan_epochs"], noise_std=NET["noise_std"], dsc_layers=NET["dsc_layers"],
        dsc_hidden=NET["dsc_hidden"], dsc_margin=NET["dsc_margin"], pre_proj=NET["pre_proj"],
    )
    return net


def load_ckpt(net, path):
    """Same loading as the resume branch of SimpleNet.train()."""
    state = torch.load(path, map_location=net.device)
    net.discriminator.load_state_dict(state["discriminator"])
    if "pre_projection" in state:
        net.pre_projection.load_state_dict(state["pre_projection"])


def build_data(args, classname):
    kw = dict(resize=args.resize, imagesize=args.imagesize, seed=args.seed)
    Dataset = DATASETS[args.dataset][0]
    train_ds = Dataset(args.data, classname=classname, split=DatasetSplit.TRAIN, **kw)
    test_ds = Dataset(args.data, classname=classname, split=DatasetSplit.TEST, **kw)
    loader = lambda ds: torch.utils.data.DataLoader(
        ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)
    return train_ds, test_ds, loader(train_ds), loader(test_ds)


# ---------------------------------------------------------------- inference paths
@torch.no_grad()
def forward_model(net, images):
    """backbone -> adapter -> discriminator (patch anomaly scores)."""
    images = images.to(torch.float).to(net.device)
    feats, shapes = net._embed(images, provide_patch_shapes=True, evaluation=True)
    if net.pre_proj > 0:
        feats = net.pre_projection(feats)
    return -net.discriminator(feats), shapes[0]


@torch.no_grad()
def forward_lean(net, images):
    """Same outputs as _predict() but without upsampling the 1536-d feature map."""
    scores, (h, w) = forward_model(net, images)
    patch = scores.reshape(len(images), h, w)
    image_scores = patch.reshape(len(images), -1).max(1).values.cpu().numpy()
    seg = F.interpolate(patch.unsqueeze(1), size=net.anomaly_segmentor.target_size,
                        mode="bilinear", align_corners=False).squeeze(1).cpu().numpy()
    seg = [ndimage.gaussian_filter(s, sigma=net.anomaly_segmentor.smoothing) for s in seg]
    return image_scores, seg


def forward_original(net, images):
    """The original SimpleNet._predict()."""
    scores, segs, _ = net._predict(images)
    return scores, segs


PATHS = {"original": forward_original, "lean": forward_lean, "model": forward_model}


# ---------------------------------------------------------------- measurement (same as training)
def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_peak(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def peak_mib(device):
    return torch.cuda.max_memory_allocated(device) / 1024 ** 2 if device.type == "cuda" else float("nan")


def bench(net, fn, test_loader, test_ds, args):
    """Throughput at the loader batch size and single-image latency."""
    device = net.device
    first = next(iter(test_loader))["image"]
    for _ in range(args.warmup):
        fn(net, first)
    sync(device)
    reset_peak(device)
    total, n = 0.0, 0
    for batch in test_loader:
        images = batch["image"]
        sync(device)
        t0 = time.perf_counter()
        fn(net, images)
        sync(device)
        total += time.perf_counter() - t0
        n += len(images)
    vram = peak_mib(device)

    singles = [test_ds[i]["image"][None] for i in range(min(args.n_latency, len(test_ds)))]
    lat = []
    for img in singles:
        sync(device)
        t0 = time.perf_counter()
        fn(net, img)
        sync(device)
        lat.append((time.perf_counter() - t0) * 1000)
    return {"fps": n / total, "latency_ms": total / n * 1000,
            "latency_b1_ms": float(np.mean(lat)), "latency_b1_std_ms": float(np.std(lat)),
            "peak_vram_mib": vram}


# ---------------------------------------------------------------- layer analysis
@torch.no_grad()
def layer_feats(net, images):
    """layer2 / layer3 maps with 3x3 local averaging (like patchsize 3), on the layer2 grid,
    plus SimpleNet's merged embedding (adapter input)."""
    images = images.to(torch.float).to(net.device)
    out = net.forward_modules["feature_aggregator"](images)
    l2 = F.avg_pool2d(out["layer2"], 3, 1, 1)
    l3 = F.interpolate(F.avg_pool2d(out["layer3"], 3, 1, 1), size=l2.shape[-2:],
                       mode="bilinear", align_corners=False)
    emb, (h, w) = analysis.embed(net, images)
    flat = lambda x: x.permute(0, 2, 3, 1).reshape(-1, x.shape[1])
    return {"layer2": flat(l2), "layer3": flat(l3), "layer2+3": emb}, (h, w)


def layer_analysis(net, train_loader, test_loader, test_ds, sn_segs, out_dir, args):
    rng = np.random.RandomState(args.seed)
    bank = {}
    for batch in train_loader:
        feats, (h, w) = layer_feats(net, batch["image"])
        b = len(batch["image"])
        idx = np.concatenate([i * h * w + rng.choice(h * w, min(args.bank_per_image, h * w), replace=False)
                              for i in range(b)])
        idx = torch.from_numpy(idx).to(net.device)
        for k, v in feats.items():
            bank.setdefault(k, []).append(v[idx])
    bank = {k: torch.cat(v) for k, v in bank.items()}

    defect_ids = [i for i, x in enumerate(test_ds.data_to_iterate) if x[1] != "good"]
    vis_ids = set(rng.choice(defect_ids, min(args.n_vis, len(defect_ids)), replace=False).tolist())
    scores = {k: [] for k in bank}
    segs = {k: [] for k in bank}
    labels, masks, vis = [], [], {}
    offset = 0
    for batch in test_loader:
        feats, (h, w) = layer_feats(net, batch["image"])
        b = len(batch["image"])
        for k, v in feats.items():
            d = analysis.nn_dist(v, bank[k]).reshape(b, h, w)
            scores[k] += d.reshape(b, -1).max(1).values.cpu().tolist()
            up = F.interpolate(d.unsqueeze(1), size=args.imagesize, mode="bilinear",
                               align_corners=False).squeeze(1).cpu().numpy()
            segs[k] += [ndimage.gaussian_filter(s, sigma=4) for s in up]
        for j in range(b):
            if offset + j in vis_ids:
                vis[offset + j] = {k: feats[k].reshape(b, h, w, -1)[j].cpu().numpy()
                                   for k in ("layer2", "layer3")}
        labels += batch["is_anomaly"].tolist()
        masks += list(batch["mask"].numpy())
        offset += b

    result = {}
    for k in bank:
        pix = metrics.compute_pixelwise_retrieval_metrics(segs[k], masks)
        result[k] = {"i_auroc": metrics.compute_imagewise_retrieval_metrics(scores[k], labels)["auroc"],
                     "p_auroc": pix["auroc"], "pixel_ap": pix["pixel_ap"]}

    # PCA -> RGB figures
    vis_dir = os.path.join(out_dir, "layer_vis")
    os.makedirs(vis_dir, exist_ok=True)
    pcas = {}
    for k in ("layer2", "layer3"):
        x = bank[k].cpu().numpy()
        p = PCA(3, random_state=args.seed).fit(x)
        z = p.transform(x)
        pcas[k] = (p, np.percentile(z, 1, 0), np.percentile(z, 99, 0))
    mean = np.array(test_ds.transform_mean)[:, None, None]
    std = np.array(test_ds.transform_std)[:, None, None]
    for i, f in vis.items():
        item = test_ds[i]
        img = np.clip(item["image"].numpy() * std + mean, 0, 1).transpose(1, 2, 0)
        panels = [("Image", img, None), ("GT", item["mask"][0].numpy(), "gray")]
        for k in ("layer2", "layer3"):
            p, lo, hi = pcas[k]
            hh, ww, c = f[k].shape
            z = (p.transform(f[k].reshape(-1, c)) - lo) / (hi - lo)
            panels.append((f"{k} PCA", np.clip(z, 0, 1).reshape(hh, ww, 3), None))
        panels += [("layer2 kNN", segs["layer2"][i], "Reds"), ("layer3 kNN", segs["layer3"][i], "Reds"),
                   ("SimpleNet", sn_segs[i], "Reds")]
        fig, axes = plt.subplots(1, len(panels), figsize=(2.2 * len(panels), 2.5))
        for ax, (title, im, cmap) in zip(axes, panels):
            ax.imshow(im, cmap=cmap, interpolation="nearest")
            ax.set_title(title, fontsize=9)
            ax.axis("off")
        _, anomaly, path, _ = test_ds.data_to_iterate[i]
        fig.tight_layout()
        fig.savefig(os.path.join(vis_dir, f"{anomaly}_{os.path.splitext(os.path.basename(path))[0]}.png"), dpi=150)
        plt.close(fig)
    return result


# ---------------------------------------------------------------- stage analysis (E1)
SIZE_BINS = [0, 0.005, 0.02, 0.08, 1.01]  # defect area / image area
SIZE_NAMES = ["<0.5%", "0.5-2%", "2-8%", ">8%"]
SOURCES = ("backbone_knn", "adapter_knn", "dsc")  # backbone -> adapter -> discriminator


def upsample(patch, size):
    return F.interpolate(patch.unsqueeze(1), size=size, mode="bilinear",
                         align_corners=False).squeeze(1).cpu().numpy()


def pixel_metrics(segs, masks):
    y = np.stack(masks).ravel().astype(int)
    s = np.stack(segs).ravel()
    return {"p_auroc": float(skm.roc_auc_score(y, s)), "pixel_ap": float(skm.average_precision_score(y, s))}


@torch.no_grad()
def stage_analysis(net, train_loader, test_loader, test_ds, args):
    """Where does the localization signal get lost?
    The same patch grid is scored by (1) kNN on backbone features, (2) kNN on adapter
    outputs, (3) the discriminator; each map is upsampled with and without the Gaussian
    smoothing of the original segmentor. Per defect image: area ratio and per-image AP."""
    net.pre_projection.eval()
    net.discriminator.eval()
    adapt = (lambda x: net.pre_projection(x)) if net.pre_proj > 0 else (lambda x: x)
    rng = np.random.RandomState(args.seed)
    banks = {"backbone_knn": [], "adapter_knn": []}
    for batch in train_loader:
        emb, (h, w) = analysis.embed(net, batch["image"])
        b = len(batch["image"])
        idx = np.concatenate([i * h * w + rng.choice(h * w, min(args.bank_per_image, h * w), replace=False)
                              for i in range(b)])
        idx = torch.from_numpy(idx).to(net.device)
        banks["backbone_knn"].append(emb[idx])
        banks["adapter_knn"].append(adapt(emb)[idx])
    banks = {k: torch.cat(v) for k, v in banks.items()}

    sigma = net.anomaly_segmentor.smoothing
    size = args.imagesize
    scores = {s: [] for s in SOURCES}
    maps = {(s, sm): [] for s in SOURCES for sm in ("raw", "smooth")}
    labels, masks = [], []
    for batch in test_loader:
        emb, (h, w) = analysis.embed(net, batch["image"])
        b = len(batch["image"])
        q = adapt(emb)
        patch = {"backbone_knn": analysis.nn_dist(emb, banks["backbone_knn"]),
                 "adapter_knn": analysis.nn_dist(q, banks["adapter_knn"]),
                 "dsc": -net.discriminator(q).reshape(-1)}
        for s, v in patch.items():
            v = v.reshape(b, h, w)
            scores[s] += v.reshape(b, -1).max(1).values.cpu().tolist()
            up = upsample(v, size)
            maps[(s, "raw")] += list(up)
            maps[(s, "smooth")] += [ndimage.gaussian_filter(m, sigma=sigma) for m in up]
        labels += batch["is_anomaly"].tolist()
        masks += [m[0] for m in batch["mask"].numpy()]

    overall = {}
    for s in SOURCES:
        i_auroc = metrics.compute_imagewise_retrieval_metrics(scores[s], labels)["auroc"]
        for sm in ("raw", "smooth"):
            overall[f"{s}_{sm}"] = {"i_auroc": i_auroc, **pixel_metrics(maps[(s, sm)], masks)}

    per_image = []
    for i, (lab, m) in enumerate(zip(labels, masks)):
        y = m.ravel().astype(int)  # same positive-pixel rule as metrics.py
        if not lab or y.sum() == 0:
            continue
        rec = {"anomaly": test_ds.data_to_iterate[i][1], "area": float(y.mean())}
        for (s, sm), v in maps.items():
            rec[f"{s}_{sm}"] = float(skm.average_precision_score(y, v[i].ravel()))
        per_image.append(rec)
    result = {"overall": overall, "per_image": per_image}
    if args.bench:
        # Benchmark the same two banks used for stage accuracy; the existing
        # --bench results already include the discriminator-only lean path.
        result["efficiency"] = {}
        for source in ("backbone_knn", "adapter_knn"):
            bank = banks[source]

            @torch.no_grad()
            def score_bank(net, images, source=source, bank=bank):
                emb, (h, w) = analysis.embed(net, images)
                query = adapt(emb) if source == "adapter_knn" else emb
                patch = analysis.nn_dist(query, bank).reshape(len(images), h, w)
                image_scores = patch.reshape(len(images), -1).max(1).values.cpu().numpy()
                segs = [ndimage.gaussian_filter(m, sigma=sigma) for m in upsample(patch, size)]
                return image_scores, segs

            measured = bench(net, score_bank, test_loader, test_ds, args)
            measured["bank_patches"] = len(bank)
            measured["bank_mib"] = bank.numel() * bank.element_size() / 1024 ** 2
            result["efficiency"][source] = measured
        result["efficiency_note"] = (
            "Peak VRAM includes both stage banks because both remain resident; "
            "compare single-image latency and bank size with the lean discriminator path.")
    return result


# ---------------------------------------------------------------- kNN cost (E2)
@torch.no_grad()
def greedy_coreset(x, n, seed, proj_dim=128):
    """PatchCore-style approximate greedy coreset (random projection to proj_dim)."""
    if n >= len(x):
        return torch.arange(len(x))
    g = torch.Generator().manual_seed(seed)
    z = x @ torch.randn(x.shape[1], proj_dim, generator=g).to(x.device)
    sel = [int(torch.randint(len(x), (1,), generator=g))]
    mind = torch.cdist(z, z[sel]).squeeze(1)
    for _ in range(n - 1):
        i = int(torch.argmax(mind))
        sel.append(i)
        mind = torch.minimum(mind, torch.cdist(z, z[i:i + 1]).squeeze(1))
    return torch.tensor(sel)


def knn_bench(net, train_loader, test_loader, test_ds, args):
    """Memory-bank kNN on SimpleNet's backbone features (adapter input) with the same
    upsampling + smoothing as SimpleNet: accuracy vs bank size, speed and memory."""
    device = net.device
    with torch.no_grad():
        full = torch.cat([analysis.embed(net, b["image"])[0] for b in train_loader])
    subsets = {}
    for r in args.knn_ratios:
        t0 = time.perf_counter()
        idx = greedy_coreset(full, max(1, int(round(len(full) * r))), args.seed)
        subsets[r] = (full[idx.to(full.device)].cpu(), time.perf_counter() - t0)
    n_full = len(full)
    del full
    if device.type == "cuda":
        torch.cuda.empty_cache()

    result = {"train_patches": n_full}
    params = list(net.discriminator.parameters()) + (list(net.pre_projection.parameters()) if net.pre_proj > 0 else [])
    result["simplenet_param_mib"] = sum(p.numel() * p.element_size() for p in params) / 1024 ** 2
    for r, (bank_cpu, coreset_sec) in subsets.items():
        bank = bank_cpu.to(device)

        @torch.no_grad()
        def fn(net, images, bank=bank):
            emb, (h, w) = analysis.embed(net, images)
            patch = analysis.nn_dist(emb, bank).reshape(len(images), h, w)
            image_scores = patch.reshape(len(images), -1).max(1).values.cpu().numpy()
            seg = [ndimage.gaussian_filter(s, sigma=net.anomaly_segmentor.smoothing)
                   for s in upsample(patch, args.imagesize)]
            return image_scores, seg

        scores, segs, labels, masks = [], [], [], []
        for batch in test_loader:
            s, m = fn(net, batch["image"])
            scores += s.tolist()
            segs += m
            labels += batch["is_anomaly"].tolist()
            masks += [x[0] for x in batch["mask"].numpy()]
        e = {"bank_patches": len(bank), "bank_mib": bank.numel() * bank.element_size() / 1024 ** 2,
             "coreset_sec": coreset_sec,
             "i_auroc": metrics.compute_imagewise_retrieval_metrics(scores, labels)["auroc"],
             **pixel_metrics(segs, masks), **bench(net, fn, test_loader, test_ds, args)}
        result[f"{r:g}"] = e
        del bank
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return result


# ---------------------------------------------------------------- feature dump (PCA / t-SNE)
def feature_dump(net, train_ds, test_ds, path):
    cache = analysis.build_cache(net, train_ds, test_ds)
    feats, scores = analysis.project(net, cache)
    out = {}
    for k in ("train", "good", "defect"):
        out[f"before_{k}"] = cache[k].cpu().numpy().astype(np.float16)
    for k, v in feats.items():
        out[f"after_{k}"] = v.cpu().numpy().astype(np.float16)
        out[f"score_{k}"] = scores[k].cpu().numpy()
        out[f"nn_{k}"] = analysis.nn_dist(v, feats["train"], exclude_self=(k == "train")).cpu().numpy()
    np.savez_compressed(path, **out)


# ---------------------------------------------------------------- main
@contextlib.contextmanager
def chdir(path):
    cwd = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(cwd)


def evaluate_one(net, ckpt_path, data, args, run_bench):
    train_ds, test_ds, train_loader, test_loader = data
    load_ckpt(net, ckpt_path)
    name = os.path.splitext(os.path.basename(ckpt_path))[0]
    out_dir = os.path.join(os.path.dirname(ckpt_path), f"eval_{name}")
    os.makedirs(out_dir, exist_ok=True)

    # Metrics: original _predict() + _evaluate(), as in training
    scores, segs, labels, masks = [], [], [], []
    for batch in test_loader:
        s, m = forward_original(net, batch["image"])
        scores += s
        segs += m
        labels += batch["is_anomaly"].tolist()
        masks += batch["mask"].numpy().tolist()
    i_auroc, p_auroc, pixel_ap, pro = net._evaluate(test_loader, scores, segs, [], labels, masks)
    result = {"ckpt": name, "i_auroc": i_auroc, "p_auroc": p_auroc, "pro": pro, "pixel_ap": pixel_ap}

    if args.standard_aupro:
        result["aupro_030_standard"] = metrics.compute_standard_aupro(masks, segs, 0.30)

    if run_bench:
        result["efficiency"] = {k: bench(net, fn, test_loader, test_ds, args) for k, fn in PATHS.items()}
        result["device"] = torch.cuda.get_device_name(net.device) if net.device.type == "cuda" else "cpu"
        result["batch_size"] = args.batch_size
    if args.save_seg:
        with chdir(out_dir):  # the original method writes to ./output
            net.save_segmentation_images(test_loader, segs, scores)
    if args.feat_dump:
        feature_dump(net, train_ds, test_ds, os.path.join(out_dir, "features.npz"))
    if args.layer_analysis:
        layer = layer_analysis(net, train_loader, test_loader, test_ds, segs, out_dir, args)
        with open(os.path.join(out_dir, "layer.json"), "w") as f:
            json.dump(layer, f, indent=2)
        result["layer"] = layer
    if args.stage_analysis:
        stage = stage_analysis(net, train_loader, test_loader, test_ds, args)
        with open(os.path.join(out_dir, "stage.json"), "w") as f:
            json.dump(stage, f, indent=2)
        result["stage"] = stage["overall"]
    if args.knn_bench:
        knn = knn_bench(net, train_loader, test_loader, test_ds, args)
        with open(os.path.join(out_dir, "knn.json"), "w") as f:
            json.dump(knn, f, indent=2)
        result["knn"] = {k: v for k, v in knn.items() if isinstance(v, dict)}

    path = os.path.join(out_dir, "eval.json")
    if os.path.exists(path):  # keep results of earlier runs with other options (e.g. --bench)
        with open(path) as f:
            result = {**json.load(f), **result}
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    return result


def flatten(classname, r):
    row = {"class": classname, "ckpt": r["ckpt"]}
    row.update({k: r[k] for k in ("i_auroc", "p_auroc", "pro", "pixel_ap")})
    if "aupro_030_standard" in r:
        row["aupro_030_standard"] = r["aupro_030_standard"]
    for path, e in r.get("efficiency", {}).items():
        row.update({f"{path}_{k}": v for k, v in e.items()})
    for layer, e in r.get("layer", {}).items():
        row.update({f"{layer}_{k}": v for k, v in e.items()})
    for stage, e in r.get("stage", {}).items():
        row.update({f"stage_{stage}_{k}": v for k, v in e.items()})
    for ratio, e in r.get("knn", {}).items():
        row.update({f"knn{ratio}_{k}": v for k, v in e.items()})
    return row


def write_summary(run_dir, ckpt):
    """Collect every eval_<ckpt>/eval.json of the run into one csv (+ Mean row)."""
    pattern = "eval_collapse_epoch_*" if ckpt == "collapse" else f"eval_{ckpt}"
    rows = []
    for p in sorted(glob.glob(os.path.join(run_dir, "models", "0", "*_*", pattern, "eval.json"))):
        classname = p.split(os.sep)[-3].split("_", 1)[1]  # mvtec_<class> / mvtec2_<class>
        with open(p) as f:
            rows.append(flatten(classname, json.load(f)))
    if not rows:
        return None
    df = pd.DataFrame(rows)
    if ckpt != "collapse":
        mean = df.drop(columns=["class", "ckpt"]).mean().to_dict()
        df = pd.concat([df, pd.DataFrame([{"class": "Mean", "ckpt": ckpt, **mean}])], ignore_index=True)
    path = os.path.join(run_dir, f"eval_{ckpt}.csv")
    df.to_csv(path, index=False)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="results/MVTecAD_Results/<log_group>/<run_name>")
    ap.add_argument("--data", required=True, help="MVTec AD (or AD 2) root")
    ap.add_argument("--dataset", default="mvtec", choices=list(DATASETS), help="mvtec | mvtec2")
    ap.add_argument("--ckpt", default="last", help="last | best | meta_epoch_010 | collapse")
    ap.add_argument("--classes", nargs="+", default=None, help="default: all classes of --dataset")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--resize", type=int, default=256)
    ap.add_argument("--imagesize", type=int, default=224)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--bench", action="store_true", help="measure FPS / latency / VRAM")
    ap.add_argument("--standard_aupro", action="store_true", help="also compute exact AU-PRO at FPR 0.30")
    ap.add_argument("--layer_analysis", action="store_true")
    ap.add_argument("--feat_dump", action="store_true")
    ap.add_argument("--save_seg", action="store_true")
    ap.add_argument("--stage_analysis", action="store_true",
                    help="E1: backbone kNN / adapter kNN / discriminator maps, raw vs smoothed, per defect size")
    ap.add_argument("--knn_bench", action="store_true", help="E2: memory-bank kNN accuracy / speed / memory")
    ap.add_argument("--knn_ratios", type=float, nargs="+", default=[1.0, 0.1, 0.01],
                    help="coreset ratios of the full train patch bank")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--n_latency", type=int, default=100)
    ap.add_argument("--bank_per_image", type=int, default=64)
    ap.add_argument("--n_vis", type=int, default=4)
    args = ap.parse_args()
    args.classes = args.classes or DATASETS[args.dataset][1]

    device = utils.set_torch_device([args.gpu] if torch.cuda.is_available() else [])
    for classname in args.classes:
        ckpt_dir = os.path.join(args.run, "models", "0", f"{args.dataset}_{classname}")
        if args.ckpt == "collapse":
            ckpts = sorted(glob.glob(os.path.join(ckpt_dir, "collapse_epoch_*.pth")))
        else:
            ckpts = [os.path.join(ckpt_dir, f"{args.ckpt}.pth")]
        ckpts = [c for c in ckpts if os.path.exists(c)]
        if not ckpts:
            print(f"[skip] {classname}: no checkpoint '{args.ckpt}'")
            continue
        utils.fix_seeds(args.seed, device)
        net = build_net(device, args.imagesize)
        data = build_data(args, classname)
        for c in ckpts:
            r = evaluate_one(net, c, data, args, run_bench=args.bench)
            print(f"{classname:12s} {r['ckpt']:28s} I-AUROC {r['i_auroc']:.4f}  P-AUROC {r['p_auroc']:.4f}"
                  f"  PRO {r['pro']:.4f}  Pixel-AP {r['pixel_ap']:.4f}")
        del net
        if device.type == "cuda":
            torch.cuda.empty_cache()
        write_summary(args.run, args.ckpt)
    print("summary:", write_summary(args.run, args.ckpt))


if __name__ == "__main__":
    main()
