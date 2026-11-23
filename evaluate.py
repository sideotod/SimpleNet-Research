"""Evaluate a saved SimpleNet checkpoint (HW2 addition; main.py is untouched).

    python evaluate.py --run <run_dir> --data <mvtec_dir> --ckpt last
        [--classes screw bottle ...] [--bench] [--layer_analysis] [--feat_dump] [--save_seg]

For every class it loads <run_dir>/models/0/mvtec_<class>/<ckpt>.pth and writes
    mvtec_<class>/eval_<ckpt>/eval.json         metrics (+ efficiency with --bench)
    mvtec_<class>/eval_<ckpt>/layer.json        layer2 / layer3 kNN analysis
    mvtec_<class>/eval_<ckpt>/layer_vis/*.png   image | GT | PCA(RGB) | kNN maps | SimpleNet map
    mvtec_<class>/eval_<ckpt>/features.npz      patch features for PCA / t-SNE
    mvtec_<class>/eval_<ckpt>/output/*.png      original save_segmentation_images()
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
from sklearn.decomposition import PCA

import analysis
import backbones
import metrics
import simplenet
import utils
from datasets.mvtec import DatasetSplit, MVTecDataset

CLASSES = ["screw", "pill", "capsule", "carpet", "grid", "tile", "wood", "zipper", "cable",
           "toothbrush", "transistor", "metal_nut", "bottle", "hazelnut", "leather"]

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
    train_ds = MVTecDataset(args.data, classname=classname, split=DatasetSplit.TRAIN, **kw)
    test_ds = MVTecDataset(args.data, classname=classname, split=DatasetSplit.TEST, **kw)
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

    with open(os.path.join(out_dir, "eval.json"), "w") as f:
        json.dump(result, f, indent=2)
    return result


def flatten(classname, r):
    row = {"class": classname, "ckpt": r["ckpt"]}
    row.update({k: r[k] for k in ("i_auroc", "p_auroc", "pro", "pixel_ap")})
    for path, e in r.get("efficiency", {}).items():
        row.update({f"{path}_{k}": v for k, v in e.items()})
    for layer, e in r.get("layer", {}).items():
        row.update({f"{layer}_{k}": v for k, v in e.items()})
    return row


def write_summary(run_dir, ckpt):
    """Collect every eval_<ckpt>/eval.json of the run into one csv (+ Mean row)."""
    pattern = "eval_collapse_epoch_*" if ckpt == "collapse" else f"eval_{ckpt}"
    rows = []
    for p in sorted(glob.glob(os.path.join(run_dir, "models", "0", "mvtec_*", pattern, "eval.json"))):
        classname = p.split(os.sep)[-3].replace("mvtec_", "")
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
    ap.add_argument("--data", required=True, help="MVTec AD root")
    ap.add_argument("--ckpt", default="last", help="last | best | meta_epoch_010 | collapse")
    ap.add_argument("--classes", nargs="+", default=CLASSES)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--resize", type=int, default=256)
    ap.add_argument("--imagesize", type=int, default=224)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--bench", action="store_true", help="measure FPS / latency / VRAM")
    ap.add_argument("--layer_analysis", action="store_true")
    ap.add_argument("--feat_dump", action="store_true")
    ap.add_argument("--save_seg", action="store_true")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--n_latency", type=int, default=100)
    ap.add_argument("--bank_per_image", type=int, default=64)
    ap.add_argument("--n_vis", type=int, default=4)
    args = ap.parse_args()

    device = utils.set_torch_device([args.gpu] if torch.cuda.is_available() else [])
    for classname in args.classes:
        ckpt_dir = os.path.join(args.run, "models", "0", f"mvtec_{classname}")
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
