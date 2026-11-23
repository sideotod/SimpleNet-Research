"""Per-meta-epoch feature analysis for SimpleNet (HW2 addition).

Called from SimpleNet.train() only when main.py is run with --feat_analysis.

Reproducibility: the MVTec transforms consume the global torch RNG even with
p=0 (ColorJitter / RandomFlip / RandomAffine), and DataLoader iterators draw a
seed from it. Everything here therefore runs inside torch.random.fork_rng, reads
images with dataset[i] (no DataLoader), and samples with local generators only,
so the training run is identical with or without --feat_analysis.

Patch sets (fixed for the whole run):
    train  : normal train patches              (adapter input, cached once)
    good   : patches of normal test images
    defect : patches inside the GT mask of defective test images
    fake   : adapter(train) + fixed Gaussian noise (same std as training)
"""
import numpy as np
import torch
import torch.nn.functional as F
from sklearn import metrics as skm

N_TRAIN, N_GOOD, N_DEFECT = 2000, 1000, 1000
MAX_IMAGES = 32   # images per set used to build the cache
SEED = 0


def rng_devices(device):
    return [device.index or 0] if device.type == "cuda" else []


def nn_dist(query, bank, exclude_self=False, chunk=1024):
    """Distance from each query row to its nearest row in bank."""
    out = []
    for s in range(0, len(query), chunk):
        d = torch.cdist(query[s:s + chunk], bank)
        if exclude_self:
            rows = torch.arange(d.shape[0], device=d.device)
            d[rows, rows + s] = float("inf")
        out.append(d.min(1).values)
    return torch.cat(out)


def auroc(neg, pos):
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    s = torch.cat([neg, pos]).float().cpu().numpy()
    return float(skm.roc_auc_score(y, s))


@torch.no_grad()
def embed(net, images):
    """Backbone features before the adapter: (B*H*W, C) and the patch grid (H, W)."""
    images = images.to(torch.float).to(net.device)
    feats, patch_shapes = net._embed(images, provide_patch_shapes=True, evaluation=True)
    return feats, patch_shapes[0]


@torch.no_grad()
def build_cache(net, train_ds, test_ds, batch_size=8):
    """Sample fixed patch sets (adapter input). Built once, before training."""
    rng = np.random.RandomState(SEED)

    def pick(ids, k):
        ids = np.asarray(list(ids))
        return ids if len(ids) <= k else np.sort(rng.choice(ids, k, replace=False))

    items = test_ds.data_to_iterate  # (classname, anomaly, image_path, mask_path)
    train_ids = pick(range(len(train_ds)), MAX_IMAGES)
    good_ids = pick([i for i, x in enumerate(items) if x[1] == "good"], MAX_IMAGES)
    defect_ids = pick([i for i, x in enumerate(items) if x[1] != "good"], MAX_IMAGES)

    def collect(ds, ids):
        feats, masks = [], []
        for s in range(0, len(ids), batch_size):
            batch = [ds[int(i)] for i in ids[s:s + batch_size]]
            f, (h, w) = embed(net, torch.stack([b["image"] for b in batch]))
            m = F.adaptive_avg_pool2d(torch.stack([b["mask"] for b in batch]), (h, w))
            feats.append(f)
            masks.append(m.reshape(-1).to(f.device))
        return torch.cat(feats), torch.cat(masks)

    with torch.random.fork_rng(devices=rng_devices(net.device)):
        train_f, _ = collect(train_ds, train_ids)
        good_f, _ = collect(test_ds, good_ids)
        defect_f, defect_m = collect(test_ds, defect_ids)

    # Patch counts as defect if >50% of it lies inside the GT mask
    # (falls back to any overlap for classes with very thin defects).
    thr = 0.5 if int((defect_m > 0.5).sum()) >= 50 else 0.0
    defect_f = defect_f[defect_m > thr]

    def sub(x, k):
        if len(x) <= k:
            return x
        return x[torch.from_numpy(np.sort(rng.choice(len(x), k, replace=False))).to(x.device)]

    cache = {"train": sub(train_f, N_TRAIN), "good": sub(good_f, N_GOOD),
             "defect": sub(defect_f, N_DEFECT), "defect_threshold": thr, "prev": None}
    g = torch.Generator().manual_seed(SEED + 1)
    cache["noise"] = (torch.randn(cache["train"].shape, generator=g) * net.noise_std).to(net.device)

    # Before the adapter nothing changes during training -> compute once.
    cache["before"] = {
        "nn_before/train": nn_dist(cache["train"], cache["train"], exclude_self=True).mean().item(),
        "nn_before/good": nn_dist(cache["good"], cache["train"]).mean().item(),
        "nn_before/defect": nn_dist(cache["defect"], cache["train"]).mean().item(),
        "noise_norm": cache["noise"].norm(dim=1).mean().item(),
    }
    return cache


@torch.no_grad()
def project(net, cache):
    """Adapter outputs, fake features, and anomaly scores (-D) for every patch set."""
    proj = net.pre_projection if net.pre_proj > 0 else (lambda x: x)
    if net.pre_proj > 0:
        net.pre_projection.eval()
    net.discriminator.eval()
    feats = {k: proj(cache[k]) for k in ("train", "good", "defect")}
    feats["fake"] = feats["train"] + cache["noise"]
    scores = {k: -net.discriminator(v).squeeze(1) for k, v in feats.items()}
    return feats, scores


def _params(module):
    return torch.cat([p.detach().reshape(-1) for p in module.parameters()]).clone()


@torch.no_grad()
def feature_epoch(net, cache, epoch):
    """Scalar statistics for one meta epoch. Logged to TensorBoard as fa/*."""
    with torch.random.fork_rng(devices=rng_devices(net.device)):
        feats, scores = project(net, cache)

        out = dict(cache["before"])
        for k, v in scores.items():
            out[f"score_mean/{k}"] = v.mean().item()
            out[f"score_std/{k}"] = v.std().item()
        th = net.dsc_margin
        out["p_true"] = (-scores["train"] >= th).float().mean().item()
        out["p_fake"] = (-scores["fake"] < -th).float().mean().item()
        out["auroc/defect_vs_good"] = auroc(scores["good"], scores["defect"])
        out["auroc/fake_vs_train"] = auroc(scores["train"], scores["fake"])
        out["nn_after/train"] = nn_dist(feats["train"], feats["train"], exclude_self=True).mean().item()
        for k in ("good", "defect", "fake"):
            out[f"nn_after/{k}"] = nn_dist(feats[k], feats["train"]).mean().item()

        # Relative weight change since the previous meta epoch
        cur = {"adapter": _params(net.pre_projection) if net.pre_proj > 0 else None,
               "dsc": _params(net.discriminator)}
        for k, w in cur.items():
            prev = None if cache["prev"] is None else cache["prev"][k]
            if w is not None and prev is not None:
                out[f"weight_change/{k}"] = ((w - prev).norm() / prev.norm()).item()
        cache["prev"] = cur

    for k, v in out.items():
        net.logger.logger.add_scalar(f"fa/{k}", v, epoch)
    return out
