"""PROPOSED, NOT YET APPROVED. Post-hoc score and feature comparison.

Run from the isolated experiment copy after user review. Outputs are written only
under --output; this does not change training or an existing result directory.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

import analysis
import evaluate
import synth
import utils


def summary(x):
    x = np.asarray(x, dtype=np.float64)
    return {"n": int(x.size), "mean": float(x.mean()), "std": float(x.std()),
            "q05": float(np.quantile(x, .05)), "q50": float(np.quantile(x, .5)),
            "q95": float(np.quantile(x, .95))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--class_name", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resize", type=int, default=256)
    parser.add_argument("--imagesize", type=int, default=224)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    args.dataset = "mvtec"
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)

    device = utils.set_torch_device([args.gpu] if torch.cuda.is_available() else [])
    utils.fix_seeds(args.seed, device)
    net = evaluate.build_net(device, args.imagesize)
    evaluate.load_ckpt(net, args.checkpoint)
    synth.setup(net)
    net.discriminator.eval()
    net.pre_projection.eval()
    train_ds, test_ds, _, _ = evaluate.build_data(args, args.class_name)
    cache = analysis.build_cache(net, train_ds, test_ds)
    with torch.no_grad():
        features = {k: net.pre_projection(cache[k]) for k in ("train", "good", "defect")}
        features["gaussian"] = features["train"] + cache["noise"]
    with torch.enable_grad():
        features["gas"] = synth.gas(net, features["train"], cache["noise"]).detach()
    with torch.no_grad():
        scores = {k: -net.discriminator(v).squeeze(1) for k, v in features.items()}
        distances = {
            k: analysis.nn_dist(v, features["train"], exclude_self=k in ("train", "gaussian", "gas"))
            for k, v in features.items()
        }
        gas_delta = features["gas"] - features["train"]
        cosine = F.cosine_similarity(gas_delta, cache["noise"], dim=1)
        # For a normality logit z, absolute d BCE / dz is sigmoid(-z) for
        # normal target 1 and sigmoid(z) for synthetic target 0.
        bce_gradient = {
            "normal": torch.sigmoid(scores["train"]),
            "gaussian": torch.sigmoid(-scores["gaussian"]),
            "gas": torch.sigmoid(-scores["gas"]),
        }
    score_np = {k: v.cpu().numpy() for k, v in scores.items()}
    results = {
        "checkpoint": args.checkpoint,
        "dataset": "mvtec", "class": args.class_name, "seed": args.seed,
        "resize": args.resize, "imagesize": args.imagesize,
        "defect_mask_overlap_threshold": cache["defect_threshold"],
        "scores": {k: summary(v) for k, v in score_np.items()},
        "nearest_other_train_distance": {k: summary(v.cpu().numpy()) for k, v in distances.items()},
        "perturbation_norm": {
            "gaussian": summary(cache["noise"].norm(dim=1).cpu().numpy()),
            "gas": summary(gas_delta.norm(dim=1).cpu().numpy()),
        },
        "gas_vs_gaussian_cosine": summary(cosine.cpu().numpy()),
        "absolute_bce_logit_gradient": {k: summary(v.cpu().numpy()) for k, v in bce_gradient.items()},
        "test_defect_vs_good_patch_auroc": float(roc_auc_score(
            np.r_[np.zeros(len(score_np["good"])), np.ones(len(score_np["defect"]))],
            np.r_[score_np["good"], score_np["defect"]])),
        "caveat": "Exploratory test-set patch analysis; synthetic samples share train sources;"
                  " scores across checkpoints need not share a calibrated scale.",
    }
    (out / "summary.json").write_text(json.dumps(results, indent=2))
    np.savez_compressed(out / "features_and_scores.npz", **{
        **{f"feature_{k}": v.cpu().numpy().astype(np.float32) for k, v in features.items()},
        **{f"score_{k}": v for k, v in score_np.items()},
    })
    fig, ax = plt.subplots(figsize=(7, 4))
    for name in ("good", "gaussian", "gas", "defect"):
        ax.hist(score_np[name], bins=80, density=True, histtype="step", label=name)
    ax.set(xlabel="Anomaly score (-discriminator)", ylabel="Density", title=args.class_name)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "score_distribution.png", dpi=160)
    plt.close(fig)
    rng = np.random.RandomState(args.seed)
    sample = {k: v.cpu().numpy()[rng.choice(len(v), min(len(v), 300), replace=False)]
              for k, v in features.items()}
    names = ("good", "gaussian", "gas", "defect")
    points = np.concatenate([sample[k] for k in names])
    projected = PCA(n_components=2, svd_solver="randomized", random_state=args.seed).fit_transform(points)
    fig, ax = plt.subplots(figsize=(6, 5))
    start = 0
    for name in names:
        end = start + len(sample[name])
        ax.scatter(projected[start:end, 0], projected[start:end, 1], s=6, alpha=.4, label=name)
        start = end
    ax.set(title=f"{args.class_name}: PCA within this checkpoint", xlabel="PC1", ylabel="PC2")
    ax.legend(markerscale=2)
    fig.tight_layout()
    fig.savefig(out / "feature_pca.png", dpi=160)
    plt.close(fig)
    print(out / "summary.json")


if __name__ == "__main__":
    main()
