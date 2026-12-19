import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from synthesis_utils import DATASET_ROOT, get_simplenet_env


def normalize_and_eval(metrics_mod, scores, segmentations, labels_gt, masks_gt, compute_pro: bool):
    """Exact normalization parity with SimpleNet_B_1215/simplenet.py::_evaluate, with optional AU-PRO."""
    scores_arr = np.squeeze(np.array(scores))
    img_min = scores_arr.min(axis=-1)
    img_max = scores_arr.max(axis=-1)
    denom = max(float(img_max - img_min), 1e-12)
    scores_norm = (scores_arr - img_min) / denom

    i_auroc = float(metrics_mod.compute_imagewise_retrieval_metrics(scores_norm, labels_gt)["auroc"])

    segs = np.array(segmentations)
    min_scores = segs.reshape(len(segs), -1).min(axis=-1).reshape(-1, 1, 1, 1)
    max_scores = segs.reshape(len(segs), -1).max(axis=-1).reshape(-1, 1, 1, 1)
    norm_segs = np.zeros_like(segs)
    for min_s, max_s in zip(min_scores, max_scores):
        norm_segs += (segs - min_s) / max(float((max_s - min_s).item()), 1e-2)
    norm_segs = norm_segs / len(scores_norm)

    pixel_scores = metrics_mod.compute_pixelwise_retrieval_metrics(norm_segs, masks_gt)
    p_auroc = float(pixel_scores["auroc"])
    pixel_ap = float(pixel_scores["pixel_ap"])

    pro = None
    if compute_pro:
        pro = float(metrics_mod.compute_pro(np.squeeze(np.array(masks_gt)), norm_segs))

    return i_auroc, p_auroc, pixel_ap, pro


@torch.no_grad()
def evaluate_f2_gd(
    cls: str,
    out_dir: Path,
    eval_from: int = 21,
    eval_to: int = 40,
    pro_from: int = 36,
    cleanup: bool = False,
):
    t0 = time.monotonic()
    env = get_simplenet_env()
    dev = env["dev"]
    metrics_mod = env["metrics"]
    net = env["make_model"](seed=0)
    net.pre_projection.eval()
    net.discriminator.eval()

    from datasets.mvtec import DatasetSplit, MVTecDataset

    test = MVTecDataset(
        str(DATASET_ROOT),
        classname=cls,
        resize=329,
        imagesize=288,
        split=DatasetSplit.TEST,
    )
    data = torch.utils.data.DataLoader(test, batch_size=4, shuffle=False, num_workers=1)
    bank, labels, masks = [], [], []
    for batch in data:
        x = batch["image"].to(dev)
        labels.extend(batch["is_anomaly"].numpy().tolist())
        masks.extend(batch["mask"].numpy().tolist())
        f, sh = net._embed(x, evaluation=True)
        assert tuple(sh[0]) == (36, 36)
        bank.append((f, len(x)))

    ckpt_dir = out_dir / "f2_gd"
    metrics_path = out_dir / "metrics.jsonl"
    if metrics_path.exists():
        metrics_path.unlink()

    rows = []
    for ep in range(eval_from, eval_to + 1):
        ckpt_file = ckpt_dir / f"{ep}.pt"
        proj, disc = torch.load(ckpt_file, map_location=dev, weights_only=True)
        net.pre_projection.load_state_dict(proj)
        net.discriminator.load_state_dict(disc)
        scores, seg = [], []
        start = time.monotonic()
        for o, b in bank:
            logits = -net.discriminator(net.pre_projection(o)).cpu().numpy()
            scores.extend(net.patch_maker.score(logits.reshape(b, 1296, 1)))
            maps, _ = net.anomaly_segmentor.convert_to_segmentation(
                logits.reshape(b, 36, 36), torch.zeros((b, 36, 36, 1), device=dev)
            )
            seg.extend(maps)
        do_pro = ep >= pro_from
        i_auroc, p_auroc, pixel_ap, pro = normalize_and_eval(metrics_mod, scores, seg, labels, masks, compute_pro=do_pro)
        row = {
            "cls": cls,
            "arm": "F2_GD",
            "epoch": ep,
            "seconds": round(time.monotonic() - start, 3),
            "i_auroc": i_auroc,
            "pixel_auroc": p_auroc,
            "pixel_ap": pixel_ap,
            "pro": pro,
        }
        rows.append(row)
        with open(metrics_path, "a") as f:
            print(json.dumps(row, allow_nan=False), file=f)
        pro_str = f"{pro*100:.2f}" if pro is not None else "-"
        print(
            f"EVAL cls={cls} ep={ep:02d} sec={row['seconds']:.2f} "
            f"i_auc={i_auroc*100:.2f} p_auc={p_auroc*100:.2f} pap={pixel_ap*100:.2f} pro={pro_str}",
            flush=True,
        )

    def agg(sub_rows: list[dict], keys: tuple[str, ...]) -> dict:
        out = {}
        for k in keys:
            vals = [float(r[k]) for r in sub_rows if r[k] is not None]
            if vals:
                out[k] = {"mean": round(float(np.mean(vals)), 6), "std": round(float(np.std(vals)), 6)}
        return out

    rows_pro = [r for r in rows if r["epoch"] >= pro_from]
    ep_last = rows[-1]
    report = {
        "cls": cls,
        "arm": "F2_GD",
        "eval_from": eval_from,
        "eval_to": eval_to,
        "pro_from": pro_from,
        "n_test_images": len(labels),
        "ep_last": {
            "epoch": ep_last["epoch"],
            "i_auroc": round(ep_last["i_auroc"], 6),
            "pixel_auroc": round(ep_last["pixel_auroc"], 6),
            "pixel_ap": round(ep_last["pixel_ap"], 6),
            "pro": round(ep_last["pro"], 6) if ep_last["pro"] is not None else None,
        },
        "summary_all_eval_epochs": agg(rows, ("i_auroc", "pixel_auroc", "pixel_ap")),
        "summary_pro_epochs": agg(rows_pro, ("i_auroc", "pixel_auroc", "pixel_ap", "pro")),
        "eval_wall_seconds": round(time.monotonic() - t0, 2),
    }

    if cleanup:
        removed = []
        cache_file = out_dir / "features_X_HN.npy"
        if cache_file.exists():
            cache_file.unlink()
            removed.append(cache_file.name)
        for ep in range(eval_from, pro_from):
            f_ep = ckpt_dir / f"{ep}.pt"
            if f_ep.exists():
                f_ep.unlink()
                removed.append(f"f2_gd/{f_ep.name}")
        report["cleanup_removed"] = removed

    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    print(f"EVAL_DONE cls={cls} wall={report['eval_wall_seconds']:.1f}s ep{ep_last['epoch']}={report['ep_last']}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval-from", type=int, default=21)
    ap.add_argument("--eval-to", type=int, default=40)
    ap.add_argument("--pro-from", type=int, default=36)
    ap.add_argument("--cleanup", action="store_true")
    args = ap.parse_args()
    evaluate_f2_gd(
        args.cls,
        Path(args.out),
        eval_from=args.eval_from,
        eval_to=args.eval_to,
        pro_from=args.pro_from,
        cleanup=args.cleanup,
    )
