import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_propagation

from synthesis_utils import list_train_good, sha256_file

BOX_SIZES = (32, 48, 64)
STRIDE = 16


def otsu_threshold(d: np.ndarray) -> int:
    hist = np.bincount(d.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return 0
    bins = np.arange(256, dtype=np.float64)
    w_b = np.cumsum(hist)
    w_f = total - w_b
    sum_total = float(np.dot(bins, hist))
    sum_b = np.cumsum(bins * hist)
    valid = (w_b > 0) & (w_f > 0)
    if not valid.any():
        return 0
    m_b = np.zeros(256, dtype=np.float64)
    m_f = np.zeros(256, dtype=np.float64)
    m_b[valid] = sum_b[valid] / w_b[valid]
    m_f[valid] = (sum_total - sum_b[valid]) / w_f[valid]
    var_between = np.zeros(256, dtype=np.float64)
    var_between[valid] = w_b[valid] * w_f[valid] * (m_b[valid] - m_f[valid]) ** 2
    return int(np.argmax(var_between))


def segment_foreground(im_512: Image.Image) -> tuple[np.ndarray, bool]:
    """Class-agnostic corner-vs-center foreground segmentation on 512x512 RGB image."""
    a = np.asarray(im_512, dtype=np.float32)
    corners = np.concatenate(
        [
            a[:24, :24].reshape(-1, 3),
            a[:24, -24:].reshape(-1, 3),
            a[-24:, :24].reshape(-1, 3),
            a[-24:, -24:].reshape(-1, 3),
        ],
        axis=0,
    )
    center = a[160:352, 160:352].reshape(-1, 3)

    cmask = np.zeros((512, 512), dtype=bool)
    cmask[:16, :16] = True
    cmask[:16, -16:] = True
    cmask[-16:, :16] = True
    cmask[-16:, -16:] = True

    med = np.median(corners, axis=0)
    d = np.clip(np.rint(np.linalg.norm(a - med, axis=2) / np.sqrt(3.0)), 0, 255).astype(np.uint8)
    cut = otsu_threshold(d)
    bg = d <= cut

    corner_std = float(corners.std(axis=0).mean())
    center_std = float(center.std(axis=0).mean())
    is_obj = bool((float(bg[cmask].mean()) > 0.75) and (corner_std < 0.65 * max(center_std, 1.0)))

    if is_obj:
        border = np.zeros((512, 512), dtype=bool)
        border[0, :] = True
        border[-1, :] = True
        border[:, 0] = True
        border[:, -1] = True
        fg = ~binary_propagation(border & bg, mask=bg)
    else:
        fg = np.ones((512, 512), dtype=bool)
    return fg, is_obj


def candidate_boxes_for_mask(fg: np.ndarray, strict: bool = True, sizes=BOX_SIZES) -> list[list[int]]:
    """Extract (l, t, w) boxes strictly inside [32, 480-w] on stride 16."""
    out = []
    for w in sizes:
        for t in range(32, 480 - w + 1, STRIDE):
            for l in range(32, 480 - w + 1, STRIDE):
                if strict:
                    if fg[t - 2 : t + w + 2, l - 2 : l + w + 2].all():
                        out.append([l, t, w])
                else:
                    if float(fg[t : t + w, l : l + w].mean()) >= 0.6:
                        out.append([l, t, w])
    return out


def extract_class_boxes(cls: str, out_dir: Path | None = None) -> dict:
    """Extract sources.json and boxes.json for all train/good images of cls."""
    t0 = time.monotonic()
    files = list_train_good(cls)
    n_train = len(files)

    sources = []
    fgs = []
    is_obj_flags = []
    coords = []

    for i, p in enumerate(files):
        im = Image.open(p).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        fg, is_obj = segment_foreground(im)
        bxs = candidate_boxes_for_mask(fg, strict=True)
        sources.append({"i": i, "file": p.name, "sha": sha256_file(p), "is_obj": is_obj, "fg_frac": round(float(fg.mean()), 4)})
        fgs.append(fg)
        is_obj_flags.append(is_obj)
        coords.append(bxs)

    imgs_with_64 = sum(1 for bxs in coords if any(w == 64 for _, _, w in bxs))
    frac_64 = imgs_with_64 / max(n_train, 1)
    used_fallback = False

    if frac_64 < 0.25:
        used_fallback = True
        for i in range(n_train):
            present = {w for _, _, w in coords[i]}
            missing = [w for w in BOX_SIZES if w not in present]
            if missing:
                extra = candidate_boxes_for_mask(fgs[i], strict=False, sizes=missing)
                coords[i].extend(extra)

    per_size_imgs = {str(w): sum(1 for bxs in coords if any(sz == w for _, _, sz in bxs)) for w in BOX_SIZES}
    per_size_total = {str(w): sum(sum(1 for _, _, sz in bxs if sz == w) for bxs in coords) for w in BOX_SIZES}

    summary = {
        "cls": cls,
        "n_train": n_train,
        "is_obj_frac": round(sum(is_obj_flags) / max(n_train, 1), 4),
        "strict_64_img_frac": round(frac_64, 4),
        "used_fallback": used_fallback,
        "imgs_with_size": per_size_imgs,
        "total_boxes_by_size": per_size_total,
        "min_boxes_per_img": min(len(bxs) for bxs in coords),
        "mean_boxes_per_img": round(sum(len(bxs) for bxs in coords) / max(n_train, 1), 1),
        "seconds": round(time.monotonic() - t0, 2),
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "sources.json").write_text(json.dumps(sources, indent=1))
        (out_dir / "boxes.json").write_text(json.dumps(coords))
        (out_dir / "boxes_summary.json").write_text(json.dumps(summary, indent=2))

    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = extract_class_boxes(args.cls, Path(args.out))
    print(json.dumps(res, indent=2), flush=True)
