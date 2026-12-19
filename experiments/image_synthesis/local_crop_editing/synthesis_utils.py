import hashlib
import sys
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = [
    "pill",
    "capsule",
    "transistor",
    "cable",
    "leather",
    "wood",
    "tile",
    "hazelnut",
    "toothbrush",
    "metal_nut",
    "bottle",
    "grid",
    "zipper",
    "carpet",
    "screw",
]

PROJECT_ROOT = Path.home() / "Projects/SimpleNet_Zoom2Train_1216"
V1_ROOT = Path.home() / "Projects/SimpleNet_General15_1216"
SIMPLENET_ROOT = Path.home() / "Projects/SimpleNet_B_1215"
VLM_DIR = Path.home() / "Projects/SimpleNet_Etoy_1215/vlm"
FLUX_DIR = Path.home() / "models/FLUX.2-klein-4B"
DATASET_ROOT = Path.home() / "datasets/MVTec_ad"

SIMPLENET_PY = "/home/dlckdals/miniconda3/envs/simplenet/bin/python3"
EDITOR_PY = "/home/dlckdals/Projects/SimpleNet_s2_20261215/.editor/bin/python"

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def list_train_good(cls: str) -> list[Path]:
    """Return sorted train/good image paths for a class. Never accesses test data."""
    good_dir = DATASET_ROOT / cls / "train/good"
    if not good_dir.is_dir():
        raise FileNotFoundError(f"Missing train/good directory: {good_dir}")
    files = sorted(p for p in good_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not files:
        raise RuntimeError(f"No training images found in {good_dir}")
    return files


def seed_of(s: str) -> int:
    return int.from_bytes(hashlib.sha256(("0:" + s).encode()).digest()[:4], "big")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(16 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def block8_color_diff(x_arr: np.ndarray, n_arr: np.ndarray, box: list[int]) -> float:
    l, t, u, v = box
    w, h = u - l, v - t
    x_c = x_arr[t:v, l:u, :].astype(np.float32).reshape(h // 8, 8, w // 8, 8, 3).mean(axis=(1, 3))
    n_c = n_arr[t:v, l:u, :].astype(np.float32).reshape(h // 8, 8, w // 8, 8, 3).mean(axis=(1, 3))
    return float(np.abs(x_c - n_c).max())


def grid(a: np.ndarray) -> np.ndarray:
    p = np.array(Image.fromarray(a.astype("float32")).resize((329, 329), Image.Resampling.BILINEAR))[20:308, 20:308]
    return p.reshape(36, 8, 36, 8).mean((1, 3))


def is_mag(arr: np.ndarray) -> np.ndarray:
    """Magenta pixel mask for (N, 3) float array."""
    return (arr[:, 0] - arr[:, 1] > 45.0) & (arr[:, 2] - arr[:, 1] > 45.0)


def support(x: Image.Image, n: Image.Image, d: Image.Image, b: list[int]) -> dict:
    """Adaptive dark-surface support check & 36x36 confirmed anomaly patch indices."""
    l, t, u, v = b
    m = np.zeros((512, 512), dtype=bool)
    m[t:v, l:u] = True
    far = np.ones_like(m)
    far[max(0, t - 16) : min(512, v + 16), max(0, l - 16) : min(512, u + 16)] = False

    x_arr = np.asarray(x, dtype=np.float64)
    n_arr = np.asarray(n, dtype=np.float64)
    d_arr = np.asarray(d, dtype=np.float64)

    delta = np.minimum(np.abs(d_arr - x_arr).mean(axis=2), np.abs(d_arr - n_arr).mean(axis=2))
    h = grid(delta * m)
    cov = grid(m)
    g = (cov >= 0.25) & (h >= max(8.0, 0.4 * float(h.max())))

    thr = min(24.0, max(14.0, 0.4 * float(x_arr[m].mean())))
    p95 = float(np.quantile(delta[m], 0.95))
    frac_thr = float((delta[m] >= thr).mean())
    inner = float(delta[m].mean())
    outer = float(delta[far].mean())

    good = (p95 >= thr) and (frac_thr >= 0.02) and (inner >= 2.0 * outer) and bool(g.any())
    return dict(
        good=bool(good),
        idx=np.flatnonzero(g).tolist(),
        inner=inner,
        outer=outer,
        p95=p95,
        thr=round(thr, 4),
        frac_thr=round(frac_thr, 4),
    )


def get_simplenet_env():
    """Lazy loader for SimpleNet modules & transforms (requires simplenet conda env)."""
    import torch
    from torchvision import transforms as T

    if str(SIMPLENET_ROOT) not in sys.path:
        sys.path.insert(0, str(SIMPLENET_ROOT))
    import backbones
    import metrics
    import simplenet
    import synth
    import utils
    from datasets.mvtec import IMAGENET_MEAN, IMAGENET_STD

    dev = torch.device("cuda:0")
    tf = T.Compose([T.Resize(329), T.CenterCrop(288), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    def make_model(seed: int = 0):
        utils.fix_seeds(seed)
        m = simplenet.SimpleNet(dev)
        m.load(
            backbones.load("wideresnet50"),
            ["layer2", "layer3"],
            dev,
            (3, 288, 288),
            1536,
            1536,
            embedding_size=256,
            dsc_hidden=1024,
            pre_proj=1,
            meta_epochs=40,
            gan_epochs=4,
            dsc_margin=0.5,
        )
        m.forward_modules.eval()
        return m

    return dict(
        dev=dev,
        tf=tf,
        make_model=make_model,
        backbones=backbones,
        metrics=metrics,
        simplenet=simplenet,
        synth=synth,
        utils=utils,
    )
