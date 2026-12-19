import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T

sys.path.insert(0, str(Path.home() / "Projects/SimpleNet_B_1215"))
import backbones
import simplenet
import synth
import utils
from datasets.mvtec import IMAGENET_MEAN, IMAGENET_STD

DEV = torch.device("cuda:0")
ALPHAS = [0.5, 0.75, 1.0, 1.25, 1.5]
TF = T.Compose([T.Resize(329), T.CenterCrop(288), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def make_model():
    utils.fix_seeds(0)
    m = simplenet.SimpleNet(DEV)
    m.load(
        backbones.load("wideresnet50"),
        ["layer2", "layer3"],
        DEV,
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


def grid(a: np.ndarray) -> np.ndarray:
    p = np.array(Image.fromarray(a.astype("float32")).resize((329, 329), Image.Resampling.BILINEAR))[20:308, 20:308]
    return p.reshape(36, 8, 36, 8).mean((1, 3))


def support_idx(x: Image.Image, n: Image.Image, d: Image.Image, b: list[int]) -> list[int]:
    l, t, u, v = b
    m = np.zeros((512, 512), bool)
    m[t:v, l:u] = 1
    delta = np.minimum(*[np.abs(np.asarray(d, dtype=float) - np.asarray(p)).mean(2) for p in (x, n)])
    h = grid(delta * m)
    cov = grid(m)
    g = (cov >= 0.25) & (h >= max(10, 0.4 * h.max()))
    return np.flatnonzero(g).tolist()


@torch.no_grad()
def build():
    t0 = time.monotonic()
    root = Path.home() / "Projects/SimpleNet_NeonAuto_1215"
    cd_dir = root / "cd_direct"
    cd_dir.mkdir(parents=True, exist_ok=True)
    bauto = Path.home() / "Projects/SimpleNet_Bauto_1215"
    dataset_root = Path.home() / "datasets/MVTec_ad/screw/train/good"

    sources = json.loads((bauto / "sources.json").read_text())
    kept = json.loads((root / "kept.json").read_text())
    cuts = json.loads((root / "locked_train_cuts.json").read_text())
    split = json.loads((root / "pilot/split.json").read_text())

    cH, sH = float(cuts["cH"]), float(cuts["sH"])
    cL, sL = float(cuts["cL"]), float(cuts["sL"])
    assert sH == -1.0 and sL == -1.0

    pilot_ids = set(split["pilot_select_ids"] + split["pilot_holdout_ids"])
    kept_src_ids = [r["i"] for r in kept]
    assert len(kept) == 200 and len(set(kept_src_ids)) == 200
    assert len(set(kept_src_ids) & pilot_ids) == 0

    net = make_model()
    rng = torch.Generator().manual_seed(0)

    def embed(images):
        return net._embed(torch.stack([TF(x) for x in images]).to(DEV), evaluation=False)[0].reshape(
            len(images), 1296, 1536
        )

    xs, ds_list, ids_list, is_high_patch = [], [], [], []
    n_high_patches = []
    far_x_list = []
    far_n_high_list = []
    high_pair_map = []
    teacher_feats, teacher_ids = [], []
    lens = []
    pair_is_high = []
    high_sources, low_sources = [], []

    for r in kept:
        i = r["i"]
        src_row = sources[i]
        src_path = dataset_root / src_row["file"]
        assert hashlib.sha256(src_path.read_bytes()).hexdigest() == src_row["sha"]
        c_val = float(r["c"])
        assert c_val <= cL
        is_h = c_val <= cH
        pair_is_high.append(is_h)
        (high_sources if is_h else low_sources).append(i)

        x = Image.open(src_path).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        n_img = Image.open(root / "main" / f"{r['key']}N.png").convert("RGB")
        d_img = Image.open(root / "main" / f"{r['key']}D.png").convert("RGB")
        b = r["box"]
        assert support_idx(x, n_img, d_img, b) == r["mask"]["idx"]
        idx = torch.tensor(r["mask"]["idx"], device=DEV)
        assert len(idx) > 0
        lens.append(len(idx))

        l, t, u, v = b
        ma = np.zeros((512, 512), bool)
        ma[t:v, l:u] = 1
        cover = torch.tensor(grid(ma))
        assert (cover.flatten()[idx.cpu()] >= 0.25).all()
        far = torch.where((F.max_pool2d(cover[None], 5, 1, 2) == 0).flatten())[0]
        jj = far[torch.randperm(len(far), generator=rng)[:128]]

        xx, nn, dd = embed([x, n_img, d_img])
        # Direct F(D) confirmed patches only (no residual, no transplant, no alpha)
        xs.append(xx[idx])
        ds_list.append(dd[idx])
        ids_list.append(torch.full_like(idx, i))
        is_high_patch.append(torch.full((len(idx),), is_h, dtype=torch.bool, device=DEV))
        far_x_list.append(xx[jj])

        # Teacher normal bank: identical to train/build_bank.py (X always, High N only, ZERO Low N)
        j_t = torch.randperm(1296, generator=rng)[:32]
        teacher_feats.append(xx[j_t])
        teacher_ids.append(torch.full((32,), i, device=DEV))
        if is_h:
            high_pair_map.append(len(far_n_high_list))
            far_n_high_list.append(nn[jj])
            n_high_patches.append(nn[idx])
            teacher_feats.append(nn[j_t])
            teacher_ids.append(torch.full((32,), i, device=DEV))
        else:
            high_pair_map.append(-1)

    assert len(high_sources) == 75 and len(low_sources) == 125
    assert len(far_n_high_list) == 75

    bank = torch.cat(teacher_feats)
    bid = torch.cat(teacher_ids)
    assert len(bank) == 200 * 32 + 75 * 32
    bid_cpu = bid.cpu().tolist()
    for i in low_sources:
        assert bid_cpu.count(i) == 32
    for i in high_sources:
        assert bid_cpu.count(i) == 64

    x_all = torch.cat(xs)
    d_all = torch.cat(ds_list)
    ids_all = torch.cat(ids_list)
    is_high_all = torch.cat(is_high_patch)
    n_high_all = torch.cat(n_high_patches)
    assert len(n_high_all) == int(is_high_all.sum().item())

    patch_to_nh = torch.full((len(x_all),), -1, dtype=torch.long)
    nh_cursor = 0
    for idx_p, flag in enumerate(is_high_all.cpu().tolist()):
        if flag:
            patch_to_nh[idx_p] = nh_cursor
            nh_cursor += 1
    assert nh_cursor == len(n_high_all)

    def distance(a, who):
        ds, j = synth._nn(a, who, bank, bid)
        assert (who != bid[j]).all() and torch.isfinite(ds).all()
        return ds

    radius = distance(bank, bid).median()
    assert radius > 0
    dx = distance(x_all, ids_all)
    dd_dist = distance(d_all, ids_all)
    target_d = dd_dist / radius
    assert torch.isfinite(target_d).all()

    held_x = []
    for idx_i in split["pilot_holdout_ids"]:
        src_row = sources[idx_i]
        x_im = Image.open(dataset_root / src_row["file"]).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        fx = embed([x_im])[0]
        j_h = torch.randperm(1296, generator=rng)[:64]
        held_x.append(fx[j_h])
    held_x_t = torch.cat(held_x)

    # Strict parity verification against previous ../train/bank.pt (read-only)
    prev = torch.load(root / "train/bank.pt", map_location="cpu", weights_only=True)
    prev_teacher = json.loads((root / "train/teacher.json").read_text())
    assert torch.equal(x_all.cpu(), prev["x"]), "x tensor mismatch with train/bank.pt"
    assert torch.equal(n_high_all.cpu(), prev["n_high"]), "n_high tensor mismatch"
    assert torch.equal(patch_to_nh.cpu(), prev["patch_to_nh"]), "patch_to_nh mismatch"
    assert torch.equal(is_high_all.cpu(), prev["is_high_patch"]), "is_high_patch mismatch"
    assert torch.equal(torch.tensor(pair_is_high, dtype=torch.bool), prev["pair_is_high"]), "pair_is_high mismatch"
    assert torch.equal(torch.tensor(high_pair_map, dtype=torch.long), prev["high_pair_map"]), "high_pair_map mismatch"
    assert torch.equal(torch.stack(far_x_list).cpu(), prev["far_x"]), "far_x mismatch"
    assert torch.equal(torch.stack(far_n_high_list).cpu(), prev["far_n_high"]), "far_n_high mismatch"
    assert torch.equal(held_x_t.cpu(), prev["held_x"]), "held_x mismatch"
    assert lens == prev["lens"], "lens mismatch"
    assert abs(float(radius) - float(prev_teacher["radius_median"])) < 1e-6, "radius mismatch"
    # Confirm d_all is truly direct F(D) and NOT F(X)+delta
    assert not torch.allclose(d_all.cpu(), prev["x"] + prev["delta"], atol=1e-3), "d_all unexpectedly equals F(X)+delta!"

    def q(a):
        return torch.quantile(a, torch.tensor([0.05, 0.5, 0.95], device=DEV)).tolist()

    diag = {
        "mode": "direct_F_D_no_residual_no_alpha",
        "prev_bank_normal_parity_verified": True,
        "pairs_total": len(kept),
        "high_pairs": len(high_sources),
        "low_pairs": len(low_sources),
        "fail_pairs": 0,
        "confirmed_patches_total": int(len(x_all)),
        "confirmed_patches_high": int(len(n_high_all)),
        "confirmed_patches_low": int(len(x_all) - len(n_high_all)),
        "teacher_bank_size": int(len(bank)),
        "teacher_bank_low_N_count": 0,
        "radius_median": float(radius),
        "X_dist_q05_50_95": q(dx),
        "D_direct_dist_q05_50_95": q(dd_dist),
        "D_direct_target_q05_50_95": q(0.5 + target_d),
        "D_direct_below_X_q95": float((dd_dist <= torch.quantile(dx, 0.95)).float().mean()),
        "build_seconds": round(time.monotonic() - t0, 2),
    }
    (cd_dir / "teacher.json").write_text(json.dumps(diag, indent=2))
    bank_obj = {
        "x": x_all.cpu(),
        "d": d_all.cpu(),
        "n_high": n_high_all.cpu(),
        "patch_to_nh": patch_to_nh.cpu(),
        "is_high_patch": is_high_all.cpu(),
        "pair_is_high": torch.tensor(pair_is_high, dtype=torch.bool),
        "high_pair_map": torch.tensor(high_pair_map, dtype=torch.long),
        "far_x": torch.stack(far_x_list).cpu(),
        "far_n_high": torch.stack(far_n_high_list).cpu(),
        "lens": lens,
        "target_d": target_d.cpu(),
        "held_x": held_x_t.cpu(),
        "low_N_in_bank": 0,
    }
    with open(cd_dir / "bank.pt", "xb") as f:
        torch.save(bank_obj, f)

    bank_sha = hashlib.sha256((cd_dir / "bank.pt").read_bytes()).hexdigest()
    (cd_dir / "bank.sha256").write_text(bank_sha + "\n")
    print("CD_BANK_BUILT", json.dumps({"bank_sha256": bank_sha, **diag}, indent=2), flush=True)


if __name__ == "__main__":
    build()
