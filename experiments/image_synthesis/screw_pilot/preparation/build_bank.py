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
    train_dir = root / "train"
    train_dir.mkdir(parents=True, exist_ok=True)
    bauto = Path.home() / "Projects/SimpleNet_Bauto_1215"
    dataset_root = Path.home() / "datasets/MVTec_ad/screw/train/good"

    sources = json.loads((bauto / "sources.json").read_text())
    kept = json.loads((root / "kept.json").read_text())
    cuts = json.loads((root / "locked_train_cuts.json").read_text())
    split = json.loads((root / "pilot/split.json").read_text())

    cH, sH = float(cuts["cH"]), float(cuts["sH"])
    cL, sL = float(cuts["cL"]), float(cuts["sL"])
    assert sH == -1.0 and sL == -1.0, f"Expected cosine disabled, got sH={sH}, sL={sL}"

    pilot_ids = set(split["pilot_select_ids"] + split["pilot_holdout_ids"])
    kept_src_ids = [r["i"] for r in kept]
    assert len(kept) == 200
    assert len(set(kept_src_ids)) == 200, "Duplicate source in kept.json"
    assert len(set(kept_src_ids) & pilot_ids) == 0, "Pilot source leaked into main kept.json"

    net = make_model()
    rng = torch.Generator().manual_seed(0)

    def embed(images):
        return net._embed(torch.stack([TF(x) for x in images]).to(DEV), evaluation=False)[0].reshape(
            len(images), 1296, 1536
        )

    xs, deltas, ids_list, is_high_patch = [], [], [], []
    n_high_patches = []
    far_x_list = []
    far_n_high_list = []
    high_pair_map = []  # index into far_n_high_list if High, else -1
    teacher_feats, teacher_ids = [], []
    lens = []
    pair_is_high = []
    high_sources, low_sources = [], []

    for pair_idx, r in enumerate(kept):
        i = r["i"]
        src_row = sources[i]
        src_path = dataset_root / src_row["file"]
        assert hashlib.sha256(src_path.read_bytes()).hexdigest() == src_row["sha"]
        c_val = float(r["c"])
        assert c_val <= cL, f"Unexpected Fail pair {r['key']} c={c_val}"
        is_h = c_val <= cH
        pair_is_high.append(is_h)
        if is_h:
            high_sources.append(i)
        else:
            low_sources.append(i)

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
        # Confirmed patches: X and residual (F(D) - F(N))
        xs.append(xx[idx])
        deltas.append(dd[idx] - nn[idx])
        ids_list.append(torch.full_like(idx, i))
        is_high_patch.append(torch.full((len(idx),), is_h, dtype=torch.bool, device=DEV))
        far_x_list.append(xx[jj])

        # Teacher normal bank: X always; High N ONLY for High pairs; NEVER Low N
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
    assert len(bank) == 200 * 32 + 75 * 32  # 8800 patches, ZERO Low N!
    # Verify Low sources appear ONLY 32 times (from X only), High sources appear 64 times (32 X + 32 High N)
    bid_cpu = bid.cpu().tolist()
    for i in low_sources:
        assert bid_cpu.count(i) == 32, f"Low source {i} count in teacher bank = {bid_cpu.count(i)} != 32"
    for i in high_sources:
        assert bid_cpu.count(i) == 64, f"High source {i} count in teacher bank = {bid_cpu.count(i)} != 64"

    x_all = torch.cat(xs)
    delta_all = torch.cat(deltas)
    ids_all = torch.cat(ids_list)
    is_high_all = torch.cat(is_high_patch)
    n_high_all = torch.cat(n_high_patches)
    assert len(n_high_all) == int(is_high_all.sum().item())

    # Build patch-to-n_high index map (-1 for Low patches)
    patch_to_nh = torch.full((len(x_all),), -1, dtype=torch.long)
    nh_cursor = 0
    for idx_p, flag in enumerate(is_high_all.cpu().tolist()):
        if flag:
            patch_to_nh[idx_p] = nh_cursor
            nh_cursor += 1
    assert nh_cursor == len(n_high_all)

    # GD distance map with self-neighbor exclusion (synth._nn)
    def distance(a, who):
        ds, j = synth._nn(a, who, bank, bid)
        assert (who != bid[j]).all() and torch.isfinite(ds).all()
        return ds

    radius = distance(bank, bid).median()
    assert radius > 0
    dx = distance(x_all, ids_all)

    def q(a):
        return torch.quantile(a, torch.tensor([0.05, 0.5, 0.95], device=DEV)).tolist()

    diag = {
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
        "alpha": {},
        "build_seconds": 0.0,
    }

    targets = []
    for a in ALPHAS:
        z = x_all + a * delta_all
        dz = distance(z, ids_all)
        diag["alpha"][str(a)] = {
            "dist_q05_50_95": q(dz),
            "target_q05_50_95": q(0.5 + dz / radius),
            "below_X_q95": float((dz <= torch.quantile(dx, 0.95)).float().mean()),
            "neg_feature_frac": float((z < 0).float().mean()),
        }
        targets.append(dz / radius)
    targets_t = torch.stack(targets)
    assert torch.isfinite(targets_t).all()

    # Held-out normal X diagnostic (12 pilot_holdout sources, NEVER test data!)
    held_x = []
    for idx_i in split["pilot_holdout_ids"]:
        src_row = sources[idx_i]
        x_im = Image.open(dataset_root / src_row["file"]).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        fx = embed([x_im])[0]
        j_h = torch.randperm(1296, generator=rng)[:64]
        held_x.append(fx[j_h])
    held_x_t = torch.cat(held_x)

    diag["build_seconds"] = round(time.monotonic() - t0, 2)
    (train_dir / "teacher.json").write_text(json.dumps(diag, indent=2))
    bank_obj = {
        "x": x_all.cpu(),
        "delta": delta_all.cpu(),
        "n_high": n_high_all.cpu(),
        "patch_to_nh": patch_to_nh.cpu(),
        "is_high_patch": is_high_all.cpu(),
        "pair_is_high": torch.tensor(pair_is_high, dtype=torch.bool),
        "high_pair_map": torch.tensor(high_pair_map, dtype=torch.long),
        "far_x": torch.stack(far_x_list).cpu(),
        "far_n_high": torch.stack(far_n_high_list).cpu(),
        "lens": lens,
        "targets": targets_t.cpu(),
        "held_x": held_x_t.cpu(),
        "alphas": ALPHAS,
        "low_N_in_bank": 0,
    }
    with open(train_dir / "bank.pt", "xb") as f:
        torch.save(bank_obj, f)

    # Save SHA256 of bank.pt for parity verification
    bank_sha = hashlib.sha256((train_dir / "bank.pt").read_bytes()).hexdigest()
    (train_dir / "bank.sha256").write_text(bank_sha + "\n")
    print("BANK_BUILT", json.dumps({"bank_sha256": bank_sha, **diag}, indent=2), flush=True)


if __name__ == "__main__":
    build()
