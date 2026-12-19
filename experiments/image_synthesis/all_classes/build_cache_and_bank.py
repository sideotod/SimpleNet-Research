import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from synthesis_utils import DATASET_ROOT, get_simplenet_env, sha256_file


@torch.no_grad()
def build_cache_and_bank(cls: str, out_dir: Path):
    t0 = time.monotonic()
    env = get_simplenet_env()
    dev = env["dev"]
    tf = env["tf"]
    synth = env["synth"]
    net = env["make_model"](seed=0)

    dataset_root = DATASET_ROOT / cls / "train/good"
    sources = json.loads((out_dir / "sources.json").read_text())
    kept = json.loads((out_dir / "kept.json").read_text())

    n_x = len(sources)
    n_pairs = len(kept)
    if n_pairs == 0:
        raise RuntimeError(f"kept.json is empty for {cls}")
    high_flags = [bool(r["is_high"]) for r in kept]
    n_hn = sum(high_flags)
    if n_hn == 0:
        raise RuntimeError(f"Zero High N pairs for {cls}")

    n_total = n_x + n_hn
    cache_path = out_dir / "features_X_HN.npy"
    feats = np.lib.format.open_memmap(cache_path, mode="w+", dtype=np.float32, shape=(n_total, 1296, 1536))

    def embed_batch(pil_list: list[Image.Image]) -> torch.Tensor:
        tens = torch.stack([tf(im) for im in pil_list]).to(dev)
        return net._embed(tens, evaluation=False)[0].reshape(len(pil_list), 1296, 1536)

    # 1. Embed ALL N_train X images once (slots 0..n_x-1)
    buf_im, buf_slot = [], []
    for src_i, row in enumerate(sources):
        p = dataset_root / row["file"]
        im = Image.open(p).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        buf_im.append(im)
        buf_slot.append(src_i)
        if len(buf_im) == 4:
            out = embed_batch(buf_im).cpu().numpy()
            for s_i, arr in zip(buf_slot, out):
                feats[s_i] = arr
            buf_im.clear()
            buf_slot.clear()
    if buf_im:
        out = embed_batch(buf_im).cpu().numpy()
        for s_i, arr in zip(buf_slot, out):
            feats[s_i] = arr

    # 2. Populate teacher normal bank once per unique src_i (32 random patches per unique X)
    rng = torch.Generator().manual_seed(0)
    teacher_feats, teacher_ids = [], []
    for src_i in range(n_x):
        fx = torch.from_numpy(np.array(feats[src_i], copy=True)).to(dev)
        j_t = torch.randperm(1296, generator=rng)[:32]
        teacher_feats.append(fx[j_t])
        teacher_ids.append(torch.full((32,), src_i, dtype=torch.long, device=dev))

    # 3. Embed D (always) and High N (ONLY when is_high; Low N is NEVER embedded or cached!)
    main_dir = out_dir / "main"
    xs, ds_list, ids_list, is_high_patch = [], [], [], []
    n_high_patches = []
    lens = []
    hn_cursor = 0

    for r in kept:
        src_i = int(r["i"])
        is_h = bool(r["is_high"])
        idx_list = r["mask"]["idx"]
        assert len(idx_list) > 0, f"Empty confirmed patch idx for {r['key']}"
        idx = torch.tensor(idx_list, dtype=torch.long, device=dev)
        lens.append(len(idx_list))

        xx = torch.from_numpy(np.array(feats[src_i], copy=True)).to(dev)
        d_im = Image.open(main_dir / f"{r['key']}D.png").convert("RGB")

        if is_h:
            n_im = Image.open(main_dir / f"{r['key']}N.png").convert("RGB")
            out2 = embed_batch([n_im, d_im])
            nn, dd = out2[0], out2[1]
            feats[n_x + hn_cursor] = nn.cpu().numpy()
            hn_cursor += 1

            n_high_patches.append(nn[idx])
            j_t = torch.randperm(1296, generator=rng)[:32]
            teacher_feats.append(nn[j_t])
            teacher_ids.append(torch.full((32,), src_i, dtype=torch.long, device=dev))
        else:
            dd = embed_batch([d_im])[0]

        xs.append(xx[idx])
        ds_list.append(dd[idx])
        # CRITICAL (Fix 2): store true source image index src_i (0..N_train-1), NOT pair index!
        ids_list.append(torch.full((len(idx_list),), src_i, dtype=torch.long, device=dev))
        is_high_patch.append(torch.full((len(idx_list),), is_h, dtype=torch.bool, device=dev))

    assert hn_cursor == n_hn, f"High N cursor mismatch: {hn_cursor} vs {n_hn}"
    feats.flush()
    assert all(np.isfinite(feats[k]).all() for k in range(n_total)), "Non-finite values in feature cache!"

    bank = torch.cat(teacher_feats, dim=0)
    bid = torch.cat(teacher_ids, dim=0)
    assert len(bank) == (n_x + n_hn) * 32

    x_all = torch.cat(xs, dim=0)
    d_all = torch.cat(ds_list, dim=0)
    ids_all = torch.cat(ids_list, dim=0)
    is_high_all = torch.cat(is_high_patch, dim=0)
    n_high_all = torch.cat(n_high_patches, dim=0)
    assert len(n_high_all) == int(is_high_all.sum().item())

    patch_to_nh = torch.full((len(x_all),), -1, dtype=torch.long)
    nh_p_cursor = 0
    for idx_p, flag in enumerate(is_high_all.cpu().tolist()):
        if flag:
            patch_to_nh[idx_p] = nh_p_cursor
            nh_p_cursor += 1
    assert nh_p_cursor == len(n_high_all)

    def distance(a: torch.Tensor, who: torch.Tensor) -> torch.Tensor:
        ds, j = synth._nn(a, who, bank, bid)
        assert (who != bid[j]).all(), "Self-source leak in teacher 1-NN!"
        assert torch.isfinite(ds).all(), "Non-finite teacher 1-NN distance!"
        return ds

    radius = distance(bank, bid).median()
    assert float(radius) > 0.0
    dx = distance(x_all, ids_all)
    dd_dist = distance(d_all, ids_all)
    target_d = dd_dist / radius
    assert torch.isfinite(target_d).all()

    cache_sha = sha256_file(cache_path)

    def q3(a: torch.Tensor) -> list[float]:
        return [round(float(v), 5) for v in torch.quantile(a, torch.tensor([0.05, 0.5, 0.95], device=dev)).tolist()]

    diag = {
        "cls": cls,
        "mode": "direct_F_D_general15",
        "n_x": n_x,
        "n_pairs": n_pairs,
        "n_hn": n_hn,
        "n_low": n_pairs - n_hn,
        "low_N_in_bank": 0,
        "low_N_in_cache": 0,
        "confirmed_patches_total": int(len(x_all)),
        "confirmed_patches_high": int(len(n_high_all)),
        "confirmed_patches_low": int(len(x_all) - len(n_high_all)),
        "teacher_bank_size": int(len(bank)),
        "radius_median": float(radius),
        "X_dist_q05_50_95": q3(dx),
        "D_direct_dist_q05_50_95": q3(dd_dist),
        "D_direct_target_q05_50_95": q3(0.5 + target_d),
        "D_direct_below_X_q95": round(float((dd_dist <= torch.quantile(dx, 0.95)).float().mean()), 4),
        "cache_bytes": int(cache_path.stat().st_size),
        "cache_sha256": cache_sha,
        "build_seconds": round(time.monotonic() - t0, 2),
    }

    bank_obj = {
        "cls": cls,
        "x": x_all.cpu(),
        "d": d_all.cpu(),
        "n_high": n_high_all.cpu(),
        "patch_to_nh": patch_to_nh.cpu(),
        "is_high_patch": is_high_all.cpu(),
        "lens": lens,
        "target_d": target_d.cpu(),
        "n_x": n_x,
        "n_hn": n_hn,
        "n_pairs": n_pairs,
        "low_N_in_bank": 0,
        "cache_sha256": cache_sha,
    }
    torch.save(bank_obj, out_dir / "bank.pt")
    (out_dir / "teacher.json").write_text(json.dumps(diag, indent=2))
    print(
        f"CACHE_BANK_DONE cls={cls} n_x={n_x} n_hn={n_hn} pairs={n_pairs} "
        f"patches={len(x_all)} rad={float(radius):.4f} sec={diag['build_seconds']:.1f}",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    build_cache_and_bank(args.cls, Path(args.out))
