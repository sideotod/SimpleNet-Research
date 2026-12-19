import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from synthesis_utils import get_simplenet_env


class WithoutReplacementCyclicPool:
    """Deterministic seed-0 without-replacement cyclic pool persisting across epochs."""

    def __init__(self, size: int, seed: int = 0):
        self.size = int(size)
        assert self.size > 0
        self.gen = torch.Generator().manual_seed(seed)
        self.perm = torch.randperm(self.size, generator=self.gen).numpy().astype(np.int64)
        self.ptr = 0
        self.cycles = 0
        self.counts = np.zeros(self.size, dtype=np.int32)

    def draw(self, k: int) -> np.ndarray:
        if k == 0:
            return np.empty((0,), dtype=np.int64)
        out = []
        rem = k
        while rem > 0:
            avail = self.size - self.ptr
            take = min(rem, avail)
            chunk = self.perm[self.ptr : self.ptr + take]
            out.append(chunk)
            self.ptr += take
            rem -= take
            if self.ptr == self.size:
                self.cycles += 1
                self.perm = torch.randperm(self.size, generator=self.gen).numpy().astype(np.int64)
                self.ptr = 0
        idx = out[0] if len(out) == 1 else np.concatenate(out)
        np.add.at(self.counts, idx, 1)
        return idx

    def stats(self) -> dict:
        return {
            "pool_size": self.size,
            "unique_visited": int((self.counts > 0).sum()),
            "min_exposure": int(self.counts.min()),
            "max_exposure": int(self.counts.max()),
            "full_cycles": int(self.cycles),
            "total_draws": int(self.counts.sum()),
        }


def train_f2_gd(
    cls: str,
    out_dir: Path,
    epochs: int = 40,
    steps_per_epoch: int = 320,
    save_from: int = 21,
    seed: int = 0,
):
    env = get_simplenet_env()
    dev = env["dev"]
    net = env["make_model"](seed=seed)

    init_hash = hashlib.sha256()
    for p in list(net.pre_projection.parameters()) + list(net.discriminator.parameters()):
        init_hash.update(p.detach().cpu().numpy().tobytes())
    init_sha = init_hash.hexdigest()

    obj = torch.load(out_dir / "bank.pt", map_location="cpu", weights_only=True)
    assert obj["low_N_in_bank"] == 0, "Low N detected in bank!"
    n_x = int(obj["n_x"])
    n_hn = int(obj["n_hn"])
    n_pairs = int(obj["n_pairs"])
    cache_sha = str(obj["cache_sha256"])

    feats = np.load(out_dir / "features_X_HN.npy", mmap_mode="r")
    assert feats.shape == (n_x + n_hn, 1296, 1536), f"Unexpected cache shape: {feats.shape}"

    lens = torch.tensor(obj["lens"], dtype=torch.long)
    assert len(lens) == n_pairs and n_pairs > 0
    pos = torch.arange(int(lens.sum())).split(lens.tolist())

    x = obj["x"].to(dev)
    d_direct = obj["d"].to(dev)
    n_high = obj["n_high"].to(dev)
    patch_to_nh = obj["patch_to_nh"].to(dev)
    is_high_patch = obj["is_high_patch"].to(dev)
    target_d = obj["target_d"].to(dev)
    del obj

    # Separate cyclic pools: pure X (n_x * 1296) and High N (n_hn * 1296); D & Low N strictly excluded
    x_pool = WithoutReplacementCyclicPool(n_x * 1296, seed=seed)
    hn_pool = WithoutReplacementCyclicPool(n_hn * 1296, seed=seed)

    batch_pairs = min(16, len(lens))
    g = torch.Generator().manual_seed(seed)
    order: list[int] = []
    ckpt_dir = out_dir / "f2_gd"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "training.jsonl"
    if log_path.exists():
        log_path.unlink()

    def score(a: torch.Tensor) -> torch.Tensor:
        return -net.discriminator(net.pre_projection(a)).flatten()

    for ep in range(1, epochs + 1):
        start = time.monotonic()
        net.discriminator.train()
        net.pre_projection.train()
        stats = []
        n_fake_total = 0
        n_norm_x_total = 0
        n_norm_nh_total = 0

        for step in range(steps_per_epoch):
            if len(order) < batch_pairs:
                order.extend(torch.randperm(len(lens), generator=g).tolist())
            b, order = order[:batch_pairs], order[batch_pairs:]
            j = torch.cat([pos[i] for i in b])
            sizes = lens[b]
            groups = torch.repeat_interleave(torch.arange(batch_pairs), sizes)
            l = sizes[groups].to(dev)
            j_d = j.to(dev)

            xx = x[j_d]
            z = d_direct[j_d]

            h_mask = is_high_patch[j_d]
            nh_idx = patch_to_nh[j_d[h_mask]]
            assert (nh_idx >= 0).all()
            nn_h = n_high[nh_idx]

            n_p = len(j_d)
            n_h = len(nh_idx)
            xp_idx = x_pool.draw(n_p)
            hnp_idx = hn_pool.draw(n_h)

            x_img_i, x_pat_i = xp_idx // 1296, xp_idx % 1296
            assert (x_img_i >= 0).all() and (x_img_i < n_x).all()
            x0 = torch.from_numpy(np.array(feats[x_img_i, x_pat_i], copy=True)).to(dev, non_blocking=True)

            if n_h > 0:
                hn_img_i, hn_pat_i = n_x + (hnp_idx // 1296), hnp_idx % 1296
                assert (hn_img_i >= n_x).all() and (hn_img_i < n_x + n_hn).all()
                n0_h = torch.from_numpy(np.array(feats[hn_img_i, hn_pat_i], copy=True)).to(dev, non_blocking=True)
            else:
                n0_h = torch.empty((0, 1536), dtype=torch.float32, device=dev)

            # Exact ef_cycle concatenated BN batch composition: [xx, x0, nn_h, n0_h, z]
            inp = torch.cat([xx, x0, nn_h, n0_h, z], dim=0)

            net.dsc_opt.zero_grad()
            net.proj_opt.zero_grad()
            out_s = score(inp)
            sx = out_s[:n_p]
            sx0 = out_s[n_p : 2 * n_p]
            sn_h = out_s[2 * n_p : 2 * n_p + n_h]
            sn0_h = out_s[2 * n_p + n_h : 2 * n_p + 2 * n_h]
            sz = out_s[2 * n_p + 2 * n_h :]

            # Exact F2_GD loss
            norm_fn = lambda s: F.relu(s + 0.5)
            fake = F.huber_loss(sz, 0.5 + target_d[j_d], delta=0.25, reduction="none") / 0.25

            real = (norm_fn(sx) + norm_fn(sx0)) / 2.0
            if n_h > 0:
                real_h = (norm_fn(sx[h_mask]) + norm_fn(sx0[h_mask]) + norm_fn(sn_h) + norm_fn(sn0_h)) / 4.0
                real = real.clone()
                real[h_mask] = real_h

            w = 1.0 / (float(batch_pairs) * l.float())
            loss = (w * (real + fake)).sum()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at cls={cls} ep={ep} step={step}")
            loss.backward()
            net.proj_opt.step()
            net.dsc_opt.step()

            n_fake_total += n_p
            n_norm_x_total += 2 * n_p
            n_norm_nh_total += 2 * n_h
            stats.append(torch.stack([loss.detach(), real.detach().mean(), fake.detach().mean()]))

        net.discriminator.eval()
        net.pre_projection.eval()
        row = {
            "cls": cls,
            "arm": "F2_GD",
            "epoch": ep,
            "seconds": round(time.monotonic() - start, 3),
            "loss": [round(float(v), 6) for v in torch.stack(stats).mean(0).tolist()],
            "batch_pairs": batch_pairs,
            "n_fake": n_fake_total,
            "n_norm_x": n_norm_x_total,
            "n_norm_high_n": n_norm_nh_total,
            "n_norm_low_n": 0,
            "init_sha": init_sha,
            "cache_sha": cache_sha,
            "x_pool": x_pool.stats(),
            "hn_pool": hn_pool.stats(),
        }
        if ep >= save_from:
            torch.save([net.pre_projection.state_dict(), net.discriminator.state_dict()], ckpt_dir / f"{ep}.pt")
        with open(log_path, "a") as f:
            print(json.dumps(row, allow_nan=False), file=f)
        if ep in (1, 10, 20, 30, 40) or ep == epochs:
            print(
                f"TRAIN cls={cls} ep={ep:02d}/{epochs} sec={row['seconds']:.2f} "
                f"loss={row['loss'][0]:.4f} real={row['loss'][1]:.4f} fake={row['loss'][2]:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps", type=int, default=320)
    ap.add_argument("--save-from", type=int, default=21)
    args = ap.parse_args()
    train_f2_gd(args.cls, Path(args.out), epochs=args.epochs, steps_per_epoch=args.steps, save_from=args.save_from)
