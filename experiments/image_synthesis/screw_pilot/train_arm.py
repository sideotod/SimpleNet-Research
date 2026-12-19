import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path.home() / "Projects/SimpleNet_NeonAuto_1215/cd_direct"))
from build_bank import ALPHAS, DEV, make_model


class WithoutReplacementCyclicPool:
    """Deterministic seed-0 without-replacement cyclic pool persisting across epochs."""

    def __init__(self, size: int, seed: int = 0):
        self.size = int(size)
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


def verify_cache_parity(cd_bank: dict, ef_meta: dict, feats: np.ndarray, kept: list[dict]):
    """Verify exact ordering & zero-diff parity between ef_full cache and cd_direct/bank.pt."""
    assert ef_meta["n_x"] == 290 and ef_meta["n_hn"] == 75 and ef_meta["n_d"] == 200
    assert ef_meta["n_total"] == 565 and ef_meta["low_N_in_cache"] == 0
    assert feats.shape == (565, 1296, 1536)

    d_slots = ef_meta["d_slots"]
    d_to_xslot = ef_meta["d_to_xslot"]
    d_to_hnslot = ef_meta["d_to_hnslot"]
    assert all(0 <= s < 290 for s in d_to_xslot)
    assert all(s == -1 or (290 <= s < 365) for s in d_to_hnslot)
    assert all(365 <= s < 565 for s in d_slots)

    cursor = 0
    nh_cursor = 0
    for d_idx, r in enumerate(kept):
        idx = r["mask"]["idx"]
        k_len = len(idx)
        assert float(np.abs(feats[d_slots[d_idx], idx] - cd_bank["d"][cursor : cursor + k_len].numpy()).max()) == 0.0
        assert float(np.abs(feats[d_to_xslot[d_idx], idx] - cd_bank["x"][cursor : cursor + k_len].numpy()).max()) == 0.0
        if d_to_hnslot[d_idx] >= 0:
            assert float(np.abs(feats[d_to_hnslot[d_idx], idx] - cd_bank["n_high"][nh_cursor : nh_cursor + k_len].numpy()).max()) == 0.0
            nh_cursor += k_len
        cursor += k_len
    assert cursor == 964 and nh_cursor == 274


def train(arm: str):
    assert arm in ("E2_BCE", "F2_GD")
    base = Path.home() / "Projects/SimpleNet_NeonAuto_1215"
    root = base / "ef_cycle"
    arm_dir = root / arm
    arm_dir.mkdir(parents=True, exist_ok=False)

    net = make_model()
    init_hash = hashlib.sha256()
    for p in list(net.pre_projection.parameters()) + list(net.discriminator.parameters()):
        init_hash.update(p.detach().cpu().numpy().tobytes())
    init_sha = init_hash.hexdigest()

    # Reuse cd_direct/bank.pt (read-only) and ef_full shared mmap cache (read-only)
    obj = torch.load(base / "cd_direct/bank.pt", map_location="cpu", weights_only=True)
    assert obj["low_N_in_bank"] == 0
    ef_meta = torch.load(base / "ef_full/meta.pt", map_location="cpu", weights_only=True)
    kept = json.loads((base / "kept.json").read_text())
    feats = np.load(base / "ef_full/features_565.npy", mmap_mode="r")

    verify_cache_parity(obj, ef_meta, feats, kept)
    cache_sha = ef_meta["cache_sha256"]

    lens = torch.tensor(obj.pop("lens"))
    assert len(lens) == 200 and max(lens) <= 128
    pos = torch.arange(int(lens.sum())).split(lens.tolist())

    x = obj["x"].to(DEV)
    d_direct = obj["d"].to(DEV)
    n_high = obj["n_high"].to(DEV)
    patch_to_nh = obj["patch_to_nh"].to(DEV)
    is_high_patch = obj["is_high_patch"].to(DEV)
    target_d = obj["target_d"].to(DEV)
    held_x = obj["held_x"].to(DEV)
    del obj

    # Separate cyclic pools: X (290*1296 = 375,840) and High N (75*1296 = 97,200); D & Low N strictly excluded
    x_pool = WithoutReplacementCyclicPool(290 * 1296, seed=0)
    hn_pool = WithoutReplacementCyclicPool(75 * 1296, seed=0)

    g = torch.Generator().manual_seed(0)
    order = []
    hashes = hashlib.sha256()
    sampling = hashlib.sha256()
    pool_hash = hashlib.sha256()
    n_alphas = len(ALPHAS)

    def score(a):
        return -net.discriminator(net.pre_projection(a)).flatten()

    for ep in range(1, 41):
        start = time.monotonic()
        net.discriminator.train()
        net.pre_projection.train()
        stats = []
        n_fake_total = 0
        n_norm_x_total = 0
        n_norm_nh_total = 0

        for step in range(320):
            if len(order) < 16:
                order.extend(torch.randperm(len(lens), generator=g).tolist())
            b, order = order[:16], order[16:]
            j = torch.cat([pos[i] for i in b])
            sizes = lens[b]
            groups = torch.repeat_interleave(torch.arange(16), sizes)
            # Keep unused levels and inds(r) draws ONLY to preserve identical RNG & draws hash as A/B/C/D
            levels = torch.randint(n_alphas, (16,), generator=g)[groups]
            inds = torch.randint(128, (len(j),), generator=g)
            pick = torch.stack([j, torch.tensor(b)[groups], levels, inds, sizes[groups]])
            sampling.update(pick.numpy().tobytes())

            j_d, _bi, _unused_k, _unused_r, l = pick.to(DEV).unbind()
            xx = x[j_d]
            z = d_direct[j_d]

            h_mask = is_high_patch[j_d]
            nh_idx = patch_to_nh[j_d[h_mask]]
            assert (nh_idx >= 0).all()
            nn_h = n_high[nh_idx]

            # Replace ONLY x0 (from 290*1296 X pool) and n0_h (from 75*1296 High N pool)
            n_p = len(j_d)
            n_h = len(nh_idx)
            xp_idx = x_pool.draw(n_p)
            hnp_idx = hn_pool.draw(n_h)
            pool_hash.update(xp_idx.tobytes())
            pool_hash.update(hnp_idx.tobytes())

            x_img_i, x_pat_i = xp_idx // 1296, xp_idx % 1296
            assert (x_img_i >= 0).all() and (x_img_i < 290).all()
            x0_np = np.array(feats[x_img_i, x_pat_i], copy=True)
            x0 = torch.from_numpy(x0_np).to(DEV, non_blocking=True)

            if n_h > 0:
                hn_img_i, hn_pat_i = 290 + (hnp_idx // 1296), hnp_idx % 1296
                assert (hn_img_i >= 290).all() and (hn_img_i < 365).all()
                n0_np = np.array(feats[hn_img_i, hn_pat_i], copy=True)
                n0_h = torch.from_numpy(n0_np).to(DEV, non_blocking=True)
            else:
                n0_h = torch.empty((0, 1536), dtype=torch.float32, device=DEV)

            # Exact same concatenated BN batch composition as C/D: [xx, x0, nn_h, n0_h, z]
            inp = torch.cat([xx, x0, nn_h, n0_h, z], dim=0)
            hashes.update(inp.cpu().numpy().tobytes())

            net.dsc_opt.zero_grad()
            net.proj_opt.zero_grad()
            out_s = score(inp)
            sx = out_s[:n_p]
            sx0 = out_s[n_p : 2 * n_p]
            sn_h = out_s[2 * n_p : 2 * n_p + n_h]
            sn0_h = out_s[2 * n_p + n_h : 2 * n_p + 2 * n_h]
            sz = out_s[2 * n_p + 2 * n_h :]

            if arm == "E2_BCE":
                norm_fn = lambda s: F.softplus(s)
                fake = F.softplus(-sz)
            else:
                norm_fn = lambda s: F.relu(s + 0.5)
                fake = F.huber_loss(sz, 0.5 + target_d[j_d], delta=0.25, reduction="none") / 0.25

            real = (norm_fn(sx) + norm_fn(sx0)) / 2.0
            if n_h > 0:
                real_h = (norm_fn(sx[h_mask]) + norm_fn(sx0[h_mask]) + norm_fn(sn_h) + norm_fn(sn0_h)) / 4.0
                real = real.clone()
                real[h_mask] = real_h

            w = 1.0 / (16.0 * l.float())
            loss = (w * (real + fake)).sum()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at ep={ep} step={step}")
            loss.backward()
            net.proj_opt.step()
            net.dsc_opt.step()

            n_fake_total += n_p
            n_norm_x_total += 2 * n_p
            n_norm_nh_total += 2 * n_h
            stats.append(torch.stack([loss.detach(), real.detach().mean(), fake.detach().mean()]))

        net.discriminator.eval()
        net.pre_projection.eval()
        with torch.no_grad():
            hx = score(held_x)
            assert torch.isfinite(hx).all()
            row = {
                "arm": arm,
                "epoch": ep,
                "seconds": round(time.monotonic() - start, 3),
                "loss": [round(float(v), 6) for v in torch.stack(stats).mean(0).tolist()],
                "n_fake": n_fake_total,
                "n_norm_x": n_norm_x_total,
                "n_norm_high_n": n_norm_nh_total,
                "n_norm_low_n": 0,
                "init_sha": init_sha,
                "cache_sha": cache_sha,
                "trace": hashes.hexdigest(),
                "draws": sampling.hexdigest(),
                "pool_hash": pool_hash.hexdigest(),
                "x_pool": x_pool.stats(),
                "hn_pool": hn_pool.stats(),
                "held_x_fp": round(float((hx > 0).float().mean()), 4),
            }
        if ep >= 21:
            with open(arm_dir / f"{ep}.pt", "xb") as f:
                torch.save([net.pre_projection.state_dict(), net.discriminator.state_dict()], f)
        with open(arm_dir / "training.jsonl", "a") as f:
            print(json.dumps(row, allow_nan=False), file=f)
        print(
            f"{arm} ep={ep:02d}/40 sec={row['seconds']:.2f} loss={row['loss'][0]:.4f} trace={row['trace'][:10]} draws={row['draws'][:10]} phash={row['pool_hash'][:10]}",
            flush=True,
        )


if __name__ == "__main__":
    train(sys.argv[1])
