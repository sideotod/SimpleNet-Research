import hashlib
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from build_bank import ALPHAS, DEV, make_model


def train(arm: str):
    assert arm in ("A_BCE", "B_GD")
    root = Path.home() / "Projects/SimpleNet_NeonAuto_1215/train"
    arm_dir = root / arm
    arm_dir.mkdir(parents=True, exist_ok=False)

    net = make_model()
    init_hash = hashlib.sha256()
    for p in list(net.pre_projection.parameters()) + list(net.discriminator.parameters()):
        init_hash.update(p.detach().cpu().numpy().tobytes())
    init_sha = init_hash.hexdigest()

    obj = torch.load(root / "bank.pt", map_location="cpu", weights_only=True)
    assert obj["low_N_in_bank"] == 0
    lens = torch.tensor(obj.pop("lens"))
    assert len(lens) == 200 and max(lens) <= 128
    pos = torch.arange(int(lens.sum())).split(lens.tolist())

    x = obj["x"].to(DEV)
    delta = obj["delta"].to(DEV)
    n_high = obj["n_high"].to(DEV)
    patch_to_nh = obj["patch_to_nh"].to(DEV)
    is_high_patch = obj["is_high_patch"].to(DEV)
    high_pair_map = obj["high_pair_map"].to(DEV)
    far_x = obj["far_x"].to(DEV)
    far_n_high = obj["far_n_high"].to(DEV)
    targets = obj["targets"].to(DEV)
    held_x = obj["held_x"].to(DEV)
    del obj

    g = torch.Generator().manual_seed(0)
    order = []
    hashes = hashlib.sha256()
    sampling = hashlib.sha256()
    vals = torch.tensor(ALPHAS, device=DEV)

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
            levels = torch.randint(len(vals), (16,), generator=g)[groups]
            inds = torch.randint(128, (len(j),), generator=g)
            pick = torch.stack([j, torch.tensor(b)[groups], levels, inds, sizes[groups]])
            sampling.update(pick.numpy().tobytes())

            j_d, bi, k, r, l = pick.to(DEV).unbind()
            a = vals[k, None]
            xx = x[j_d]
            x0 = far_x[bi, r]
            # Exact hypothesis: F(X) + alpha * (F(D) - F(N)), region-shared alpha
            z = xx + a * delta[j_d]

            # High-only N normal patches (Low N is strictly absent!)
            h_mask = is_high_patch[j_d]
            nh_idx = patch_to_nh[j_d[h_mask]]
            hp_idx = high_pair_map[bi[h_mask]]
            assert (nh_idx >= 0).all() and (hp_idx >= 0).all()
            nn_h = n_high[nh_idx]
            n0_h = far_n_high[hp_idx, r[h_mask]]

            # Single concatenated forward pass -> identical BN batch composition for A and B
            inp = torch.cat([xx, x0, nn_h, n0_h, z], dim=0)
            hashes.update(inp.cpu().numpy().tobytes())

            net.dsc_opt.zero_grad()
            net.proj_opt.zero_grad()
            out_s = score(inp)
            n_p = len(j_d)
            n_h = len(nh_idx)
            sx = out_s[:n_p]
            sx0 = out_s[n_p : 2 * n_p]
            sn_h = out_s[2 * n_p : 2 * n_p + n_h]
            sn0_h = out_s[2 * n_p + n_h : 2 * n_p + 2 * n_h]
            sz = out_s[2 * n_p + 2 * n_h :]

            if arm == "A_BCE":
                norm_fn = lambda s: F.softplus(s)
                fake = F.softplus(-sz)
            else:
                norm_fn = lambda s: F.relu(s + 0.5)
                fake = F.huber_loss(sz, 0.5 + targets[k, j_d], delta=0.25, reduction="none") / 0.25

            # Pair-level balanced normal loss: Low uses X only (/2), High uses X + High N (/4)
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
                "trace": hashes.hexdigest(),
                "draws": sampling.hexdigest(),
                "held_x_fp": round(float((hx > 0).float().mean()), 4),
            }
        if ep >= 21:
            with open(arm_dir / f"{ep}.pt", "xb") as f:
                torch.save([net.pre_projection.state_dict(), net.discriminator.state_dict()], f)
        with open(arm_dir / "training.jsonl", "a") as f:
            print(json.dumps(row, allow_nan=False), file=f)
        print(f"{arm} ep={ep:02d}/40 sec={row['seconds']:.2f} loss={row['loss'][0]:.4f} trace={row['trace'][:10]} draws={row['draws'][:10]}", flush=True)


if __name__ == "__main__":
    train(sys.argv[1])
