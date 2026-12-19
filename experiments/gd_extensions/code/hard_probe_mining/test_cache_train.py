"""Tiny standalone synthetic CPU test of cache_train:  python test_cache_train.py
This module plays both `simplenet` (SimpleNet._embed / _train_discriminator) and `synth` (_nn / srs_probes)."""
import os
import sys

import torch

os.environ["NIGHT_CACHE"] = "1"
import cache_train

THIS = sys.modules[__name__]
P, D, M, NIMG = 300, 16, 200, 12  # 4 * 300 = 1200 rows = one full 1024 chunk + a 176-row tail; image 3 of a batch touches it
torch.manual_seed(0)
WM = torch.randn(3 * 8 * 8, P * D)
IMGS = torch.randn(NIMG, 3, 8, 8)
BANK, BANK_IMG = torch.randn(M, D), torch.arange(M) % NIMG
POS_DEP = False  # True: the "backbone" output depends on the position in the batch -> the check must catch it


def _nn(q, qimg, bank, bank_img, chunk=1024):  # same as synth._nn
    b2 = (bank ** 2).sum(1)
    dist, idx = [], []
    for s in range(0, len(q), chunk):
        x = q[s:s + chunk]
        d = (x ** 2).sum(1, keepdim=True) + b2[None] - 2 * x @ bank.T
        d.masked_fill_(qimg[s:s + chunk, None] == bank_img[None], float("inf"))
        m, i = d.min(1)
        dist.append(m.clamp_min(0).sqrt())
        idx.append(i)
    return torch.cat(dist), torch.cat(idx)


def srs_probes(model, o, ids, true_feats=None):
    o = o.detach().float()
    nd, ni = _nn(o, ids, BANK, BANK_IMG)
    dz, zi = _nn(o + 0.1 * nd[:, None], ids, BANK, BANK_IMG)  # second _nn: never cached
    return nd, ni, dz, zi


class SimpleNet:
    train_backbone = False
    hw2 = {}

    def _embed(self, images, detach=True, provide_patch_shapes=False, evaluation=False):
        # per-image gemv: bitwise independent of the position, unless POS_DEP
        o = torch.cat([(im.flatten() @ WM).reshape(P, D) + (k * 1e-6 if POS_DEP else 0.0) for k, im in enumerate(images)])
        return o, [[36, 36]]

    def _train_discriminator(self, loader):
        out = []
        for item in loader:
            o = self._embed(item["image"], evaluation=False)[0]
            ids = torch.tensor([int(p[1:]) for p in item["image_path"]]).repeat_interleave(P)
            out.append((o,) + srs_probes(self, o, ids))
        return out


def epochs(aug):
    g, res = torch.Generator().manual_seed(1), []
    for e in range(6):  # an image at batch position 3 only gets its nn stored once it is seen at another position
        order, imgs = torch.randperm(NIMG, generator=g).tolist(), IMGS * (1.01 if aug and e >= 2 else 1.0)
        bs = [order[i:i + 4] for i in range(0, NIMG, 4)] + [[0, 1]]  # + a small batch: must bypass
        res.append([dict(image=imgs[b], image_path=[f"p{i}" for i in b]) for b in bs])
    return res


def run(aug=False):
    m = SimpleNet()
    return [m._train_discriminator(loader) for loader in epochs(aug)]


def same(a, b):
    return all(torch.equal(x, y) for ea, eb in zip(a, b) for ba, bb in zip(ea, eb) for x, y in zip(ba, bb))


if __name__ == "__main__":
    ref = run()  # original code
    c = cache_train.install(THIS, THIS)
    out = run()
    assert same(ref, out), "cached outputs differ"
    assert c.on and c.n["f_hit"] > 0 and c.n["n_hit"] > 0 and c.n["f_bypass"] > 0 and c.n["fver"] == 8 and c.n["nver"] > 0, c.n
    print("1 ok: exact, hits", c.n)
    c.restore()

    POS_DEP = True
    ref = run()
    c = cache_train.install(THIS, THIS)
    out = run()
    assert same(ref, out) and not c.on, (c.on, c.n)
    print("2 ok: position-dependent features detected, cache disabled, outputs exact")
    c.restore()

    POS_DEP = False
    ref = run(aug=True)
    c = cache_train.install(THIS, THIS)
    out = run(aug=True)
    assert same(ref, out) and not c.on, (c.on, c.n)
    print("3 ok: changed images detected, cache disabled, outputs exact")
    c.restore()
