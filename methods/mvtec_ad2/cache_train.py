"""NIGHT_CACHE: exact, opt-in (env NIGHT_CACHE=1, default off) speed cache for the TRAINING loop of frozen-backbone SRS runs.

Two things are reused, nothing else changes (no evaluation, no loader, no random draw, no test data):
  1. o = self._embed(img, evaluation=False)[0] (FP32, backbone space) per image, only for full batches of 4.
     A hit needs the same image path AND torch.equal(stored image tensor, current image tensor).
  2. nd, ni of the FIRST synth._nn(o, ids, bank, bank_img) in srs_probes, keyed by the same paths.
     synth._nn works in chunks of 1024 rows. Rows that sit in the final partial chunk (len % 1024) were computed with another
     matmul shape, so they are never stored (an image touching that tail is skipped until it is seen at another
     position) and, on a hit, the tail rows are recomputed with the original _nn. The second _nn(z, ...) is never cached.

Safety: the first NVERIFY hits of reshuffled batches (batch differs from the one the entry was stored in) are recomputed fresh and
compared with torch.equal (features and nn separately); any difference disables the whole cache and logs it.
Timing (CUDA-synced) is taken only on those verification batches: real original path vs cached path.
Memory: at most CAP_BYTES per process, stored lazily, stops when the GPU has too little free memory.
"""
import os
import time

import torch

CAP_BYTES = 3300 * 2**20  # per process
HEADROOM = 1024 * 2**20   # GPU memory that must stay free after a store
BATCH = 4                 # only full batches of 4 go through the cache
CHUNK = 1024              # row chunk of synth._nn
NVERIFY = 8
MAX_DIFF = 8              # same path with a different image tensor (augmentation) this often -> give up


def _timed(fn, dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t = time.perf_counter()
    r = fn()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return r, (time.perf_counter() - t) * 1e3


class _E:
    __slots__ = ("img", "o", "sig", "nd", "ni", "qimg", "bank", "nn_sig")

    def __init__(self, img, o, sig):
        self.img, self.o, self.sig = img, o, sig
        self.nd = self.ni = self.qimg = self.bank = self.nn_sig = None


class Cache:
    def __init__(self):
        self.on, self.full, self.used = True, False, 0
        self.e, self.paths, self.shapes = {}, None, None  # path -> _E ; paths of the current batch ; patch_shapes
        self.nn_ctx, self.nn_calls = False, 0
        self.n = dict(f_hit=0, f_miss=0, f_bypass=0, n_hit=0, n_miss=0, n_bypass=0, diff=0, fver=0, nver=0)
        self.t = dict(f_fresh=[], f_cached=[], n_fresh=[], n_cached=[])
        self.restore = None

    def disable(self, why):
        print(f"[NIGHT_CACHE] DISABLED, original path from now on: {why}", flush=True)
        self.on = False
        self.e.clear()
        self.used = 0

    def store(self, p, img, o, sig):
        need = (img.numel() + o.numel()) * 4
        if not self.full:
            if self.used + need > CAP_BYTES:
                self.full = "cap"
            elif o.is_cuda and torch.cuda.mem_get_info(o.device)[0] < need + HEADROOM:
                self.full = "GPU memory"
            if self.full:
                print(f"[NIGHT_CACHE] full ({self.full}): {len(self.e)} images, {self.used / 2**20:.0f} MiB; the rest uses the original path", flush=True)
        if self.full:
            return
        self.e[p] = _E(img.detach().clone(), o.detach().clone(), sig)
        self.used += need

    def report(self, tag=""):
        m = lambda v: f"{sum(v) / len(v):.2f}" if v else "n/a"
        t = self.t
        print(f"[NIGHT_CACHE]{tag} on={self.on} images={len(self.e)} {self.used / 2**20:.0f}/{CAP_BYTES // 2**20} MiB {self.n} | ms per batch original vs cached: "
              f"embed {m(t['f_fresh'])} vs {m(t['f_cached'])} (n={len(t['f_fresh'])}), nn {m(t['n_fresh'])} vs {m(t['n_cached'])} (n={len(t['n_fresh'])})", flush=True)


class _Paths:
    """Wraps the training loader only to expose the image paths of the current batch; the batches are untouched."""

    def __init__(self, loader, c):
        self.loader, self.c = loader, c

    def __len__(self):
        return len(self.loader)

    def __getattr__(self, k):
        return getattr(self.loader, k)

    def __iter__(self):
        try:
            for item in self.loader:
                self.c.paths = list(item["image_path"]) if isinstance(item, dict) and "image_path" in item else None
                yield item
        finally:
            self.c.paths = None


def install(sn, synth):
    """sn: the simplenet module, synth: the synth module. Returns the Cache (None when NIGHT_CACHE != 1)."""
    if os.environ.get("NIGHT_CACHE") != "1":
        return None
    if getattr(sn, "_night_cache", None) is not None:
        return sn._night_cache
    c, SN = Cache(), sn.SimpleNet
    orig_embed, orig_td, orig_nn, orig_probes = SN._embed, SN._train_discriminator, synth._nn, synth.srs_probes

    def embed(self, images, detach=True, provide_patch_shapes=False, evaluation=False):
        paths, hw = c.paths, getattr(self, "hw2", None) or {}
        if not (c.on and paths is not None and not evaluation and not self.train_backbone and not hw.get("dual_scale_gd")
                and len(images) == BATCH == len(paths)):
            c.n["f_bypass"] += 1
            return orig_embed(self, images, detach, provide_patch_shapes, evaluation)
        sig, dev = tuple(paths), images.device
        ents = [c.e.get(p) for p in paths]
        same = [e is not None and torch.equal(e.img, images[k]) for k, e in enumerate(ents)]
        c.n["diff"] += sum(e is not None and not s for e, s in zip(ents, same))
        if c.n["diff"] > MAX_DIFF:
            c.disable("same path but different image tensor (random augmentation?)")
            return orig_embed(self, images, detach, provide_patch_shapes, evaluation)
        if c.shapes is not None and all(same):
            cat = lambda: torch.cat([e.o for e in ents])
            if not (c.n["fver"] < NVERIFY and any(e.sig != sig for e in ents)):
                c.n["f_hit"] += 1
                return cat(), [list(s) for s in c.shapes]
            o, tc = _timed(cat, dev)
            (fo, fs), tf = _timed(lambda: orig_embed(self, images, detach, provide_patch_shapes, evaluation), dev)
            c.n["fver"] += 1
            c.t["f_cached"].append(tc)
            c.t["f_fresh"].append(tf)
            if not (torch.equal(o, fo) and [list(s) for s in fs] == c.shapes):
                c.disable(f"cached features differ from fresh in reshuffled batch {sig}")
                return fo, fs
            c.n["f_hit"] += 1
            if c.n["fver"] == NVERIFY:
                c.report(" features verified:")
            return fo, fs
        c.n["f_miss"] += 1
        o, shapes = orig_embed(self, images, detach, provide_patch_shapes, evaluation)
        cur = [list(s) for s in shapes]
        if o.requires_grad or o.dtype != torch.float32 or o.shape[0] % BATCH or (c.shapes is not None and c.shapes != cur):
            c.disable("features carry a graph / are not FP32 / change shape")
            return o, shapes
        c.shapes = cur
        P = o.shape[0] // BATCH
        for k, p in enumerate(paths):
            if p not in c.e:
                c.store(p, images[k], o[k * P:(k + 1) * P], sig)
        return o, shapes

    def nn(q, qimg, bank, bank_img, chunk=1024):
        c.nn_calls += 1
        paths = c.paths
        if not (c.on and c.nn_ctx and c.nn_calls == 1 and chunk == CHUNK and q.dtype == torch.float32
                and paths is not None and len(paths) == BATCH and len(q) % BATCH == 0):
            if c.nn_ctx and c.nn_calls == 1:
                c.n["n_bypass"] += 1
            return orig_nn(q, qimg, bank, bank_img, chunk)
        P, sig, dev = len(q) // BATCH, tuple(paths), q.device
        S = [slice(k * P, (k + 1) * P) for k in range(BATCH)]
        nfull = len(q) // CHUNK * CHUNK  # rows [nfull, len(q)) form the final partial chunk
        ents = [c.e.get(p) for p in paths]
        fit = [e is not None and torch.equal(e.o, q[s]) for e, s in zip(ents, S)]  # the stored nn belongs to exactly this o
        if all(fit) and all(e.nd is not None and e.bank is bank and torch.equal(e.qimg, qimg[s]) for e, s in zip(ents, S)):
            def cached():
                nd, ni = torch.cat([e.nd for e in ents]), torch.cat([e.ni for e in ents])
                if nfull < len(q):  # other chunk shape: recompute exactly as the original does
                    nd[nfull:], ni[nfull:] = orig_nn(q[nfull:], qimg[nfull:], bank, bank_img, chunk)
                return nd, ni
            if not (c.n["nver"] < NVERIFY and any(e.nn_sig != sig for e in ents)):
                c.n["n_hit"] += 1
                return cached()
            (nd, ni), tc = _timed(cached, dev)
            (fd, fi), tf = _timed(lambda: orig_nn(q, qimg, bank, bank_img, chunk), dev)
            c.n["nver"] += 1
            c.t["n_cached"].append(tc)
            c.t["n_fresh"].append(tf)
            if not (torch.equal(nd, fd) and torch.equal(ni, fi)):
                c.disable(f"cached nn differs from fresh in reshuffled batch {sig}")
                return fd, fi
            c.n["n_hit"] += 1
            if c.n["nver"] == NVERIFY:
                c.report(" nn verified:")
            return fd, fi
        c.n["n_miss"] += 1
        nd, ni = orig_nn(q, qimg, bank, bank_img, chunk)
        for e, s, ok in zip(ents, S, fit):
            if ok and s.stop <= nfull and (e.nd is None or e.bank is not bank):  # skip an image that touches the partial chunk
                e.nd, e.ni, e.qimg, e.bank, e.nn_sig = nd[s].clone(), ni[s].clone(), qimg[s].clone(), bank, sig
                c.used += e.nd.numel() * 4 + (e.ni.numel() + e.qimg.numel()) * 8
        return nd, ni

    def probes(model, o, ids, true_feats=None):
        c.nn_ctx, c.nn_calls = not (getattr(model, "hw2", None) or {}).get("dual_scale_gd"), 0
        try:
            return orig_probes(model, o, ids, true_feats)
        finally:
            c.nn_ctx = False

    def td(self, input_data):
        try:
            return orig_td(self, _Paths(input_data, c))
        finally:
            c.report(" end of _train_discriminator:")

    SN._embed, SN._train_discriminator, synth._nn, synth.srs_probes = embed, td, nn, probes

    def restore():
        SN._embed, SN._train_discriminator, synth._nn, synth.srs_probes = orig_embed, orig_td, orig_nn, orig_probes
        del sn._night_cache

    c.restore, sn._night_cache = restore, c
    print(f"[NIGHT_CACHE] on: cap {CAP_BYTES // 2**20} MiB, batch {BATCH}, verify first {NVERIFY} reshuffled hits", flush=True)
    return c
