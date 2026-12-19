"""[HW2] Ablation options for the intermediate report.

- BCE discriminator loss instead of the truncated L1 loss
- GAS: gradient-ascent anomaly synthesis, adapted from GLASS
  (Chen et al., ECCV 2024, https://github.com/cqylunlun/GLASS, glass.py)
- per-iteration training statistics (margin violations, gradients, Adam state)

With the default options nothing here changes the baseline training: neither GAS
nor the statistics draw random numbers, so every variant sees the same noise.
"""
import torch
import torch.nn.functional as F

DEFAULTS = dict(
    synth="gauss",      # gauss | gas
    dsc_loss="l1",      # l1 | bce
    gas_steps=20,       # GLASS code: step=20
    gas_eta=0.001,      # GLASS code: hard-coded 0.001 on the L2-normalised gradient
    gas_r1=0.5,         # truncated projection to [r1, 2*r1]; GLASS code uses r=0.5 (paper: r1=1)
    weight_decay=None,  # None keeps 1e-5
    train_stats=False,
    srs_dir="residual",  # [E1c] residual | random (same norms, random direction)
    srs_iso_frac=None,  # [E1] None -> 0.2; 0 -> pure SRS (0.5/0.5)
)


def setup(model, **options):
    model.hw2 = dict(DEFAULTS, **options)
    model._stats = []
    model._gas_cos = None
    wd = model.hw2["weight_decay"]
    if wd is not None:
        for opt in (model.proj_opt, model.dsc_opt):
            for group in opt.param_groups:
                group["weight_decay"] = wd


def gas(model, true_feats, noise, matched=False):
    """Move Gaussian anomalies along the gradient that makes them harder to detect.

    The discriminator outputs a positive value for normal features, so the
    "anomaly" logit is -D(x). Ascending BCE(-D(x), 1) pushes x towards what the
    discriminator currently calls normal. Every 5 steps the displacement from the
    source feature is clipped to the shell [r1, 2*r1].
    """
    cfg = model.hw2
    base = true_feats.detach()
    g = base + noise
    r1, r2 = cfg["gas_r1"], 2 * cfg["gas_r1"]
    disc = model.discriminator
    was_training = disc.training
    disc.eval()  # the ascent passes must not touch BatchNorm running statistics
    for step in range(cfg["gas_steps"]):
        g = g.detach().requires_grad_(True)
        logits = -disc(g)
        loss = F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits))
        grad, = torch.autograd.grad(loss, g)
        with torch.no_grad():
            g = g + cfg["gas_eta"] * grad / (grad.norm(dim=1, keepdim=True) + 1e-10)
            if (step + 1) % 5 == 0:
                h = g - base
                n = h.norm(dim=1, keepdim=True)
                g = base + h * (n.clamp(r1, r2) / (n + 1e-10))
    disc.train(was_training)
    delta = (g - base).detach()
    # 1.0 means GAS did not change the direction of the Gaussian noise at all
    model._gas_cos = F.cosine_similarity(delta, noise, dim=1).mean().item()
    if matched:
        # Keep each GAS radius but use the direction of the original Gaussian.
        noise_norm = noise.norm(dim=1, keepdim=True).clamp_min(1e-10)
        delta = noise * (delta.norm(dim=1, keepdim=True) / noise_norm)
    return true_feats + delta  # gradient reaches the adapter through true_feats


def bce_loss(true_scores, fake_scores):
    return (F.binary_cross_entropy_with_logits(true_scores, torch.ones_like(true_scores))
            + F.binary_cross_entropy_with_logits(fake_scores, torch.zeros_like(fake_scores)))


def _params(model):
    return {"adapter": list(model.pre_projection.parameters()),
            "dsc": list(model.discriminator.parameters())}


def before_step(model):
    return {k: [p.detach().clone() for p in v] for k, v in _params(model).items()}


def _norm(tensors):
    return torch.sqrt(sum((t.detach() ** 2).sum() for t in tensors)).item()


def after_step(model, snapshot, true_loss, fake_loss, true_feats, fake_feats):
    """true_loss / fake_loss are the hinge terms, logged for BCE runs too."""
    stats = {
        # share of patches that violate the margin (only these give an L1 gradient)
        "active_true": (true_loss.detach() > 0).float().mean().item(),
        "active_fake": (fake_loss.detach() > 0).float().mean().item(),
        "fake_norm": (fake_feats - true_feats).detach().norm(dim=1).mean().item(),
    }
    optimizers = {"adapter": model.proj_opt, "dsc": model.dsc_opt}
    for name, params in _params(model).items():
        # p.grad is the task gradient; Adam adds weight decay internally
        stats["grad_norm_" + name] = _norm([p.grad for p in params if p.grad is not None])
        stats["update_norm_" + name] = _norm([p - q for p, q in zip(params, snapshot[name])])
        state = optimizers[name].state
        v = [state[p]["exp_avg_sq"].sqrt().mean() for p in params if p in state]
        stats["adam_sqrt_v_" + name] = torch.stack(v).mean().item() if v else 0.0
    if model._gas_cos is not None:
        stats["gas_cos"] = model._gas_cos
    stats.update(getattr(model, "_srs_stats", {}))  # [E1]
    model._stats.append(stats)
    for key, value in stats.items():
        model.logger.logger.add_scalar("hw2/" + key, value, model.logger.g_iter)


def epoch_stats(model):
    """Mean of the iteration statistics since the last call (one meta epoch)."""
    stats = getattr(model, "_stats", None)
    if not stats:
        return None
    out = {k: sum(s[k] for s in stats) / len(stats) for k in stats[0]}
    model._stats = []
    return out


# ---------------------------------------------------------------------------
# [E1] Self-Residual Synthesis (SRS): anomalies built from the normal data's own
# nearest-neighbour residuals in the frozen backbone space o (before the adapter).
# ---------------------------------------------------------------------------
SRS = dict(bank_per_image=64, bank_seed=0, gen_seed=1234, p_iso=0.2,
           self_k=(0.5, 2.0), trans_k=(1.0, 2.5), coll=1.5, huber=0.25)


def _nn(q, qimg, bank, bank_img, chunk=1024):
    """Nearest bank entry of every query among entries of OTHER images (matmul distances)."""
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


@torch.no_grad()
def srs_prepare(model, loader):
    """Once per class: bank of backbone patches (64 / image, seed 0) and residual pool."""
    assert model.pre_proj > 0
    g = torch.Generator().manual_seed(SRS["bank_seed"])
    path2id, bank, bank_img = {}, [], []
    for item in loader:
        paths = list(item["image_path"])
        o = model._embed(item["image"].to(torch.float).to(model.device), evaluation=False)[0].float()
        P = o.shape[0] // len(paths)
        for k, p in enumerate(paths):
            path2id.setdefault(p, len(path2id))
            sel = torch.randperm(P, generator=g)[:SRS["bank_per_image"]].to(model.device)
            bank.append(o[k * P + sel])
            bank_img.append(torch.full((len(sel),), path2id[p], device=model.device))
    bank, bank_img = torch.cat(bank), torch.cat(bank_img)
    dist, idx = _nn(bank, bank_img, bank, bank_img)
    R = bank - bank[idx]
    model._srs = dict(path2id=path2id, bank=bank, bank_img=bank_img, R=R, Rn=R.norm(dim=1).clamp_min(1e-8),
                      gen=torch.Generator(device=model.device).manual_seed(SRS["gen_seed"]))
    model._srs_stats = {}
    print(f"[SRS] bank {tuple(bank.shape)} from {len(path2id)} images, median residual {dist.median().item():.3f}", flush=True)


def image_ids(model, data_item, n_patches):
    ids = torch.tensor([model._srs["path2id"][p] for p in data_item["image_path"]], device=model.device)
    return ids.repeat_interleave(n_patches)


def srs_probes(model, o, ids, true_feats=None):
    """Returns (fake_feats, accept_mask, kind); kind 0 = self-extrapolation, 1 = transplant, 2 = isotropic.
    accept_mask marks the probes that enter the fake loss (accepted SRS probes + all isotropic probes)."""
    S, dev, gen, N = model._srs, model.device, model._srs["gen"], len(o)
    o = o.detach().float()
    if true_feats is None:
        true_feats = model.pre_projection(o)
    with torch.no_grad():
        iso = SRS["p_iso"] if model.hw2["srs_iso_frac"] is None else model.hw2["srs_iso_frac"]
        u = torch.rand(N, generator=gen, device=dev)
        kind = (u >= (1 - iso) / 2).long() + (u >= 1 - iso).long()
        nd, ni = _nn(o, ids, S["bank"], S["bank_img"])  # leave-image-out NN -> own residual
        R_i = o - S["bank"][ni]
        lo, hi = SRS["self_k"]
        k_self = lo + (hi - lo) * torch.rand(N, generator=gen, device=dev)
        lo, hi = SRS["trans_k"]
        k_tr = lo + (hi - lo) * torch.rand(N, generator=gen, device=dev)
        M = len(S["bank"])
        j = torch.randint(0, M, (N,), generator=gen, device=dev)
        for _ in range(50):
            bad = S["bank_img"][j] == ids
            if not bad.any():
                break
            j[bad] = torch.randint(0, M, (int(bad.sum()),), generator=gen, device=dev)
        trans = k_tr[:, None] * nd[:, None] * S["R"][j] / S["Rn"][j, None]
        delta = torch.where((kind == 0)[:, None], k_self[:, None] * R_i, trans)
        if model.hw2["srs_dir"] == "random":  # [E1c] same norm, uniformly random direction
            rnd = torch.randn(delta.shape, generator=gen, device=dev)
            norm = torch.where(kind == 0, k_self, k_tr) * nd
            delta = rnd / rnd.norm(dim=1, keepdim=True) * norm[:, None]
        delta = torch.where((kind == 2)[:, None], torch.zeros_like(delta), delta)
        z = o + delta
        dz, _ = _nn(z, ids, S["bank"], S["bank_img"])
        accept = (kind == 2) | (dz >= SRS["coll"] * nd)
        # isotropic guard: the original SimpleNet noise (mix_noise components), post-adapter
        kn = torch.randint(0, model.mix_noise, (N,), generator=gen, device=dev)
        noise = torch.randn(true_feats.shape, generator=gen, device=dev) * (model.noise_std * 1.1 ** kn.float())[:, None]
        dn = delta.norm(dim=1)
        srsm = kind != 2
        st = {"srs_accept": accept[srsm].float().mean().item() if srsm.any() else 0.0,
              "srs_norm_iso": noise[~srsm].norm(dim=1).mean().item() if (~srsm).any() else 0.0,
              "srs_resid_norm": nd.mean().item()}
        for name, k in (("self", 0), ("trans", 1)):
            m = kind == k
            st["srs_accept_" + name] = accept[m].float().mean().item() if m.any() else 0.0
            st["srs_norm_" + name] = dn[m].mean().item() if m.any() else 0.0
        model._srs_stats = st
    fake_srs = model.pre_projection(z)  # gradient reaches the adapter through G(z)
    fake = torch.where((kind == 2)[:, None], true_feats + noise, fake_srs)
    return fake, accept, kind


def teacher_loss(model, true_scores, fake_scores, true_feats, fake_feats, ids, sel):
    """Huber(delta) regression of s = -D(x) to d_q(x) / median clean d_q (current adapter space)."""
    S, h = model._srs, SRS["huber"]
    with torch.no_grad():
        GB = model.pre_projection(S["bank"])
        dt, _ = _nn(true_feats.detach(), ids, GB, S["bank_img"])
        df, _ = _nn(fake_feats.detach(), ids, GB, S["bank_img"])
        r = dt.median().clamp_min(1e-6)
        tt, tf = dt / r, df / r
    st, sf = -true_scores.squeeze(1), -fake_scores.squeeze(1)[sel]
    lt = F.huber_loss(st, tt, delta=h)
    lf = F.huber_loss(sf, tf[sel], delta=h, reduction="sum") / max(int(sel.sum()), 1)
    model._srs_stats["teacher_resid_true"] = (st - tt).abs().mean().item()
    model._srs_stats["teacher_resid_fake"] = (sf - tf[sel]).abs().mean().item() if sel.any() else 0.0
    model._srs_stats["teacher_t_fake"] = tf[sel].mean().item() if sel.any() else 0.0
    return lt + lf
