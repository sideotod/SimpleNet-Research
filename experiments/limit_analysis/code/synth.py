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
