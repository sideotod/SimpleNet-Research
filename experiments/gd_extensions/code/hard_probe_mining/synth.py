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
    ema_halflife=0.0,   # [CL1] weight-EMA half-life in meta-epochs for evaluation; 0 = off
    srs_blockmix=0.0,   # [CX1] fraction of SRS probes whose displacement keeps only the layer2 or only the layer3 half; 0 = off
    layer_lio_norm=False,  # [GM3] rescale the layer2 / layer3 halves of o by 1 / their own LOO NN median radius
    dual_scale_gd=False,   # [GM1] separate SRS+GD adapter/head per layer at its native grid, softplus-sum of the two maps
    spatial_conv_gd=False,  # [GM2] blob-masked SRS maps + zero-init residual 3x3 depthwise conv in D (patchsize 1)
    srs_bank_per_image=0,  # [CX3] >0 replaces SRS['bank_per_image'] for the one bank used everywhere in SRS (sources, donors, r_med, filter, targets)
    dsc_layers_override=0,  # [GM5] recorded here for provenance; main.py builds D with this many layers when > 0
    hard_normal_ohem=0.0,  # [GM6] graded loss: + w * mean of the top 5% normal hinge values; 0 = off
    train_folded_head=False,  # [CX4] D's first Linear := A @ W once at setup, adapter := identity with lr 0
    quad_dsc=0,  # [GM7] R-unit zero-init pseudo-Huber quadratic branch added to D's output; 0 = off
    proto_dsc=0,        # [GM4] K learnable radial centres in D (k-means init on the projected bank), added to D's output; 0 = off
    ring_leak=0.0,      # [CL3] ring pixels of the GM2 blob maps get this share of their masked neighbours' mean displacement (still normal)
    synth="gauss",      # gauss | gas
    dsc_loss="l1",      # l1 | bce
    gas_steps=20,       # GLASS code: step=20
    gas_eta=0.001,      # GLASS code: hard-coded 0.001 on the L2-normalised gradient
    gas_r1=0.5,         # truncated projection to [r1, 2*r1]; GLASS code uses r=0.5 (paper: r1=1)
    weight_decay=None,  # None keeps 1e-5
    train_stats=False,
    srs_iso_frac=None,  # [E1] None -> 0.2; 0 -> pure SRS (0.5/0.5)
    graded_target="excess",  # [E2] amp | dist | excess (o-space, used by dsc_loss="graded")
    srs_kmin=None,      # [E2] None keeps E1 ranges; k -> self and transplant multipliers ~ U[k, k + 1.5]
    graded_grad=0.0,    # [E5] weight of the input-gradient (Sobolev) term on accepted fakes; 0 = plain GD
    graded_grad_frac=0.125,  # [E5] share of accepted fakes that get the gradient term each step
    graded_grad_mode="sobolev",  # [E6] sobolev | radial | tangential | norm [E7] | ray [E7b] (exact split of the Sobolev gradient)
    graded_gate_q=None,  # [E8a] gradient term only on fakes whose source patch's LOO NN distance <= this quantile of the bank's own
    graded_dir="knn",    # [E8b] knn | chart: target direction with the bank's local principal (normal-variation) directions projected out
    graded_normal_tan=0.0,  # [E8c] weight of |T^T r_med grad_x s|^2 at real normals (T = local normal-variation chart)
    graded_normal_dir="chart",  # [E9] chart: E8c | ray: slope along the normal's own LOO residual | iso: full R1-style |a|^2
)


def setup(model, **options):
    model.hw2 = dict(DEFAULTS, **options)
    import hashlib, json, os  # [W2] provenance: effective options and code hashes in every run log
    d = os.path.dirname(os.path.abspath(__file__))
    md5 = {f: hashlib.md5(open(os.path.join(d, f), "rb").read()).hexdigest()[:12] for f in ("main.py", "simplenet.py", "synth.py") if os.path.exists(os.path.join(d, f))}
    print("[HW2] effective options " + json.dumps(model.hw2, sort_keys=True, default=str) + " | code md5 " + json.dumps(md5, sort_keys=True), flush=True)
    model._stats = []
    model._gas_cos = None
    wd = model.hw2["weight_decay"]
    if wd is not None:
        for opt in (model.proj_opt, model.dsc_opt):
            for group in opt.param_groups:
                group["weight_decay"] = wd
    if model.hw2["dual_scale_gd"]:  # [GM1] two 768-d branches; ModuleDicts keep checkpoints / EMA / stats code unchanged
        assert list(model.layers_to_extract_from) == ["layer2", "layer3"] and model.pre_proj > 0
        P, D = type(model.pre_projection), type(model.discriminator)
        model.pre_projection = torch.nn.ModuleDict({l: P(768, 768, model.pre_proj, 0) for l in ("2", "3")}).to(model.device)
        model.discriminator = torch.nn.ModuleDict({l: D(768, n_layers=2, hidden=512) for l in ("2", "3")}).to(model.device)
        _rebuild_opts(model)
    if model.hw2["spatial_conv_gd"]:  # [GM2]
        assert model.pre_proj > 0 and model.patch_maker.patchsize == (3 if model.hw2["ring_leak"] > 0 else 1)  # GM2 registered at 1, CL3 at 3
        c = model.discriminator.body[0][0].out_features
        model.discriminator.dw = torch.nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False).to(model.device)
        torch.nn.init.zeros_(model.discriminator.dw.weight)  # zero-init: D starts as the plain MLP
        _rebuild_opts(model)
    ov = model.hw2["dsc_layers_override"]
    assert ov == 0 or (not model.hw2["dual_scale_gd"] and len(model.discriminator.body) == ov - 1), "[GM5] D depth"
    if model.hw2["proto_dsc"] > 0:  # [GM4] registered on plain GD only: the other paths replace D or bypass D.forward
        hw = model.hw2
        assert not (hw["dual_scale_gd"] or hw["spatial_conv_gd"]) and hw["graded_grad"] == 0 and hw["graded_normal_tan"] == 0
        D = model.discriminator
        D.proto_centers = torch.nn.Parameter(torch.zeros(hw["proto_dsc"], D.body[0][0].in_features, device=model.device))
        D.proto_alpha = torch.nn.Parameter(torch.tensor(-0.5, device=model.device))  # softplus(-0.5) = 0.474
        D.register_buffer("proto_scale", torch.ones(1, device=model.device))
        _rebuild_opts(model)  # Adam over D now includes the centres and the gate
    if model.hw2["quad_dsc"] > 0:  # [GM7] plain GD only, not combined with GM-4
        hw = model.hw2
        assert not (hw["dual_scale_gd"] or hw["spatial_conv_gd"]) and hw["proto_dsc"] == 0 and hw["graded_grad"] == 0 and hw["graded_normal_tan"] == 0
        D, R = model.discriminator, hw["quad_dsc"]
        with torch.random.fork_rng(devices=[]):  # PyTorch default init, as specified, from a private seed: the global RNG (batch order) is untouched
            torch.manual_seed(SRS["gen_seed"] + 707)
            D.quad_proj = torch.nn.Linear(D.body[0][0].in_features, R, bias=False).to(model.device)
            D.quad_bn = torch.nn.BatchNorm1d(R).to(model.device)
            D.quad_out = torch.nn.Linear(R, 1, bias=False).to(model.device)  # its default init also draws; zeroed below
        torch.nn.init.zeros_(D.quad_out.weight)  # zero-init: D starts as the plain MLP
        _rebuild_opts(model)
    if model.hw2["train_folded_head"]:  # [CX4] same initial score function; only the composed matrix learns (notes/codex/W8_folded_spec.md)
        hw = model.hw2
        assert model.pre_proj == 1 and not (hw["dual_scale_gd"] or hw["spatial_conv_gd"] or hw["layer_lio_norm"] or hw["srs_blockmix"]
                                            or hw["srs_bank_per_image"] or hw["ema_halflife"] or hw["ring_leak"]) \
            and hw["graded_target"] != "logdist" and hw["proto_dsc"] == 0 and hw["quad_dsc"] == 0 and hw["hard_normal_ohem"] == 0 \
            and hw["dsc_layers_override"] == 0 and hw["graded_grad"] == 0 and hw["graded_normal_tan"] == 0, "[CX4] plain GDr288 head only"
        P, lin = model.pre_projection.layers, model.discriminator.body[0][0]
        assert len(P) == 1 and P[0].bias is None and P[0].weight.shape[0] == P[0].weight.shape[1] == lin.in_features
        W, A = P[0].weight, lin.weight
        with torch.no_grad():  # no random draw: composes the already-initialised weights
            A.copy_(A @ W)
            W.copy_(torch.eye(W.shape[0], device=W.device, dtype=W.dtype))
        for g in model.proj_opt.param_groups:
            g["lr"] = 0.0
        print(f"[CX4] D first Linear {tuple(A.shape)} := A @ W; adapter identity "
              f"{bool(torch.equal(W, torch.eye(W.shape[0], device=W.device, dtype=W.dtype)))}; adapter lr {[g['lr'] for g in model.proj_opt.param_groups]}", flush=True)


def _rebuild_opts(model):
    """[GM1/GM2] fresh Adam + cosine schedule over the replaced / extended modules, same hyperparameters as load()."""
    pg, dg = model.proj_opt.param_groups[0], model.dsc_opt.param_groups[0]
    T, eta = model.dsc_schl.T_max, model.dsc_schl.eta_min
    model.proj_opt = torch.optim.Adam(model.pre_projection.parameters(), lr=pg["lr"], weight_decay=pg["weight_decay"])
    model.dsc_opt = torch.optim.Adam(model.discriminator.parameters(), lr=dg["lr"], weight_decay=dg["weight_decay"])
    model.dsc_schl = torch.optim.lr_scheduler.CosineAnnealingLR(model.dsc_opt, T, eta)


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
           self_k=(0.5, 2.0), trans_k=(1.0, 2.5), coll=1.5, huber=0.25,
           chart_k=32, chart_var=0.9, chart_rmax=8)  # [E8] local affine charts: 32 other-image NNs, PCs to 90% variance, at most 8


@torch.no_grad()
def _charts(bank, bank_img, k, var, rmax, chunk=512):
    """[E8] Local affine chart of every bank patch from its k nearest bank patches of OTHER images:
    mean mu and orthonormal principal directions T (columns beyond `var` cumulative variance or `rmax` are zeroed)."""
    b2 = (bank ** 2).sum(1)
    mus, Ts = [], []
    for s in range(0, len(bank), chunk):
        x = bank[s:s + chunk]
        d = (x ** 2).sum(1, keepdim=True) + b2[None] - 2 * x @ bank.T
        d.masked_fill_(bank_img[s:s + chunk, None] == bank_img[None], float("inf"))
        nb = bank[d.topk(k, dim=1, largest=False).indices]  # c x k x D
        mu = nb.mean(1)
        nc = nb - mu[:, None]
        ev, V = torch.linalg.eigh(nc @ nc.transpose(1, 2))  # Gram trick: k x k instead of D x D
        ev, V = ev.flip(1)[:, :rmax].clamp_min(0), V.flip(2)[:, :, :rmax]
        cum = ev.cumsum(1) / (nc ** 2).sum((1, 2))[:, None].clamp_min(1e-12)
        keep = torch.cat([torch.ones_like(cum[:, :1], dtype=torch.bool), cum[:, :-1] < var], 1) & (ev > 1e-8 * ev[:, :1])
        T = torch.einsum("ckd,ckj->cdj", nc, V) / ev.clamp_min(1e-12).sqrt()[:, None]
        mus.append(mu); Ts.append((T * keep[:, None]).half())
    return torch.cat(mus), torch.cat(Ts)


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
    if model.hw2.get("dual_scale_gd") and "_embed" not in vars(model):  # [GM1] one bank / r_med per layer at its native grid
        model._srs_dual = {}
        try:
            for l in ("2", "3"):
                model._embed = lambda x, l=l, **k: (model._embed_dual(x)[l], None)
                srs_prepare(model, loader)
                model._srs_dual[l] = model._srs
        finally:
            del model._embed
        return
    g = torch.Generator().manual_seed(SRS["bank_seed"])
    bpi = model.hw2.get("srs_bank_per_image") or SRS["bank_per_image"]  # [CX3] same generator and draw order: the default rows are a per-image prefix
    path2id, bank, bank_img = {}, [], []
    dense_on = model.hw2.get("graded_target") == "dense"  # [E3] all patches of every image, for fake targets only
    dense, dense_img = [], []
    for item in loader:
        paths = list(item["image_path"])
        o = model._embed(item["image"].to(torch.float).to(model.device), evaluation=False)[0].float()
        P = o.shape[0] // len(paths)
        for k, p in enumerate(paths):
            path2id.setdefault(p, len(path2id))
            assert not model.hw2.get("srs_bank_per_image") or P >= bpi, f"[CX3] {P} patches per image < requested {bpi}"
            sel = torch.randperm(P, generator=g)[:bpi].to(model.device)
            bank.append(o[k * P + sel])
            bank_img.append(torch.full((len(sel),), path2id[p], device=model.device))
            if dense_on:
                dense.append(o[k * P:(k + 1) * P]); dense_img.append(torch.full((P,), path2id[p], device=model.device))
    bank, bank_img = torch.cat(bank), torch.cat(bank_img)
    if model.hw2.get("layer_lio_norm"):  # [GM3] per-layer LOO NN median radius on the two 768-d halves (as e3_fuse.py), then whiten
        assert bank.shape[1] == 1536 and list(model.layers_to_extract_from) == ["layer2", "layer3"] and not dense_on
        h = bank.shape[1] // 2
        r = torch.stack([_nn(b, bank_img, b, bank_img)[0].median() for b in (bank[:, :h].contiguous(), bank[:, h:].contiguous())])
        sc = 1 / r.clamp_min(1e-8)
        sc = sc / (0.5 * (sc ** 2).sum()).sqrt()  # 0.5 (s2^2 + s3^2) = 1
        model._lio_scale = torch.cat([sc[0].expand(h), sc[1].expand(bank.shape[1] - h)]).contiguous()  # _embed applies it from now on
        bank = bank * model._lio_scale
        print(f"[GM3] layer radii r2 {r[0].item():.4f} r3 {r[1].item():.4f} -> scales s2 {sc[0].item():.4f} s3 {sc[1].item():.4f}", flush=True)
    dist, idx = _nn(bank, bank_img, bank, bank_img)
    R = bank - bank[idx]
    model._srs = dict(path2id=path2id, bank=bank, bank_img=bank_img, R=R, Rn=R.norm(dim=1).clamp_min(1e-8),
                      r_med=dist.median().clamp_min(1e-8),
                      gen=torch.Generator(device=model.device).manual_seed(SRS["gen_seed"]))
    model._srs_stats = {}
    hw = model.hw2
    if hw.get("graded_gate_q") is not None:  # [E8a] one global quantile of the bank's own LOO NN distances
        model._srs["d_gate"] = torch.quantile(dist, hw["graded_gate_q"])
        print(f"[SRS] reliability gate q={hw['graded_gate_q']}: d_src <= {model._srs['d_gate'].item():.3f}", flush=True)
    if hw.get("graded_dir") == "chart" or (hw.get("graded_normal_tan", 0) > 0 and hw.get("graded_normal_dir", "chart") == "chart"):  # [E8b/c]
        mu, T = _charts(bank, bank_img, SRS["chart_k"], SRS["chart_var"], SRS["chart_rmax"])
        model._srs["chart_mu"], model._srs["chart_T"] = mu, T
        r = (T.float().norm(dim=1) > 0.5).sum(1).float()
        print(f"[SRS] charts: rank mean {r.mean().item():.2f} (min {r.min().item():.0f}, max {r.max().item():.0f})", flush=True)
    if dense_on:
        S = model._srs
        S["dense"], S["dense_img"] = torch.cat(dense), torch.cat(dense_img)
        S["r_med_dense"] = _nn(bank, bank_img, S["dense"], S["dense_img"], chunk=256)[0].median().clamp_min(1e-8)
        print(f"[SRS] dense teacher bank {tuple(S['dense'].shape)}, median sparse->dense NN {S['r_med_dense'].item():.3f}", flush=True)
    if hw.get("proto_dsc", 0) > 0:  # [GM4]
        _proto_init(model, bank)
    if hw.get("srs_bank_per_image"):  # [CX3]
        print(f"[CX3] bank_per_image {bpi}: {len(bank)} rows x {bank.shape[1]} from {len(path2id)} images, residual median {dist.median().item():.4f}", flush=True)
    print(f"[SRS] bank {tuple(bank.shape)} from {len(path2id)} images, median residual {dist.median().item():.3f}", flush=True)


def _proto_dist(x, C, chunk=2048):
    """[GM4] distance to the nearest centre and its index, same formula as Discriminator.forward."""
    d, a = [], []
    for i in range(0, len(x), chunk):
        b = x[i:i + chunk]
        m, j = ((b * b).sum(1, keepdim=True) + (C * C).sum(1)[None] - 2.0 * b @ C.T).clamp_min(1e-8).sqrt().min(1)
        d.append(m); a.append(j)
    return torch.cat(d), torch.cat(a)


@torch.no_grad()
def _proto_init(model, bank, iters=5):
    """[GM4] K centres = 5 Lloyd iterations on the projected bank from K distinct bank rows (own CPU generator,
    other RNG streams untouched); empty clusters keep their centre; proto_scale = median nearest-centre distance."""
    D = model.discriminator
    B = model.pre_projection(bank).detach().float()
    K = D.proto_centers.shape[0]
    assert K <= len(B)
    g = torch.Generator().manual_seed(SRS["bank_seed"] + 404)
    C = B[torch.randperm(len(B), generator=g)[:K].to(B.device)].clone()
    for _ in range(iters):
        _, a = _proto_dist(B, C)
        n = torch.bincount(a, minlength=K).float()
        s = torch.zeros_like(C).index_add_(0, a, B)
        C = torch.where(n[:, None] > 0, s / n.clamp_min(1)[:, None], C)
    d, a = _proto_dist(B, C)
    D.proto_centers.data.copy_(C)
    D.proto_scale.fill_(d.median().clamp_min(1e-6).item())
    print(f"[GM4] {K} centres, {iters} Lloyd iterations on {len(B)} projected bank rows: proto_scale {D.proto_scale.item():.4f}, "
          f"empty clusters {int((torch.bincount(a, minlength=K) == 0).sum())}", flush=True)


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
        kmin = model.hw2.get("srs_kmin")
        lo, hi = SRS["self_k"] if kmin is None else (kmin, kmin + 1.5)
        k_self = lo + (hi - lo) * torch.rand(N, generator=gen, device=dev)
        lo, hi = SRS["trans_k"] if kmin is None else (kmin, kmin + 1.5)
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
        delta = torch.where((kind == 2)[:, None], torch.zeros_like(delta), delta)
        bm = model.hw2.get("srs_blockmix") or 0
        if bm > 0:  # [CX1] keep only one feature block of some displacements, at the original full norm; separate RNG
            assert model.hw2["srs_iso_frac"] == 0 and model.hw2["dsc_loss"] == "graded" and o.shape[1] == 1536 \
                and list(model.layers_to_extract_from) == ["layer2", "layer3"], "srs_blockmix needs pure SRS + graded loss on layer2|layer3 (1536)"
            gb = S.setdefault("gen_block", torch.Generator(device=dev).manual_seed(SRS["gen_seed"] + 101))
            inter = torch.rand(N, generator=gb, device=dev) < bm
            blk = torch.randint(0, 2, (N,), generator=gb, device=dev)  # 0: keep layer2 half, 1: keep layer3 half
            h = delta.shape[1] // 2
            keep = torch.cat([(blk == 0)[:, None].expand(N, h), (blk == 1)[:, None].expand(N, delta.shape[1] - h)], 1)
            d1 = delta * keep
            full, rn = delta.norm(dim=1), d1.norm(dim=1)
            ok = inter & (rn > 1e-12)
            delta = torch.where(ok[:, None], d1 * (full / rn.clamp_min(1e-12))[:, None], delta)
            btype = torch.where(ok, blk + 1, torch.zeros_like(blk))  # 0 joint, 1 layer2-only, 2 layer3-only
            bfall = int((inter & ~ok).sum())
        z = o + delta
        if model.hw2.get("spatial_conv_gd"):  # [GM2] o-space fakes for the blob maps
            model._srs_zall = z
        dz, zi = _nn(z, ids, S["bank"], S["bank_img"])
        accept = (kind == 2) | (dz >= SRS["coll"] * nd)
        # [E2] severity targets in frozen o-space, global scale r_med (free: reuses the filter's NN search)
        tgt = model.hw2.get("graded_target", "excess")
        if tgt == "amp":
            model._srs_y = delta.norm(dim=1) / S["r_med"]
        elif tgt in ("dist", "shuf"):
            model._srs_y = dz / S["r_med"]
        elif tgt == "logdist":  # [CX2] monotone compression of the same distance target
            model._srs_y = torch.log1p(dz / S["r_med"])
        elif tgt == "dense":  # [E3] same probes and filter; target = leave-image-out NN distance to ALL training patches
            model._srs_y = _nn(z, ids, S["dense"], S["dense_img"], chunk=256)[0] / S["r_med_dense"]
        else:  # excess distance outside the local normal radius of the nearest bank patch
            model._srs_y = (dz - S["Rn"][zi]).clamp_min(0) / S["r_med"]
        if model.hw2.get("graded_grad", 0) > 0:  # [E5] exact o-space gradient of d_kNN at z: unit vector away from its NN
            model._srs_z, model._srs_u = z, (z - S["bank"][zi]) / dz.clamp_min(1e-8)[:, None]
            model._srs_zi = zi  # [E8b] the chart direction is built in grad_loss, for the sampled fakes only
            model._srs_w = (nd <= S["d_gate"]).float() if "d_gate" in S else torch.ones_like(dz)  # [E8a] typical sources only
        if model.hw2.get("graded_normal_tan", 0) > 0:  # [E8c] real normals and the chart of their LOO NN patch (also without lam, [E9])
            model._srs_o, model._srs_ni, model._srs_R = o, ni, R_i  # [E9] R_i: the ray direction of this normal's own fakes
            model._srs_nd = nd  # [E9e] the teacher's rarity of each real normal (its LOO NN distance)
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
        if bm > 0:  # [CX1] attempted / accepted counts and summed accepted target per block type (epoch stats average per step)
            st["blk_fallback"] = float(bfall)
            for name, c in (("joint", 0), ("l2", 1), ("l3", 2)):
                m = btype == c
                ma = m & accept
                st[f"blk_{name}_att"], st[f"blk_{name}_acc"] = float(m.sum()), float(ma.sum())
                st[f"blk_{name}_ysum"] = model._srs_y[ma].sum().item()  # count-weighted mean = mean(ysum) / mean(acc)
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


def _score_fixed_bn(model, x):
    """[E5] s = -D(G(x)) with D's BatchNorm on its running statistics, so input gradients do not couple samples."""
    h = model.pre_projection(x)
    for blk in model.discriminator.body:
        lin, bn, act = blk[0], blk[1], blk[2]
        h = act(F.batch_norm(lin(h), bn.running_mean, bn.running_var, bn.weight, bn.bias, False, 0.0, bn.eps))
    return -model.discriminator.tail(h).squeeze(1)


def sobolev_parts(a, u, mode):
    """[E6] |a-u|^2 has d/da = 2(a-u). Split it exactly: radial 2(|a|-c) a_hat (slope magnitude) +
    tangential -2(u - c a_hat) (rotation toward u), c = cos(a,u). Each part is a loss whose a-gradient is that part."""
    if mode == "sobolev":
        return ((a - u) ** 2).sum(1)
    if mode == "norm":  # [E7] u-free control: plain fake-side input-gradient penalty, no teacher direction
        return (a ** 2).sum(1)
    if mode == "ray":  # [E7b] squared distance from a to the ray {t*u, t>=0}: |a-pu|^2 + relu(-p)^2; slope p along u is left free
        p = (a * u).sum(1, keepdim=True).clamp_min(0)
        return ((a - p * u) ** 2).sum(1)
    n = a.norm(dim=1).clamp_min(1e-12)
    c = (a * u).sum(1) / n  # u is unit
    if mode == "radial":
        return (n - c.detach()) ** 2
    if mode == "tangential":
        return 2 * n.detach() * (1 - c)
    raise ValueError(mode)


def grad_loss(model, sel):
    """[E5] Sobolev term: r_med * grad_z s(z) should equal the unit direction from z's leave-image-out NN,
    i.e. the exact gradient of the GD target m + d_kNN(z) / r_med. Accepted fakes only; normals untouched."""
    S, st = model._srs, model._srs_stats
    idx = torch.where(sel)[0]
    g = S.setdefault("gen_grad", torch.Generator(device=idx.device).manual_seed(SRS["gen_seed"] + 2))  # synthesis RNG untouched
    k = min(len(idx), max(1, round(len(idx) * model.hw2["graded_grad_frac"])))
    idx = idx[torch.randperm(len(idx), generator=g, device=idx.device)[:k]]
    z = model._srs_z[idx].detach().clone().requires_grad_(True)
    u = model._srs_u[idx]  # kNN direction; F50's fidelity and all logged geometry stay measured against it
    w = model._srs_w[idx]  # [E8a] 0 for atypical sources
    v = u
    if model.hw2.get("graded_dir") == "chart":  # [E8b] target = off-chart part of z - mu at z's NN bank patch
        zi = model._srs_zi[idx]
        r = z.detach() - S["chart_mu"][zi]
        T = S["chart_T"][zi].float()
        rp = r - torch.einsum("ndj,nj->nd", T, torch.einsum("ndj,nd->nj", T, r))
        rn = rp.norm(dim=1)
        w = w * (rn > 1e-3 * r.norm(dim=1)).float()  # skip residuals that lie on the chart
        v = rp / rn.clamp_min(1e-8)[:, None]
    gz, = torch.autograd.grad(_score_fixed_bn(model, z).sum(), z, create_graph=True)
    loss = (sobolev_parts(S["r_med"] * gz, v, model.hw2.get("graded_grad_mode", "sobolev")) * w).sum() / k  # divide by the sample, not sum(w): no dose restored
    with torch.no_grad():
        A = model.discriminator.body[0][0].weight @ model.pre_projection.layers[0].weight  # folded first read-out, 1024 x 1536
        Q = torch.linalg.qr(A.T.float())[0]
        st["grad_cos"] = F.cosine_similarity(gz, u, dim=1).mean().item()
        st["grad_w"] = w.mean().item()  # [E8] share of sampled fakes that get the term
        st["grad_cos_t"] = F.cosine_similarity(gz, v, dim=1).mean().item()  # [E8b] cosine to the actual target
        st["grad_uv"] = (u * v).sum(1).mean().item()  # [E8b] how far the chart target moved from u
        st["grad_norm_ratio"] = (S["r_med"] * gz).norm(dim=1).mean().item()  # 1 = matched slope
        st["grad_eta"] = (1 - ((u @ Q) ** 2).sum(1)).mean().item()  # energy of u in ker(A): invisible to the student
        a = S["r_med"] * gz; pu = (a * u).sum(1)  # [E7b] teacher-centred split a = p*u + b
        st["grad_p"] = pu.mean().item(); st["grad_b"] = (a - pu[:, None] * u).norm(dim=1).mean().item(); st["grad_pneg"] = (pu < 0).float().mean().item()
    return loss


def normal_tan_loss(model):
    """[E8c] Demonstrated normal variation is a counterexample to the teacher: at real normals, the score should not
    change along the local principal directions T of the bank (chart of the normal's LOO NN patch). |T^T r_med grad_x s|^2."""
    S, st, o = model._srs, model._srs_stats, model._srs_o
    g = S.setdefault("gen_ntan", torch.Generator(device=o.device).manual_seed(SRS["gen_seed"] + 3))  # other streams untouched
    k = max(1, round(len(o) * model.hw2["graded_grad_frac"]))
    idx = torch.randperm(len(o), generator=g, device=o.device)[:k]
    if model.hw2.get("graded_normal_dir", "chart") == "pair":  # [E9d] finite chord: a normal scores like its LOO NN bank patch
        c = _score_fixed_bn(model, o[idx].detach().float()) - _score_fixed_bn(model, S["bank"][model._srs_ni[idx]].float())
        with torch.no_grad():
            st["ntan"] = c.abs().mean().item(); st["ntan_anorm"] = c.mean().item(); st["ntan_frac"] = 0.0
        return (c ** 2).mean()
    x = o[idx].detach().float().clone().requires_grad_(True)
    gx, = torch.autograd.grad(_score_fixed_bn(model, x).sum(), x, create_graph=True)
    a = S["r_med"] * gx
    mode = model.hw2.get("graded_normal_dir", "chart")
    if mode == "chart":
        c = torch.einsum("nd,ndj->nj", a, S["chart_T"][model._srs_ni[idx]].float())
    elif mode == "ray":  # [E9] flat at the ray origin: zero slope along the residual its fakes are cast along
        c = (a * F.normalize(model._srs_R[idx].float(), dim=1)).sum(1, keepdim=True)
    else:  # [E9] iso control: R1-style penalty on the whole input gradient at real normals
        c = a
    loss = (c ** 2).sum(1).mean()
    with torch.no_grad():
        cn, an = c.norm(dim=1), a.norm(dim=1)
        st["ntan"] = cn.mean().item(); st["ntan_anorm"] = an.mean().item(); st["ntan_frac"] = (cn / an.clamp_min(1e-12)).mean().item()
    return loss


def graded_loss(model, true_scores, fake_scores, sel):
    """[E2] Normals keep the one-sided hinge (s = -D <= -m); accepted SRS probes are Huber-regressed to
    s = m + y (y = o-space severity from srs_probes). Huber is divided by delta so its max slope matches the hinge."""
    assert model.hw2["srs_iso_frac"] == 0, "graded loss needs pure SRS probes (no severity for isotropic probes)"
    m, h = model.dsc_margin, SRS["huber"]
    s_true, s_fake = -true_scores.squeeze(1), -fake_scores.squeeze(1)
    y = model._srs_y
    n = int(sel.sum())
    if model.hw2.get("graded_target") == "shuf":  # [E3] control: same target distribution, probe-target geometry destroyed
        idx = torch.where(sel)[0]
        g = model._srs.setdefault("gen_shuf", torch.Generator(device=y.device).manual_seed(SRS["gen_seed"] + 1))  # synthesis RNG untouched
        y = y.clone(); y[idx] = y[idx[torch.randperm(n, generator=g, device=y.device)]]
    normal = F.relu(s_true + m).mean()
    w_ohem = model.hw2.get("hard_normal_ohem", 0.0)
    if w_ohem > 0:  # [GM6] extra weight on the hardest 5% of normal patches
        v = F.relu(s_true + m).reshape(-1)
        ohem = v.topk(max(1, int(round(0.05 * v.numel())))).values.mean()
        normal = normal + w_ohem * ohem
        model._srs_stats["ohem_normal"] = ohem.item()
    fake = F.huber_loss(s_fake[sel], m + y[sel], delta=h, reduction="sum") / (h * max(n, 1))
    model._srs_stats["graded_y"] = y[sel].mean().item() if n else 0.0
    if model.hw2.get("proto_dsc", 0) > 0:  # [GM4] gate weight of the radial term
        model._srs_stats["gm4_alpha"] = F.softplus(model.discriminator.proto_alpha).item()
    if model.hw2.get("quad_dsc", 0) > 0:  # [GM7]
        model._srs_stats["gm7_out_norm"] = model.discriminator.quad_out.weight.norm().item()
    model._srs_stats["graded_resid"] = (s_fake[sel] - m - y[sel]).abs().mean().item() if n else 0.0
    lam = model.hw2.get("graded_grad", 0.0)
    beta = model.hw2.get("graded_normal_tan", 0.0)
    if lam > 0 or beta > 0:  # [E5] / [E9] the normal-side term also runs without the fake-side gradient term
        base = normal + fake
        lg = grad_loss(model, sel) if (lam > 0 and n) else base * 0
        st = model._srs_stats
        st["grad_loss"] = lg.item()
        if beta > 0 and model.hw2.get("graded_normal_dir") == "decor":  # [E9e] normals must not inherit the teacher's rarity rank
            sc, dc = s_true - s_true.mean(), model._srs_nd.float() - model._srs_nd.float().mean()
            rho = (sc * dc).sum() / (sc.norm() * dc.norm()).clamp_min(1e-12)
            ln = rho ** 2
            st["ntan"] = rho.item(); st["ntan_anorm"] = 0.0; st["ntan_frac"] = 0.0
        else:
            ln = normal_tan_loss(model) if beta > 0 else base * 0  # [E8c]
        if model.hw2["train_stats"]:  # how large the Sobolev push is relative to the GD loss (training data only)
            params = [p for p in list(model.discriminator.parameters()) + list(model.pre_projection.parameters()) if p.requires_grad]
            g1 = torch.autograd.grad(base, params, retain_graph=True, allow_unused=True)
            nrm = lambda gs: torch.sqrt(sum((x ** 2).sum() for x in gs if x is not None))
            if lam > 0:
                g2 = torch.autograd.grad(lam * lg, params, retain_graph=True, allow_unused=True)
                st["grad_push_ratio"] = (nrm(g2) / nrm(g1).clamp_min(1e-12)).item()
            if beta > 0:  # [E8c] same dose measure for the normal-side term
                g3 = torch.autograd.grad(beta * ln, params, retain_graph=True, allow_unused=True)
                st["ntan_push"] = (nrm(g3) / nrm(g1).clamp_min(1e-12)).item()
        for key in ("grad_cos", "grad_norm_ratio", "grad_eta", "grad_push_ratio", "grad_p", "grad_b", "grad_pneg",
                    "grad_w", "grad_cos_t", "grad_uv", "ntan", "ntan_anorm", "ntan_frac", "ntan_push"):
            st.setdefault(key, 0.0)
        return base + lam * lg + beta * ln
    import hard
    extra = hard.hard(s_fake[sel], m + y[sel], h)
    model._srs_stats["hpm"] = extra.detach().item()
    return normal + fake + 0.25 * extra


def srs_pair_probes(model, o, ids, true_feats=None):
    """[E2] Paired ordinal SRS: N/2 random sources each get TWO probes on the same direction (self or transplant,
    p = 0.5) with multipliers ka < kb. Fakes are [z_a; z_b] (N in total, so the BN batch ratio stays 1:1).
    Stores model._srs_pair = (margin, pair_ok) for order_loss."""
    S, dev, gen, N = model._srs, model.device, model._srs["gen"], len(o)
    assert N % 2 == 0
    o = o.detach().float()
    with torch.no_grad():
        H = N // 2
        sel = torch.randperm(N, generator=gen, device=dev)[:H]
        os, ids_s = o[sel], ids[sel]
        kind = (torch.rand(H, generator=gen, device=dev) >= 0.5).long()  # 0 self, 1 transplant
        nd, ni = _nn(os, ids_s, S["bank"], S["bank_img"])
        R_i = os - S["bank"][ni]
        M = len(S["bank"])
        j = torch.randint(0, M, (H,), generator=gen, device=dev)
        for _ in range(50):
            bad = S["bank_img"][j] == ids_s
            if not bad.any():
                break
            j[bad] = torch.randint(0, M, (int(bad.sum()),), generator=gen, device=dev)
        u = torch.where((kind == 0)[:, None], R_i / nd.clamp_min(1e-8)[:, None], S["R"][j] / S["Rn"][j, None])
        kmin = model.hw2.get("srs_kmin")
        rng = {0: SRS["self_k"] if kmin is None else (kmin, kmin + 1.5),
               1: SRS["trans_k"] if kmin is None else (kmin, kmin + 1.5)}
        lo = torch.where(kind == 0, torch.tensor(rng[0][0], device=dev), torch.tensor(rng[1][0], device=dev))
        hi = torch.where(kind == 0, torch.tensor(rng[0][1], device=dev), torch.tensor(rng[1][1], device=dev))
        k2 = lo[:, None] + (hi - lo)[:, None] * torch.rand(H, 2, generator=gen, device=dev)
        ka, kb = k2.min(1).values, k2.max(1).values
        za, zb = os + (ka * nd)[:, None] * u, os + (kb * nd)[:, None] * u
        z = torch.cat([za, zb])
        dz, _ = _nn(z, torch.cat([ids_s, ids_s]), S["bank"], S["bank_img"])
        accept = dz >= SRS["coll"] * torch.cat([nd, nd])
        margin = (kb - ka) * nd / S["r_med"]  # = (|delta_b| - |delta_a|) / r_med
        model._srs_pair = (margin, accept[:H] & accept[H:])
        model._srs_stats = {"srs_accept": accept.float().mean().item(), "srs_resid_norm": nd.mean().item(),
                            "pair_ok": (accept[:H] & accept[H:]).float().mean().item(),
                            "pair_margin": margin.mean().item()}
    fake = model.pre_projection(z)
    return fake, accept, torch.cat([kind, kind])


def order_loss(model, fake_scores):
    """[E2] s(z_b) - s(z_a) >= (|delta_b| - |delta_a|) / r_med for pairs where both probes were accepted (s = -D)."""
    margin, ok = model._srs_pair
    s = -fake_scores.squeeze(1)
    H = len(s) // 2
    v = F.relu(margin - (s[H:] - s[:H]))[ok]
    model._srs_stats["order_active"] = (v > 0).float().mean().item() if len(v) else 0.0
    return v.mean() if len(v) else s.sum() * 0.0


# [CL1] weight-EMA (Polyak) of adapter + discriminator, used only for evaluation and checkpoints. Off unless ema_halflife > 0.
def _ema_mods(model):
    return [model.discriminator] + ([model.pre_projection] if model.pre_proj > 0 else [])


def ema_update(model, steps_per_meta_epoch):
    H = (getattr(model, "hw2", None) or {}).get("ema_halflife") or 0
    if H <= 0:
        return
    mods = _ema_mods(model)
    if not hasattr(model, "_ema"):
        model._ema = [{k: v.detach().clone() for k, v in m.state_dict().items()} for m in mods]
        return
    d = 0.5 ** (1.0 / (H * max(steps_per_meta_epoch, 1)))
    with torch.no_grad():
        for m, e in zip(mods, model._ema):
            params = dict(m.named_parameters())
            for k, v in m.state_dict().items():
                if k in params and v.dtype.is_floating_point:
                    e[k].mul_(d).add_(v.detach(), alpha=1 - d)
                else:
                    e[k].copy_(v)  # buffers (BN running statistics, counters) follow the live model


def ema_swap(model, use_ema):
    """use_ema=True: keep the live weights aside and load the EMA weights; False: restore the live weights."""
    if not hasattr(model, "_ema"):
        return
    mods = _ema_mods(model)
    if use_ema:
        model._ema_live = [{k: v.detach().clone() for k, v in m.state_dict().items()} for m in mods]
        for m, e in zip(mods, model._ema):
            m.load_state_dict(e)
    elif hasattr(model, "_ema_live"):
        for m, l in zip(mods, model._ema_live):
            m.load_state_dict(l)
        del model._ema_live


# [GM1] / [GM2] training step (default-off; called from SimpleNet._train_discriminator)
def gm_step(model, data_item, img):
    """Returns (loss, true_hinge, fake_hinge, true_feats, fake_feats); the last four only feed the hw2 step stats."""
    m, hub = model.dsc_margin, SRS["huber"]
    if model.hw2["dual_scale_gd"]:  # [GM1] sum of the two branches' unchanged GD losses
        f = model._embed_dual(img)
        P, D, S0 = model.pre_projection, model.discriminator, getattr(model, "_srs", None)
        loss, st, out = 0, {}, None
        try:
            for l in ("2", "3"):
                model.pre_projection, model.discriminator, model._srs = P[l], D[l], model._srs_dual[l]
                o = f[l]
                tf = model.pre_projection(o)
                ff, sel, _ = srs_probes(model, o, image_ids(model, data_item, len(o) // len(img)), tf)
                sc = model.discriminator(torch.cat([tf, ff]))
                ts, fs = sc[:len(tf)], sc[len(tf):]
                loss = loss + graded_loss(model, ts, fs, sel)
                st.update({f"{k}_l{l}": v for k, v in model._srs_stats.items()})
                if out is None:
                    out = (torch.clip(-ts + m, min=0), torch.clip(fs + m, min=0)[sel], tf, ff)
        finally:
            model.pre_projection, model.discriminator, model._srs = P, D, S0
        model._srs_stats = st
        return (loss,) + out
    # [GM2] blob-masked SRS maps; ring = unmasked pixels of the mixed map, trained as normal
    o, ps = model._embed(img, evaluation=False)
    (H, W), B = ps[0], len(img)
    model.discriminator.grid = (H, W)
    tf = model.pre_projection(o)
    _, acc, _ = srs_probes(model, o, image_ids(model, data_item, H * W), tf)
    z, y = model._srs_zall, model._srs_y
    M = _blob_masks(model, B, H, W).reshape(-1)
    om = torch.where(M[:, None], z, o.detach().float())
    lam = model.hw2.get("ring_leak") or 0
    if lam > 0:  # [CL3] ring = unmasked pixels with a masked 8-neighbour: + lam x mean displacement (z - o) of those neighbours
        grid = lambda t: t.view(B, H, W, -1).permute(0, 3, 1, 2)
        cnt = F.avg_pool2d(grid(M[:, None].float()), 3, 1, 1) * 9  # masked pixels in the 3x3 window (centre is 0 for unmasked)
        dsum = F.avg_pool2d(grid((om - o.detach().float()) * M[:, None]), 3, 1, 1) * 9
        flat = lambda t: t.permute(0, 2, 3, 1).reshape(B * H * W, -1)
        ring = ~M & (flat(cnt)[:, 0] > 0)
        om = om + (lam * flat(dsum) / flat(cnt).clamp_min(1)) * ring[:, None]
        model._srs_stats["cl3_ring_frac"] = ring.float().mean().item()
    mf = model.pre_projection(om)
    sc = model.discriminator(torch.cat([tf, mf]))  # grid-aware D: 2B whole maps
    s_true, s_mix = -sc[:len(tf)].squeeze(1), -sc[len(tf):].squeeze(1)
    fsel = M & acc  # accepted SRS fakes only, as GD; rejected (collided) fakes stay in the map without a loss
    n = int(fsel.sum())
    l_true = F.relu(s_true + m).mean()
    l_mn = F.relu(s_mix[~M] + m).mean()
    l_mf = F.huber_loss(s_mix[fsel], m + y[fsel], delta=hub, reduction="sum") / (hub * max(n, 1))
    st = model._srs_stats
    st.update(gm2_mask_frac=M.float().mean().item(), gm2_fake_acc=n / max(int(M.sum()), 1), gm2_mask_miss=float(model._gm2_miss),
              gm2_l_true=l_true.item(), gm2_l_mix_norm=l_mn.item(), gm2_l_mix_fake=l_mf.item(),
              graded_y=y[fsel].mean().item() if n else 0.0, graded_resid=(s_mix[fsel] - m - y[fsel]).abs().mean().item() if n else 0.0)
    return 0.5 * l_true + 0.5 * l_mn + l_mf, F.relu(s_true + m), F.relu(-s_mix[fsel] + m), tf[fsel], mf[fsel]


def _blob_masks(model, B, H, W):
    """[GM2] per image: union of K ~ U{1..3} axis-aligned rectangles with sides ~ U{1..10} placed inside the grid;
    up to 5 draws until the masked fraction is in [0.05, 0.35], else the 5th draw is kept (counted). Own CPU RNG."""
    g = model._srs.setdefault("gen_mask", torch.Generator().manual_seed(SRS["gen_seed"] + 202))
    out, miss = torch.zeros(B, H, W, dtype=torch.bool), 0
    ri = lambda lo, hi: int(torch.randint(lo, hi, (1,), generator=g))
    for b in range(B):
        for _ in range(5):
            mk = torch.zeros(H, W, dtype=torch.bool)
            for _ in range(ri(1, 4)):
                h, w = min(ri(1, 11), H), min(ri(1, 11), W)
                y0, x0 = ri(0, H - h + 1), ri(0, W - w + 1)
                mk[y0:y0 + h, x0:x0 + w] = True
            if 0.05 <= mk.float().mean().item() <= 0.35:
                break
        else:
            miss += 1
        out[b] = mk
    model._gm2_miss = miss
    return out.to(model.device)
