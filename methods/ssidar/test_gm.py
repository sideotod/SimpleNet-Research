# [GM1/GM2] CPU self-check with the real WRN50 SimpleNet: python test_gm.py (run in the project dir)
import torch, torch.nn.functional as F
import backbones, simplenet, synth
dev = torch.device("cpu"); torch.set_num_threads(4)

def build(ps, **hw):
    torch.manual_seed(0)
    bb = backbones.load("wideresnet50"); bb.name, bb.seed = "wideresnet50", None
    net = simplenet.SimpleNet(dev)
    net.load(backbone=bb, layers_to_extract_from=["layer2", "layer3"], device=dev, input_shape=(3, 288, 288),
             pretrain_embed_dimension=1536, target_embed_dimension=1536, patchsize=ps, embedding_size=256, meta_epochs=40,
             aed_meta_epochs=1, gan_epochs=4, noise_std=0.015, dsc_layers=2, dsc_hidden=1024, dsc_margin=0.5, dsc_lr=0.0002,
             auto_noise=0, train_backbone=False, cos_lr=False, pre_proj=1, proj_layer_type=0, mix_noise=1)
    opts = dict(synth="srs", dsc_loss="graded", srs_iso_frac=0.0, graded_target="dist", train_stats=True); opts.update(hw)
    synth.setup(net, **opts)
    return net

torch.manual_seed(1)
imgs = torch.randn(4, 3, 288, 288)
loader = [{"image_path": ["a", "b"], "image": imgs[:2]}, {"image_path": ["c", "d"], "image": imgs[2:]}]
item = loader[0]

# GM1
n1 = build(3, dual_scale_gd=True)
f = n1._embed_dual(imgs[:2]); e = n1._embed(imgs[:2])[0]
assert f["grid2"] == (36, 36) and f["grid3"] == (18, 18) and f["2"].shape == (2 * 1296, 768) and f["3"].shape == (2 * 324, 768)
assert torch.allclose(f["2"], e[:, :768], atol=1e-5), "layer2 branch = first half of the 1536 embedding"
up = F.interpolate(f["3"].reshape(2, 18, 18, 768).permute(0, 3, 1, 2), size=(36, 36), mode="bilinear", align_corners=False).permute(0, 2, 3, 1).reshape(-1, 768)
assert torch.allclose(up, e[:, 768:], atol=1e-4), "layer3 branch = second half before upsampling"
assert isinstance(n1.pre_projection, torch.nn.ModuleDict) and n1.discriminator["2"].body[0][0].out_features == 512
assert {id(p) for p in n1.dsc_opt.param_groups[0]["params"]} == {id(p) for p in n1.discriminator.parameters()}
assert n1.dsc_opt.param_groups[0]["lr"] == 0.0002 and n1.proj_opt.param_groups[0]["lr"] == n1.lr * .1
synth.srs_prepare(n1, loader)
assert set(n1._srs_dual) == {"2", "3"} and n1._srs_dual["2"]["bank"].shape[1] == 768 and "_embed" not in vars(n1)
loss, tl, fl, tf, ff = synth.gm_step(n1, item, imgs[:2])
loss.backward()
assert torch.isfinite(loss) and all(p.grad is not None and p.grad.abs().sum() > 0 for p in list(n1.discriminator.parameters()) + list(n1.pre_projection.parameters()) if p.requires_grad and p.ndim > 1)
assert any(k.endswith("_l3") for k in n1._srs_stats) and any(k.endswith("_l2") for k in n1._srs_stats)
sc, masks, feats = n1._predict(imgs[:2])
assert len(sc) == 2 and masks[0].shape == (288, 288) and all(float(s) > 0 for s in sc)
print(f"GM1 OK: branches = embedding halves (l3 native 18x18), 768->512 heads, per-layer banks r_med2 {n1._srs_dual['2']['r_med']:.3f} r_med3 {n1._srs_dual['3']['r_med']:.3f}, loss {loss.item():.3f}, grads both branches, predict {masks[0].shape}")

# GM2
n2 = build(1, spatial_conv_gd=True)
d = n2.discriminator
assert d.dw.weight.abs().sum() == 0 and any(p is d.dw.weight for p in n2.dsc_opt.param_groups[0]["params"])
x = torch.randn(2 * 1296, 1536); d.grid = (36, 36); d.eval()
plain = d.tail(d.body(x))
assert torch.allclose(d(x), plain, atol=1e-6), "zero-init conv: D starts as the plain MLP"
synth.srs_prepare(n2, loader)
d.train()
loss, tl, fl, tf, ff = synth.gm_step(n2, item, imgs[:2])
st = n2._srs_stats
loss.backward()
assert torch.isfinite(loss) and d.dw.weight.grad is not None and d.dw.weight.grad.abs().sum() > 0, "gradient reaches the conv"
assert 0.0 < st["gm2_mask_frac"] < 0.4 and tf.shape == ff.shape
# the conv really mixes neighbours once non-zero: a change at one pixel moves its 8 neighbours only
with torch.no_grad():
    d.dw.weight.normal_(); d.eval()
    y0 = d(x); x2 = x.clone(); x2[5 * 36 + 5] += 10; y1 = d(x2)
changed = ((y1 - y0).abs() > 1e-6).reshape(2, 36, 36)[0].nonzero().tolist()
assert sorted(changed) == sorted([[r, c] for r in (4, 5, 6) for c in (4, 5, 6)]), changed
torch.nn.init.zeros_(d.dw.weight)
sc, masks, feats = n2._predict(imgs[:2])
assert len(sc) == 2 and masks[0].shape == (288, 288)
m = synth._blob_masks(n2, 200, 36, 36).float().mean((1, 2))
print(f"GM2 OK: zero-init D = MLP, grads reach conv, 3x3 receptive field, loss {loss.item():.3f}, mask frac {st['gm2_mask_frac']:.3f}; 200 masks: in-range {((m >= .05) & (m <= .35)).float().mean():.2f}, mean {m.mean():.3f}, max {m.max():.3f}")

# default path: no GM modules, plain D
n0 = build(3)
assert getattr(n0.discriminator, "dw", None) is None and not isinstance(n0.pre_projection, torch.nn.ModuleDict)
print("ALL GM CHECKS PASSED")
