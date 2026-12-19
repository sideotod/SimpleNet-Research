# [CX1/CX2/GM3] CPU self-check: python test_w1.py <dir with new synth.py> <dir with pre-W1 synth_old.py>
import sys, types, torch
sys.path.insert(0, sys.argv[1]); sys.path.insert(1, sys.argv[2])
import synth, synth_old
D, P, NIMG = 1536, 40, 12
torch.manual_seed(0)
IMG = [torch.cat([2.0 * torch.randn(P, D // 2), 0.5 * torch.randn(P, D // 2)], 1) for _ in range(NIMG)]  # layer2 half noisier

def mk(mod, **hw):
    m = types.SimpleNamespace(device=torch.device("cpu"), pre_proj=1, layers_to_extract_from=["layer2", "layer3"], mix_noise=1, noise_std=0.015)
    torch.manual_seed(1); m.pre_projection = torch.nn.Linear(D, D)
    def _embed(x, evaluation=False, **k):
        o = x.reshape(-1, D)
        return (o * m._lio_scale if getattr(m, "_lio_scale", None) is not None else o), None
    m._embed = _embed
    base = dict(synth="srs", dsc_loss="graded", srs_iso_frac=0.0, graded_target="dist", train_stats=True)
    base.update(hw); mod.setup(m, **base)
    loader = [{"image_path": [f"i{2*b}", f"i{2*b+1}"], "image": torch.stack(IMG[2 * b:2 * b + 2])} for b in range(NIMG // 2)]
    mod.srs_prepare(m, loader)
    return m

def batch(m):
    o = torch.cat([m._embed(torch.stack(IMG[:2]))[0]])
    ids = torch.tensor([m._srs["path2id"][p] for p in ("i0", "i1")]).repeat_interleave(P)
    return o, ids

# 1. default-off: identical fakes, accept mask, targets and generator state to the pre-W1 implementation
a, b = mk(synth), mk(synth_old)
oa, ia = batch(a); ob, ib = batch(b)
fa, aa, ka = synth.srs_probes(a, oa, ia); fb, ab, kb = synth_old.srs_probes(b, ob, ib)
assert torch.equal(fa, fb) and torch.equal(aa, ab) and torch.equal(ka, kb) and torch.equal(a._srs_y, b._srs_y)
assert torch.equal(a._srs["gen"].get_state(), b._srs["gen"].get_state()) and "gen_block" not in a._srs
assert getattr(a, "_lio_scale", None) is None
print("1 OK default-off identical to pre-W1 (fakes, accept, targets, RNG state)")

# 2-4. CX1: block masking, norm, fallback, recomputed NN/accept/target from the modified z, untouched half, G(z)
c = mk(synth, srs_blockmix=0.5)
oc, ic = batch(c)
z_seen = {}
orig_pp = c.pre_projection
class Spy(torch.nn.Module):
    def forward(self, x):
        z_seen.setdefault("z", x); return orig_pp(x)
c.pre_projection = Spy()
true = orig_pp(oc)
fc, ac, kc = synth.srs_probes(c, oc, ic, true_feats=true)
z = z_seen["z"]; delta = z - oc; h = D // 2
st = c._srs_stats
# replay the original joint displacement with the main generator to compare norms
ref = mk(synth); fr, ar, kr = synth.srs_probes(ref, *batch(ref)); 
rz = {}
class Spy2(torch.nn.Module):
    def forward(self, x):
        rz.setdefault("z", x); return orig_pp(x)
ref2 = mk(synth); ref2.pre_projection = Spy2(); synth.srs_probes(ref2, *batch(ref2), true_feats=true)
d0 = rz["z"] - oc  # the joint displacement CX1 started from (same main RNG stream)
l2only = (delta[:, h:].abs().max(1).values == 0) & (delta[:, :h].abs().max(1).values > 0)
l3only = (delta[:, :h].abs().max(1).values == 0) & (delta[:, h:].abs().max(1).values > 0)
joint = ~(l2only | l3only)
assert torch.allclose(delta[joint], d0[joint]), "joint displacements unchanged"
assert torch.allclose(delta.norm(dim=1), d0.norm(dim=1), rtol=1e-5), "block probes keep the original full norm"
assert torch.allclose(z[l2only][:, h:], oc[l2only][:, h:]) and torch.allclose(z[l3only][:, :h], oc[l3only][:, :h]), "untouched half = frozen o"
assert st["blk_l2_att"] == l2only.sum().item() and st["blk_l3_att"] == l3only.sum().item() and st["blk_joint_att"] == joint.sum().item()
assert 0.3 < (l2only | l3only).float().mean() < 0.7 and st["blk_fallback"] == 0
dz, _ = synth._nn(z, ic, c._srs["bank"], c._srs["bank_img"]); nd, _ = synth._nn(oc, ic, c._srs["bank"], c._srs["bank_img"])
assert torch.allclose(c._srs_y, dz / c._srs["r_med"]) and torch.equal(ac, dz >= synth.SRS["coll"] * nd), "targets/accept from the modified z"
assert torch.allclose(fc, orig_pp(z)), "D sees G(z)"
assert torch.equal(c._srs["gen"].get_state(), ref2._srs["gen"].get_state()), "main synthesis RNG stream untouched"
fc.sum().backward(); assert orig_pp.weight.grad is not None and orig_pp.weight.grad.abs().sum() > 0, "gradient reaches the adapter"
assert abs(st["blk_l2_ysum"] - c._srs_y[l2only & ac].sum().item()) < 1e-3
# leave-image-out still holds: NN of probes from image 0 never lands in image 0
_, zi = synth._nn(z, ic, c._srs["bank"], c._srs["bank_img"]); assert not (c._srs["bank_img"][zi] == ic).any()
# forced fallback: a displacement whose kept block is all zero keeps the joint displacement
f = mk(synth, srs_blockmix=1.0); of, ifd = batch(f)
of2 = of.clone()
fz = {}
class Spy3(torch.nn.Module):
    def forward(self, x):
        fz.setdefault("z", x); return orig_pp(x)
f.pre_projection = Spy3()
f._srs["bank"] = f._srs["bank"].clone(); f._srs["bank"][:, :h] = 0; f._srs["R"][:, :h] = 0  # layer2 residuals all zero
of2[:, :h] = 0
synth.srs_probes(f, of2, ifd, true_feats=orig_pp(of2))
assert f._srs_stats["blk_fallback"] > 0 and f._srs_stats["blk_l2_att"] == 0
print(f"2-4 OK CX1: block zero, norm kept, joint unchanged, untouched half = o, targets/accept recomputed from z, G(z), grads, LOO; fallback {f._srs_stats['blk_fallback']:.0f}")
print("   stats:", {k: round(v, 2) for k, v in st.items() if k.startswith("blk")})

# 5. CX2: same probes and accept as GD, target = log1p(dist target)
g, gd = mk(synth, graded_target="logdist"), mk(synth)
fg, ag_, _ = synth.srs_probes(g, *batch(g)); fd, ad, _ = synth.srs_probes(gd, *batch(gd))
assert torch.equal(fg, fd) and torch.equal(ag_, ad) and torch.allclose(g._srs_y, torch.log1p(gd._srs_y))
assert (g._srs_y >= 0).all() and torch.isfinite(g._srs_y).all()
print("5 OK CX2: identical probes/accept, target = log1p(dist), finite, >= 0")

# GM3: radii whitened, normalisation, scale applied by _embed after srs_prepare
w = mk(synth, layer_lio_norm=True)
sc = w._lio_scale; s2, s3 = sc[0].item(), sc[-1].item()
assert abs(0.5 * (s2 ** 2 + s3 ** 2) - 1) < 1e-5 and s2 < s3, (s2, s3)
B = w._srs["bank"]; img = w._srs["bank_img"]
r2 = synth._nn(B[:, :h].contiguous(), img, B[:, :h].contiguous(), img)[0].median(); r3 = synth._nn(B[:, h:].contiguous(), img, B[:, h:].contiguous(), img)[0].median()
assert abs(r2.item() / r3.item() - 1) < 1e-3, (r2, r3)
ow, _ = batch(w); assert torch.allclose(ow, torch.cat([IMG[0], IMG[1]]) * sc)
print(f"GM3 OK: s2 {s2:.3f} s3 {s3:.3f}, whitened half radii {r2.item():.3f} = {r3.item():.3f}, _embed applies the scale")
print("ALL W1 CHECKS PASSED")
