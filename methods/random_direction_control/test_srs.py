"""[E1] unit checks for SRS: leave-image-out NN, acceptance rate, gradients into pre_projection."""
import torch, synth

torch.manual_seed(0)
dev = torch.device("cuda")
# 1. leave-image-out NN never returns same-image entries, matches brute force
bank = torch.randn(3000, 1536, device=dev)
bimg = torch.arange(3000, device=dev) // 64
q = bank[:500] + 0.01 * torch.randn(500, 1536, device=dev)
qimg = bimg[:500]
d, i = synth._nn(q, qimg, bank, bimg)
assert (bimg[i] != qimg).all(), "same-image NN returned"
bf = torch.cdist(q.double(), bank.double()); bf[qimg[:, None] == bimg[None]] = float("inf")
assert (bf.argmin(1) == i).float().mean() > 0.999 and (bf.min(1).values.float() - d).abs().max() < 1e-2
print("NN ok: no same-image hits, max |dist err| = %.2e" % (bf.min(1).values.float() - d).abs().max())


# 2. probes: acceptance, kinds, gradients (tiny fake model)
class M:  # minimal stand-in with the attributes srs_probes uses
    pass

m = M()
m.device, m.mix_noise, m.noise_std, m.pre_proj = dev, 1, 0.015, 1
m.pre_projection = torch.nn.Linear(1536, 1536, bias=False).to(dev)
m.hw2 = dict(srs_iso_frac=None)
imgs = 100
o_all = torch.randn(imgs * 64, 1536, device=dev)
oimg = torch.arange(imgs * 64, device=dev) // 64
R = o_all - o_all[synth._nn(o_all, oimg, o_all, oimg)[1]]
m._srs = dict(bank=o_all, bank_img=oimg, R=R, Rn=R.norm(dim=1), gen=torch.Generator(device=dev).manual_seed(1))
o = o_all[:3136] + 0.1 * torch.randn(3136, 1536, device=dev)
ids = torch.arange(3136, device=dev) // 784 + 1000  # batch images not in the bank
for iso in (None, 0.0):
    m.hw2["srs_iso_frac"] = iso
    tf = m.pre_projection(o)
    fake, acc, kind = synth.srs_probes(m, o, ids, tf)
    print("iso", iso, "kinds", [(kind == k).float().mean().item() for k in range(3)], {k: round(v, 3) for k, v in m._srs_stats.items()})
    assert fake.shape == tf.shape and (kind != 2).any()
    m.pre_projection.zero_grad()
    # gradient from the SRS branch only, then from the isotropic branch only
    for name, mask in (("srs", kind != 2), ("iso", kind == 2)):
        if not mask.any():
            continue
        m.pre_projection.zero_grad()
        (fake[mask & acc].sum() + 0 * tf.sum()).backward(retain_graph=True)
        g = m.pre_projection.weight.grad
        print("  grad via", name, "branch:", None if g is None else g.norm().item())
        assert g is not None and g.norm() > 0
    m.pre_projection.zero_grad()
    tf.sum().backward()
    assert m.pre_projection.weight.grad.norm() > 0
print("OK")
