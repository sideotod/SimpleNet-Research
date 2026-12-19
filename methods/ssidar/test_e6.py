"""[E6] self-check: radial + tangential gradients add up to the Sobolev gradient 2(a-u)."""
import torch, synth
torch.manual_seed(0)
u = torch.nn.functional.normalize(torch.randn(64, 1536, dtype=torch.float64), dim=1)
a = (torch.randn(64, 1536, dtype=torch.float64) * 3).requires_grad_(True)
g = {m: torch.autograd.grad(synth.sobolev_parts(a, u, m).sum(), a)[0] for m in ("sobolev", "radial", "tangential")}
assert torch.allclose(g["sobolev"], 2 * (a - u))
assert torch.allclose(g["radial"] + g["tangential"], g["sobolev"])
ah = a / a.norm(dim=1, keepdim=True)
assert (g["tangential"] * ah).sum(1).abs().max() < 1e-9  # tangential part does not change |a|
print("ok")
# [E7b] ray: gradient is 2b (b = off-u part) where p > 0, so it never pushes the slope along u
p = (a * u).sum(1, keepdim=True)
gr = torch.autograd.grad(synth.sobolev_parts(a, u, "ray").sum(), a)[0]
pos = p.squeeze(1) > 0
assert torch.allclose(gr[pos], 2 * (a - p * u)[pos])
assert (gr[pos] * u[pos]).sum(1).abs().max() < 1e-9
assert torch.allclose(synth.sobolev_parts(a, u, "ray")[pos] + (p[pos].squeeze(1) - 1) ** 2, synth.sobolev_parts(a, u, "sobolev")[pos])  # |a-u|^2 = |b|^2 + (p-1)^2
print("ray ok")
