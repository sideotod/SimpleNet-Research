# [CL3] CPU self-check with the real WRN50 SimpleNet (run in the project dir)
import torch, torch.nn.functional as F
import synth
from test_gm import build, loader, item, imgs  # reuses test_gm's builder (runs its checks first)
n = build(3, spatial_conv_gd=True, ring_leak=0.3)
synth.srs_prepare(n, loader)
calls = []
P = n.pre_projection
class Spy(torch.nn.Module):
    def __init__(s): super().__init__(); s.p = P
    def forward(s, x): calls.append(x.detach().clone()); return s.p(x)
n.pre_projection = Spy()
masks = []
orig = synth._blob_masks
synth._blob_masks = lambda *a: masks.append(orig(*a)) or masks[-1]
loss, *_ = synth.gm_step(n, item, imgs[:2])
o, om, M = calls[0], calls[2], masks[0].reshape(-1)  # P(o), P(z) inside srs_probes, P(mixed map)
z = n._srs_zall
B, H, W = 2, 36, 36
Mg = masks[0]
ring_ref = torch.zeros(B, H, W, dtype=torch.bool); exp = o.clone()
for b in range(B):
    for r in range(H):
        for c in range(W):
            if Mg[b, r, c]: continue
            nb = [(rr, cc) for rr in range(r - 1, r + 2) for cc in range(c - 1, c + 2) if 0 <= rr < H and 0 <= cc < W and Mg[b, rr, cc]]
            if nb:
                ring_ref[b, r, c] = True
                i = b * H * W + r * W + c
                exp[i] = o[i] + 0.3 * torch.stack([z[b * H * W + rr * W + cc] - o[b * H * W + rr * W + cc] for rr, cc in nb]).mean(0)
exp[M] = z[M]
assert torch.allclose(om, exp, atol=1e-4), (om - exp).abs().max()
assert abs(n._srs_stats["cl3_ring_frac"] - ring_ref.float().mean().item()) < 1e-6 and torch.isfinite(loss)
print(f"CL3 OK: masked = z, ring ({ring_ref.float().mean():.3f} of pixels) = o + 0.3 x mean neighbour displacement, others = o; loss {loss.item():.3f}")
