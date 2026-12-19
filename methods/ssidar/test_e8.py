"""[E8] self-check: local charts, chart directions, the reliability gate and the normal-tangent term (CPU, tiny sizes)."""
import types, torch, synth
from torch import nn
torch.manual_seed(0)
D, n_img, per = 64, 40, 16

# charts: bank on a 3-d affine subspace (+ tiny noise) -> rank 3, orthonormal, spans the subspace
B = torch.linalg.qr(torch.randn(D, 3))[0]
c0 = torch.randn(D)
bank = c0 + torch.randn(n_img * per, 3) @ B.T + 1e-4 * torch.randn(n_img * per, D)
bank_img = torch.arange(n_img).repeat_interleave(per)
r90 = (synth._charts(bank, bank_img, k=32, var=0.9, rmax=8)[1].float().norm(dim=1) > 0.5).sum(1)
assert ((r90 >= 1) & (r90 <= 3)).all(), r90.unique()  # 90% of local variance may need fewer than 3 PCs
mu, T = synth._charts(bank, bank_img, k=32, var=0.999, rmax=8)
T = T.float()
rank = (T.norm(dim=1) > 0.5).sum(1)
assert (rank == 3).all(), rank.unique()  # noise directions never enter
G = T.transpose(1, 2) @ T
assert torch.allclose(G[:, :3, :3], torch.eye(3).expand(len(T), 3, 3), atol=1e-2)
v = torch.randn(D) @ B @ B.T
assert ((torch.einsum("ndj,d->nj", T, v).norm(dim=1) - v.norm()).abs() < 1e-2 * v.norm()).all()
print("charts ok")

# tiny SimpleNet-shaped student
class Proj(nn.Module):
    def __init__(s):
        super().__init__(); s.layers = nn.ModuleList([nn.Linear(D, D, bias=False)])
    def forward(s, x):
        return s.layers[0](x)
class Dsc(nn.Module):
    def __init__(s):
        super().__init__()
        s.body = nn.ModuleList([nn.Sequential(nn.Linear(D, 32), nn.BatchNorm1d(32), nn.LeakyReLU(0.2))])
        s.tail = nn.Linear(32, 1, bias=False)
model = types.SimpleNamespace(pre_projection=Proj(), discriminator=Dsc(), dsc_margin=0.5, _srs_stats={},
                              hw2=dict(synth.DEFAULTS, srs_iso_frac=0, graded_grad=0.3, graded_grad_mode="tangential", train_stats=True))
model.discriminator.body[0][1].running_var.fill_(2.0)
N = 64
z = torch.randn(N, D) * 2
zi = torch.randint(0, len(bank), (N,))
u = nn.functional.normalize(z - bank[zi], dim=1)
model._srs = dict(r_med=torch.tensor(1.7), chart_mu=mu, chart_T=T.half())
model._srs_z, model._srs_u, model._srs_zi = z, u, zi
sel = torch.ones(N, dtype=torch.bool)
k = round(N * model.hw2["graded_grad_frac"])

def ref(w, target):  # independent recomputation of grad_loss on the same sample
    g = torch.Generator().manual_seed(synth.SRS["gen_seed"] + 2)
    idx = torch.arange(N)[torch.randperm(N, generator=g)[:k]]
    x = z[idx].clone().requires_grad_(True)
    gx, = torch.autograd.grad(synth._score_fixed_bn(model, x).sum(), x)
    return (synth.sobolev_parts(1.7 * gx, target[idx], "tangential") * w[idx]).sum() / k, idx

# knn mode, no gate == old mean
model._srs_w = torch.ones(N)
model._srs.pop("gen_grad", None)
l1 = synth.grad_loss(model, sel)
r1, _ = ref(torch.ones(N), u)
assert torch.allclose(l1, r1, atol=1e-6) and model._srs_stats["grad_w"] == 1.0
# gate: zeroed fakes drop out, divisor stays k
w = (torch.arange(N) % 2).float()
model._srs_w = w
model._srs.pop("gen_grad", None)
l2 = synth.grad_loss(model, sel)
r2, idx = ref(w, u)
assert torch.allclose(l2, r2, atol=1e-6) and abs(model._srs_stats["grad_w"] - w[idx].mean().item()) < 1e-9
print("gate ok")

# chart direction: off-chart part of z - mu, unit, orthogonal to the chart
model.hw2["graded_dir"] = "chart"
model._srs_w = torch.ones(N)
model._srs.pop("gen_grad", None)
synth.grad_loss(model, sel)
r = z - mu[zi]
Tz = T[zi]
rp = r - torch.einsum("ndj,nj->nd", Tz, torch.einsum("ndj,nd->nj", Tz, r))
vt = nn.functional.normalize(rp, dim=1)
assert torch.einsum("nd,ndj->nj", vt, Tz).abs().max() < 1e-2
model._srs.pop("gen_grad", None)
l3 = synth.grad_loss(model, sel)
r3, _ = ref(torch.ones(N), vt)
assert torch.allclose(l3, r3, atol=1e-4), (l3, r3)
print("chart dir ok")

# normal-tangent term: |T^T r_med grad_x s|^2 at the chart of each normal's NN patch; gradient flows to the student
model.hw2.update(graded_dir="knn", graded_normal_tan=0.03)
o = torch.randn(N, D)
ni = torch.randint(0, len(bank), (N,))
model._srs_o, model._srs_ni = o, ni
ln = synth.normal_tan_loss(model)
g = torch.Generator().manual_seed(synth.SRS["gen_seed"] + 3)
idx = torch.randperm(N, generator=g)[:k]
x = o[idx].clone().requires_grad_(True)
gx, = torch.autograd.grad(synth._score_fixed_bn(model, x).sum(), x)
assert torch.allclose(ln, (torch.einsum("nd,ndj->nj", 1.7 * gx, T[ni[idx]]) ** 2).sum(1).mean(), rtol=1e-3)
pg = torch.autograd.grad(ln, model.discriminator.tail.weight)[0]
assert pg.abs().sum() > 0
print("normal tangent ok")

# end to end through graded_loss (hinge + Huber + gradient term + normal term + push stats)
model._srs_w = torch.ones(N)
model._srs_y = torch.rand(N)
ts, fs = (-synth._score_fixed_bn(model, o))[:, None], (-synth._score_fixed_bn(model, z))[:, None]  # D outputs, s = -D
model._srs.pop("gen_grad", None); model._srs.pop("gen_ntan", None)
L = synth.graded_loss(model, ts, fs, sel)
st = model._srs_stats
assert L.dim() == 0 and torch.isfinite(L) and st["ntan_push"] > 0 and st["grad_push_ratio"] > 0
print("graded_loss ok", {k: round(st[k], 3) for k in ("grad_cos", "grad_w", "ntan", "ntan_frac", "ntan_push", "grad_push_ratio")})
