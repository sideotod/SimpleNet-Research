# [W2] Codex W2 question 2/3 checks on the real WRN50 SimpleNet (CPU): python test_w2.py
import torch, click
from click.testing import CliRunner
import synth
from test_gm import build, loader, item, imgs  # importing re-runs the GM-1/GM-2 checks on this release

def step(n):
    """The standard (non-GM) training branch of SimpleNet._train_discriminator for one batch, graded loss."""
    o = n._embed(imgs[:2], evaluation=False)[0]
    tf = n.pre_projection(o)
    ff, sel, _ = synth.srs_probes(n, o, synth.image_ids(n, item, tf.shape[0] // 2), tf)
    sc = n.discriminator(torch.cat([tf, ff]))
    return synth.graded_loss(n, sc[:len(tf)], sc[len(tf):], sel), sel

nets = {}
for name, hw in (("GD", {}), ("CX1", {"srs_blockmix": 0.5}), ("CX2", {"graded_target": "logdist"})):
    n = build(3, **hw); synth.srs_prepare(n, loader)
    n.pre_projection.train(); n.discriminator.train()
    loss, sel = step(n); loss.backward()
    for part in ("pre_projection", "discriminator"):
        g = [p.grad for p in getattr(n, part).parameters() if p.ndim > 1]
        assert all(x is not None and torch.isfinite(x).all() for x in g) and sum(x.abs().sum() for x in g) > 0, (name, part)
    nets[name] = n
    print(f"{name}: graded loss {loss.item():.4f} finite; accepted {int(sel.sum())}; non-zero finite grads in adapter and discriminator")
# CX2 vs GD: same probes -> same targets up to log1p, order preserved; normal hinge identical for fixed scores
yd, yl = nets["GD"]._srs_y, nets["CX2"]._srs_y
assert torch.allclose(yl, torch.log1p(yd))
idx = torch.argsort(yd); assert (yl[idx][1:] >= yl[idx][:-1]).all(), "log target order differs"
t = torch.randn(64, 1)
res = []
for name in ("GD", "CX2"):
    ts = t.clone().requires_grad_(True)
    l = synth.graded_loss(nets[name], ts, torch.zeros(len(yd), 1), torch.zeros(len(yd), dtype=torch.bool))
    l.backward(); res.append((l.detach(), ts.grad))
assert torch.equal(res[0][0], res[1][0]) and torch.equal(res[0][1], res[1][1])
print(f"CX2: targets = log1p(GD targets) on {len(yd)} probes, order preserved; normal hinge value and gradient identical to GD for fixed scores")
# click: a repeated single-value option keeps the last value (run_q / smoke.sh pass --graded_target dist, then the request's value)
@click.command()
@click.option("--graded_target", type=click.Choice(["amp", "dist", "excess", "shuf", "dense", "logdist"]), default="excess")
def cli(graded_target): click.echo(graded_target)
out = CliRunner().invoke(cli, ["--graded_target", "dist", "--graded_target", "logdist"]).output.strip()
assert out == "logdist", out
print(f"click {click.__version__}: '--graded_target dist --graded_target logdist' parses to {out}")
print("ALL W2 CHECKS PASSED")
