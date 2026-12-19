import torch, synth
dev = torch.device("cuda"); torch.manual_seed(0)
class M: pass
def run(mode):
    m = M(); m.device, m.mix_noise, m.noise_std, m.pre_proj = dev, 1, 0.015, 1
    m.pre_projection = torch.nn.Identity(); m.hw2 = dict(srs_iso_frac=None, srs_dir=mode)
    g = torch.Generator(device=dev).manual_seed(5)
    bank = torch.randn(6400, 1536, device=dev, generator=g); bi = torch.arange(6400, device=dev)//64
    R = bank - bank[synth._nn(bank, bi, bank, bi)[1]]
    m._srs = dict(bank=bank, bank_img=bi, R=R, Rn=R.norm(dim=1), gen=torch.Generator(device=dev).manual_seed(1))
    o = bank[:3136] + 0.1*torch.randn(3136,1536,device=dev, generator=g); ids = torch.arange(3136, device=dev)//784+1000
    f, acc, k = synth.srs_probes(m, o, ids, o)
    return (f-o).norm(dim=1), acc, k, m._srs_stats, ((f-o)*0).sum()
a, aa, ka, sa, _ = run("residual"); b, ab, kb, sb, _ = run("random")
s = ka != 2
print("kinds equal", bool((ka==kb).all()), "max |norm diff| (srs rows)", (a[s]-b[s]).abs().max().item())
print("accept residual", {k:round(v,3) for k,v in sa.items() if "accept" in k}); print("accept random  ", {k:round(v,3) for k,v in sb.items() if "accept" in k})
