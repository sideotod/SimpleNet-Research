"""E0 diagnostics (M1-M6) for SimpleNet baseline checkpoints. No training. Seed 0."""
import argparse, glob, json, os, re, time
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import evaluate as E

RUN = os.path.expanduser("~/Projects/SimpleNet/results/MVTecAD_Results/simplenet_mvtec_paper/baseline/models/0")
DATA = os.path.expanduser("~/datasets/MVTec_ad")
OUT = "results_e0"
BANDS = [(0, 16), (16, 64), (64, 256), (256, 1024), (1024, 1536)]
BNAME = ["1-16", "17-64", "65-256", "257-1024", "1025-1536"]
SIG = 0.015
TS = sorted(set([round(0.1 * i, 2) for i in range(31)] + [0.59]))
dev = torch.device("cuda")
G = torch.Generator(device=dev)


def f(x):
    return float(x)


# ------------------------------------------------------------------ helpers
@torch.no_grad()
def adapt(net, x, chunk=16384):
    return torch.cat([net.pre_projection(x[i:i + chunk]) for i in range(0, len(x), chunk)])


@torch.no_grad()
def Dval(net, q, chunk=16384):
    return torch.cat([net.discriminator(q[i:i + chunk]).squeeze(1) for i in range(0, len(q), chunk)])


def grad_D(net, q, chunk=4096):
    gs = []
    for i in range(0, len(q), chunk):
        x = q[i:i + chunk].detach().clone().requires_grad_(True)
        g, = torch.autograd.grad(net.discriminator(x).sum(), x)
        gs.append(g)
    return torch.cat(gs)


@torch.no_grad()
def cov_eig(x, chunk=32768):
    s = torch.zeros(x.shape[1], dtype=torch.float64, device=dev)
    ss = torch.zeros(x.shape[1], x.shape[1], dtype=torch.float64, device=dev)
    for i in range(0, len(x), chunk):
        c = x[i:i + chunk].double()
        s += c.sum(0)
        ss += c.T @ c
    n = len(x)
    m = s / n
    cov = ss / n - torch.outer(m, m)
    lam, V = torch.linalg.eigh(cov.cpu())
    lam, V = lam.flip(0).clamp_min(0), V.flip(1)
    return lam.numpy(), V.float().to(dev)


def spectrum(lam):
    cum = np.cumsum(lam) / lam.sum()
    return {"participation_ratio": f(lam.sum() ** 2 / (lam ** 2).sum()),
            "k90": int(np.searchsorted(cum, 0.90) + 1), "k99": int(np.searchsorted(cum, 0.99) + 1),
            "n_below_sigma2": int((lam < SIG ** 2).sum()), "total_var": f(lam.sum()),
            "eig_at_16": f(lam[15]), "eig_at_64": f(lam[63]), "eig_at_256": f(lam[255]), "eig_at_1024": f(lam[1023])}


@torch.no_grad()
def band_frac(v, V):
    c = (v @ V) ** 2
    tot = c.sum(1, keepdim=True) + 1e-30
    return [f((c[:, a:b].sum(1, keepdim=True) / tot).mean()) for a, b in BANDS]


def nn_search(q, bank, bank_img=None, q_img=None, chunk=2048):
    d_out, i_out = [], []
    for s in range(0, len(q), chunk):
        d = torch.cdist(q[s:s + chunk], bank)
        if bank_img is not None:
            d[q_img[s:s + chunk, None] == bank_img[None, :]] = float("inf")
        m = d.min(1)
        d_out.append(m.values)
        i_out.append(m.indices)
    return torch.cat(d_out), torch.cat(i_out)


def unit(x):
    return x / x.norm(dim=1, keepdim=True)


def ms(x):
    return {"mean": f(x.mean()), "std": f(x.std())}


# ------------------------------------------------------------------ data
@torch.no_grad()
def extract(net, loader, with_mask):
    feats, fr, anom = [], [], []
    for b in loader:
        ft, shp = net._embed(b["image"].to(torch.float).to(dev), provide_patch_shapes=True, evaluation=True)
        assert tuple(shp[0]) == (28, 28), shp
        feats.append(ft)
        anom += b["is_anomaly"].tolist()
        if with_mask:
            fr.append(F.adaptive_avg_pool2d(b["mask"].float(), 28).reshape(len(ft) // 784, -1).to(dev))
    return torch.cat(feats), (torch.cat(fr) if with_mask else None), torch.tensor(anom, device=dev)


def img_auroc(net, F_te, anom):
    with torch.no_grad():
        s = -Dval(net, adapt(net, F_te)).reshape(len(anom), -1).max(1).values
    return f(roc_auc_score(anom.cpu().numpy(), s.cpu().numpy()))


# ------------------------------------------------------------------ per class
def run_class(cls, with_m6):
    t0 = time.time()
    torch.manual_seed(0)
    rng = np.random.RandomState(0)
    G.manual_seed(0)
    net = E.build_net(dev, 224)
    cdir = f"{RUN}/mvtec_{cls}"
    E.load_ckpt(net, f"{cdir}/last.pth")
    net.pre_projection.eval()
    net.discriminator.eval()
    args = SimpleNamespace(resize=256, imagesize=224, seed=0, dataset="mvtec", data=DATA, batch_size=16, workers=4)
    train_ds, test_ds, trl, tel = E.build_data(args, cls)
    F_tr, _, _ = extract(net, trl, False)
    F_te, frac, anom = extract(net, tel, True)
    n_tr_img, n_te_img = len(F_tr) // 784, len(F_te) // 784
    Q_tr = adapt(net, F_tr)
    Q_te = adapt(net, F_te)
    D_te = Dval(net, Q_te)
    frac = frac.reshape(-1)
    te_img = torch.arange(len(Q_te), device=dev) // 784
    is_normal = anom[te_img] == 0
    is_defect = (anom[te_img] == 1) & (frac >= 0.5)
    tr_img = torch.arange(len(Q_tr), device=dev) // 784

    # bank (64/img) and 4000-patch pool
    bidx = np.concatenate([i * 784 + rng.choice(784, 64, replace=False) for i in range(n_tr_img)])
    bidx_t = torch.from_numpy(bidx).to(dev)
    bank, bank_img = Q_tr[bidx_t], tr_img[bidx_t]
    pool = torch.from_numpy(np.sort(rng.choice(len(Q_tr), 4000, replace=False))).to(dev)
    Qp = Q_tr[pool]
    res = {"class": cls, "n_train_img": n_tr_img, "n_test_img": n_te_img, "n_bank": len(bank),
           "n_normal_patch": int(is_normal.sum()), "n_defect_patch": int(is_defect.sum())}

    # ---- M1
    lam_q, V = cov_eig(Q_tr)
    lam_f, _ = cov_eig(F_tr)
    res["M1"] = {"adapter_q": spectrum(lam_q), "backbone_feats": spectrum(lam_f)}

    # ---- NN / deviations
    nn_te, nn_idx = nn_search(Q_te, bank)
    delta_def = Q_te[is_defect] - bank[nn_idx[is_defect]]
    delta_nor = Q_te[is_normal] - bank[nn_idx[is_normal]]

    # ---- M2
    eps = torch.randn(4000, 1536, device=dev, generator=G) * SIG
    gi = torch.where(is_normal)[0]
    gi = gi[torch.from_numpy(rng.choice(len(gi), 2000, replace=False)).to(dev)]
    di = torch.where(is_defect)[0]
    di = di[torch.from_numpy(rng.choice(len(di), min(2000, len(di)), replace=False)).to(dev)]
    eps_s = torch.randn(2000, 1536, device=dev, generator=G) * SIG
    S = Qp[:2000] + eps_s
    g_nor, g_def, g_syn = grad_D(net, Q_te[gi]), grad_D(net, Q_te[di]), grad_D(net, S)
    res["M2"] = {"bands": BNAME,
                 "frac_isotropic_noise": band_frac(eps, V),
                 "frac_defect_delta": band_frac(delta_def, V),
                 "frac_normal_test_delta": band_frac(delta_nor, V),
                 "frac_grad_normal_test": band_frac(g_nor, V),
                 "frac_grad_defect": band_frac(g_def, V),
                 "frac_grad_synthetic": band_frac(g_syn, V),
                 "noise_var_over_mean_lambda": [f(SIG ** 2 / lam_q[a:b].mean()) for a, b in BANDS],
                 "median_norm_defect_delta": f(delta_def.norm(dim=1).median()),
                 "median_norm_normal_delta": f(delta_nor.norm(dim=1).median())}

    # ---- M3
    k99 = res["M1"]["adapter_q"]["k99"]
    Vh = V[:, :k99]
    head = (eps @ Vh) @ Vh.T
    sc = {"q": -Dval(net, Qp), "q+eps": -Dval(net, Qp + eps), "q+P_head eps": -Dval(net, Qp + head),
          "q+P_tail eps": -Dval(net, Qp + eps - head)}
    res["M3"] = {"k99": k99, **{k: ms(v) for k, v in sc.items()},
                 "normal_test_mean_s": f((-D_te[is_normal]).mean()), "defect_test_mean_s": f((-D_te[is_defect]).mean()),
                 "norm_head_eps_mean": f(head.norm(dim=1).mean()), "norm_tail_eps_mean": f((eps - head).norm(dim=1).mean())}

    # ---- M4
    base = Q_te[gi]
    dirs = {"isotropic": unit(torch.randn(2000, 1536, device=dev, generator=G)),
            "top64": unit(torch.randn(2000, 64, device=dev, generator=G) @ V[:, :64].T),
            "tail257-1536": unit(torch.randn(2000, 1280, device=dev, generator=G) @ V[:, 256:].T),
            "defect_delta": unit(delta_def[torch.randint(len(delta_def), (2000,), device=dev, generator=G)])}
    curves = {}
    for name, u in dirs.items():
        m, sd = [], []
        for t in TS:
            s = -Dval(net, base + t * u)
            m.append(f(s.mean())); sd.append(f(s.std()))
        curves[name] = {"t": TS, "mean": m, "std": sd}
    res["M4"] = {"curves": curves,
                 "at_t": {n: {str(t): c["mean"][TS.index(t)] for t in (0.3, 0.59, 1.0, 2.0)} for n, c in curves.items()}}
    fig, ax = plt.subplots(figsize=(6, 4))
    for n, c in curves.items():
        ax.plot(c["t"], c["mean"], label=n)
        ax.fill_between(c["t"], np.array(c["mean"]) - c["std"], np.array(c["mean"]) + c["std"], alpha=0.12)
    ax.axvline(0.59, c="gray", ls=":")
    ax.set_xlabel("t (L2 step in adapter space)"); ax.set_ylabel("s = -D"); ax.set_title(f"{cls}: response curves")
    ax.legend(); fig.tight_layout(); fig.savefig(f"{OUT}/{cls}_M4.png", dpi=150); plt.close(fig)

    # ---- M5
    s_te = (-D_te).cpu().numpy(); d_te = nn_te.cpu().numpy()
    nm, df = is_normal.cpu().numpy(), is_defect.cpu().numpy()
    sp = lambda m: f(spearmanr(s_te[m], d_te[m])[0])
    nn_syn, _ = nn_search(S, bank, bank_img, tr_img[pool[:2000]])
    s_syn = -Dval(net, S)
    gn = lambda g: f(g.norm(dim=1).median())
    res["M5"] = {"spearman_all": sp(np.ones_like(nm)), "spearman_defect": sp(df), "spearman_normal": sp(nm),
                 "median_grad_norm": {"normal": gn(g_nor), "defect": gn(g_def), "synthetic": gn(g_syn)},
                 "synthetic_mean_nn_dist": f(nn_syn.mean()), "synthetic_mean_s": f(s_syn.mean()),
                 "normal_mean_nn_dist": f(d_te[nm].mean()), "defect_mean_nn_dist": f(d_te[df].mean())}
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ni = rng.choice(np.where(nm)[0], min(5000, nm.sum()), replace=False)
    dj = rng.choice(np.where(df)[0], min(5000, df.sum()), replace=False)
    ax.scatter(d_te[ni], s_te[ni], s=3, alpha=0.3, label="normal test")
    ax.scatter(d_te[dj], s_te[dj], s=3, alpha=0.3, label="defect test")
    ax.scatter(nn_syn.cpu(), s_syn.cpu(), s=3, alpha=0.3, label="synthetic q+eps")
    ax.set_xlabel("NN distance to bank"); ax.set_ylabel("s = -D"); ax.set_title(f"{cls}: score vs NN distance")
    ax.legend(markerscale=4); fig.tight_layout(); fig.savefig(f"{OUT}/{cls}_M5.png", dpi=150); plt.close(fig)

    # ---- M6
    if with_m6:
        res["M6"] = m6(net, cdir, F_tr, F_te, anom, gi, di, pool, rng)
        E.load_ckpt(net, f"{cdir}/last.pth")
    res["wall_s"] = time.time() - t0
    json.dump(res, open(f"{OUT}/{cls}.json", "w"), indent=1)
    return res


def m6(net, cdir, F_tr, F_te, anom, gi, di, pool, rng):
    ld = lambda p: torch.load(p, map_location="cpu")
    pairs = []
    for c in sorted(glob.glob(f"{cdir}/collapse_epoch_???.pth")):
        p = c.replace(".pth", "_prev.pth")
        if not os.path.exists(p):
            continue
        sc, sp_ = ld(c), ld(p)
        if sp_ is None:
            continue
        pairs.append((c, p, sc, sp_))

    def load(st_w, st_b=None):
        d = dict(st_w["discriminator"])
        if st_b is not None:
            d.update({k: v for k, v in st_b["discriminator"].items() if "running" in k or "num_batches" in k})
        net.discriminator.load_state_dict(d)
        net.pre_projection.load_state_dict(st_w["pre_projection"])
        net.pre_projection.eval(); net.discriminator.eval()

    allp = []
    for c, p, sc, sp_ in pairs:
        load(sp_); a_prev = img_auroc(net, F_te, anom)
        load(sc); a_col = img_auroc(net, F_te, anom)
        allp.append({"ckpt": os.path.basename(c), "prev_iauroc": a_prev, "collapse_iauroc": a_col, "drop": a_prev - a_col})
    k = int(np.argmax([x["drop"] for x in allp]))
    c, p, sc, sp_ = pairs[k]
    out = {"all_pairs": allp, "chosen": allp[k]}
    combos = {"prev_w+prev_bn": (sp_, None), "col_w+col_bn": (sc, None),
              "col_w+prev_bn": (sc, sp_), "prev_w+col_bn": (sp_, sc)}
    out["combos_iauroc"] = {}
    for n, (w, b) in combos.items():
        load(w, b); out["combos_iauroc"][n] = img_auroc(net, F_te, anom)
    rel = {}
    for mod, key in (("pre_projection", None), ("discriminator", None)):
        for kk, v in sp_[mod].items():
            if "num_batches" in kk:
                continue
            rel[f"{mod}.{kk}"] = f((sc[mod][kk].double() - v.double()).norm() / v.double().norm())
    out["rel_weight_change"] = rel
    out["no_optimizer_state"] = {"checkpoint_keys": list(sc.keys()),
                                 "note": "checkpoints hold only discriminator + pre_projection state_dict; Adam exp_avg_sq not available"}
    # band energies of grad D, own eigenbasis of each checkpoint's Cov(q)
    out["grad_band_frac"] = {"bands": BNAME}
    for n, st in (("prev", sp_), ("collapse", sc)):
        load(st)
        _, V = cov_eig(adapt(net, F_tr))
        Qte = adapt(net, F_te)
        Sx = adapt(net, F_tr[pool[:2000]]) + torch.randn(2000, 1536, device=dev, generator=G) * SIG
        out["grad_band_frac"][n] = {"normal_test": band_frac(grad_D(net, Qte[gi]), V),
                                    "defect": band_frac(grad_D(net, Qte[di]), V),
                                    "synthetic": band_frac(grad_D(net, Sx), V),
                                    "median_grad_norm_normal": f(grad_D(net, Qte[gi]).norm(dim=1).median())}
    return out


# ------------------------------------------------------------------ summary
def summary(classes):
    R = {c: json.load(open(f"{OUT}/{c}.json")) for c in classes}
    L = ["# E0 summary (last.pth, seed 0)\n"]
    r3 = lambda x: "[" + ", ".join(f"{v:.3g}" for v in x) + "]"

    def tab(title, header, rowf):
        L.append(f"\n## {title}\n\n| class | " + " | ".join(header) + " |\n|" + "---|" * (len(header) + 1))
        for c in classes:
            L.append(f"| {c} | " + " | ".join(str(v) for v in rowf(R[c])) + " |")
    for key in ("adapter_q", "backbone_feats"):
        tab(f"M1 {key}", ["PR", "k90", "k99", "#eig<sigma2", "l16", "l64", "l256", "l1024"],
            lambda r, key=key: [f"{r['M1'][key]['participation_ratio']:.2f}", r['M1'][key]['k90'], r['M1'][key]['k99'],
                                r['M1'][key]['n_below_sigma2']] + [f"{r['M1'][key][f'eig_at_{i}']:.3g}" for i in (16, 64, 256, 1024)])
    L.append(f"\n## M2 band energy (bands {BNAME})\n")
    for k in ("frac_isotropic_noise", "frac_defect_delta", "frac_normal_test_delta", "frac_grad_normal_test",
              "frac_grad_defect", "frac_grad_synthetic", "noise_var_over_mean_lambda"):
        tab(f"M2 {k}", ["bands"], lambda r, k=k: [r3(r["M2"][k])])
    tab("M3 s=-D mean+-std", ["k99", "q", "q+eps", "q+P_head eps", "q+P_tail eps", "normal test", "defect test"],
        lambda r: [r["M3"]["k99"]] + [f"{r['M3'][k]['mean']:.3f}+-{r['M3'][k]['std']:.3f}" for k in ("q", "q+eps", "q+P_head eps", "q+P_tail eps")]
        + [f"{r['M3']['normal_test_mean_s']:.3f}", f"{r['M3']['defect_test_mean_s']:.3f}"])
    L.append("\n## M4 mean s at t=0.3 / 0.59 / 1.0 / 2.0\n")
    for d in ("isotropic", "top64", "tail257-1536", "defect_delta"):
        tab(f"M4 {d}", ["0.3", "0.59", "1.0", "2.0"], lambda r, d=d: [f"{r['M4']['at_t'][d][t]:.3f}" for t in ("0.3", "0.59", "1.0", "2.0")])
    tab("M5", ["rho_all", "rho_defect", "rho_normal", "|grad| normal", "|grad| defect", "|grad| synth", "nn synth", "nn normal", "nn defect"],
        lambda r: [f"{r['M5'][k]:.3f}" for k in ("spearman_all", "spearman_defect", "spearman_normal")]
        + [f"{r['M5']['median_grad_norm'][k]:.3g}" for k in ("normal", "defect", "synthetic")]
        + [f"{r['M5'][k]:.3f}" for k in ("synthetic_mean_nn_dist", "normal_mean_nn_dist", "defect_mean_nn_dist")])
    if "screw" in R and "M6" in R["screw"]:
        m = R["screw"]["M6"]
        L.append(f"\n## M6 screw\n\nchosen: {m['chosen']}\n\ncombos I-AUROC: {m['combos_iauroc']}\n\nrel weight change: {json.dumps({k: round(v, 4) for k, v in m['rel_weight_change'].items()})}\n")
        for n in ("prev", "collapse"):
            L.append(f"- grad band frac {n}: {json.dumps({k: (r3(v) if isinstance(v, list) else v) for k, v in m['grad_band_frac'][n].items()})}")
        L.append(f"\n{m['no_optimizer_state']}")
    L.append("\nwall_s: " + ", ".join(f"{c}={R[c]['wall_s']:.0f}" for c in classes))
    open(f"{OUT}/summary.md", "w").write("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", nargs="+", default=["screw", "grid", "cable", "bottle"])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    T = time.time()
    for c in a.classes:
        print(c, flush=True)
        r = run_class(c, c == "screw")
        print(c, "done", f"{r['wall_s']:.0f}s", flush=True)
        torch.cuda.empty_cache()
    summary(a.classes)
    print("total", time.time() - T)
