"""K288: backbone-kNN / adapter-kNN / discriminator on one patch grid at 288 (evaluate.stage_analysis, GDr288 last.pth). No training."""
import json, os, sys
HOME = os.path.expanduser("~/Projects/SimpleNet_final_20261209"); sys.path.insert(0, HOME)
from types import SimpleNamespace
import torch
import evaluate as E

dev = torch.device("cuda"); OUT = "results/knn288.json"
R = HOME + "/results/MVTecAD_Results/simplenet_mvtec_srs/GDr288_{c}/models/0/mvtec_{c}/"
args = SimpleNamespace(resize=329, imagesize=288, seed=0, dataset="mvtec", data=os.path.expanduser("~/datasets/MVTec_ad"),
                       batch_size=8, workers=2, bank_per_image=64, bench=False)
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
for c in "bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper".split():
    if c in res:
        continue
    _, te, trl, tel = E.build_data(args, c)
    net = E.build_net(dev, 288); E.load_ckpt(net, R.format(c=c) + "last.pth")
    r = E.stage_analysis(net, trl, tel, te, args)
    ref = json.load(open(R.format(c=c) + "training_stats.json"))["history"][-1]["pixel_ap"]
    got = r["overall"]["dsc_smooth"]["pixel_ap"]
    r["train_log_ap"] = ref
    assert abs(got - ref) < 1e-3, (c, got, ref)
    res[c] = r; json.dump(res, open(OUT, "w"))
    print(c, {k: round(100 * v["pixel_ap"], 2) for k, v in r["overall"].items() if k.endswith("smooth")}, flush=True)
    del net; torch.cuda.empty_cache()
for s in E.SOURCES:
    print(s, {m: round(100 * sum(v["overall"][s + "_smooth"][m] for v in res.values()) / len(res), 2) for m in ("i_auroc", "p_auroc", "pixel_ap")})
