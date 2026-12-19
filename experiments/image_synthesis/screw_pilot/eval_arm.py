import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path.home() / "Projects/SimpleNet_B_1215"))
sys.path.insert(0, str(Path.home() / "Projects/SimpleNet_NeonAuto_1215/cd_direct"))
from datasets.mvtec import DatasetSplit, MVTecDataset
from build_bank import DEV, make_model


@torch.no_grad()
def evaluate(arm: str):
    assert arm in ("E2_BCE", "F2_GD")
    root = Path.home() / "Projects/SimpleNet_NeonAuto_1215/ef_cycle"
    arm_dir = root / arm
    net = make_model()
    net.pre_projection.eval()
    net.discriminator.eval()

    test = MVTecDataset(
        str(Path.home() / "datasets/MVTec_ad"),
        classname="screw",
        resize=329,
        imagesize=288,
        split=DatasetSplit.TEST,
    )
    data = torch.utils.data.DataLoader(test, batch_size=4, shuffle=False, num_workers=1)
    bank, labels, masks = [], [], []
    for batch in data:
        x = batch["image"].to(DEV)
        labels.extend(batch["is_anomaly"].numpy().tolist())
        masks.extend(batch["mask"].numpy().tolist())
        f, sh = net._embed(x, evaluation=True)
        assert tuple(sh[0]) == (36, 36)
        bank.append((f, len(x)))

    for ep in range(21, 41):
        proj, disc = torch.load(arm_dir / f"{ep}.pt", map_location=DEV, weights_only=True)
        net.pre_projection.load_state_dict(proj)
        net.discriminator.load_state_dict(disc)
        scores, seg = [], []
        start = time.monotonic()
        for o, b in bank:
            logits = -net.discriminator(net.pre_projection(o)).cpu().numpy()
            scores.extend(net.patch_maker.score(logits.reshape(b, 1296, 1)))
            maps, _ = net.anomaly_segmentor.convert_to_segmentation(
                logits.reshape(b, 36, 36), torch.zeros((b, 36, 36, 1), device=DEV)
            )
            seg.extend(maps)
        vals = net._evaluate(data, scores, seg, None, labels, masks)
        row = dict(
            arm=arm,
            epoch=ep,
            seconds=round(time.monotonic() - start, 3),
            **dict(zip(("i_auroc", "pixel_auroc", "pixel_ap", "pro"), map(float, vals))),
        )
        with open(arm_dir / "metrics.jsonl", "a") as f:
            print(json.dumps(row, allow_nan=False), file=f)
        print(
            f"EVAL {arm} ep={ep:02d} sec={row['seconds']:.2f} pap={row['pixel_ap']*100:.2f} i_auc={row['i_auroc']*100:.2f} pro={row['pro']*100:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    evaluate(sys.argv[1])
