import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_propagation


def extract_eligible_all():
    bauto = Path.home() / "Projects/SimpleNet_Bauto_1215"
    out_dir = Path.home() / "Projects/SimpleNet_NeonAuto_1215"
    out_dir.mkdir(parents=True, exist_ok=True)

    sources = json.loads((bauto / "sources.json").read_text())
    kept_bauto = json.loads((bauto / "kept.json").read_text())
    bauto_used_idx = set(r["i"] for r in kept_bauto)
    audit_keys = set(json.loads((bauto / "audit_keys.json").read_text()))
    bauto_audit_idx = set(r["i"] for r in kept_bauto if r["key"] in audit_keys)

    dataset_root = Path.home() / "datasets/MVTec_ad/screw/train/good"
    eligible = []
    for i, r in enumerate(sources):
        p = dataset_root / r["file"]
        assert hashlib.sha256(p.read_bytes()).hexdigest() == r["sha"]
        img = Image.open(p).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        a = np.asarray(img, float)
        border = np.zeros(a.shape[:2], bool)
        border[[0, -1]] = True
        border[:, [0, -1]] = True
        d = np.rint(np.linalg.norm(a - np.median(a[border], axis=0), axis=2) / np.sqrt(3)).astype(int)
        hist = np.bincount(d.ravel(), minlength=256) / d.size
        p_cdf = hist.cumsum()
        m_cdf = (hist * np.arange(256)).cumsum()
        opts = []
        if np.count_nonzero(hist) >= 2:
            cut = int(np.argmax((m_cdf[-1] * p_cdf - m_cdf) ** 2 / np.maximum(p_cdf * (1 - p_cdf), 1e-12)))
            bg = d <= cut
            if bg[border].mean() > 0.5:
                fg = ~binary_propagation(border & bg, mask=bg)
                for w in (32, 48, 64):
                    for l in range(16, 512 - w, 16):
                        for t in range(16, 512 - w, 16):
                            if fg[t - 2 : t + w + 2, l - 2 : l + w + 2].all():
                                opts.append([32 * (t // 16) + l // 16, l, t, w])
        eligible.append(opts)

    (out_dir / "eligible_all.json").write_text(json.dumps(eligible))

    def has_w(idx, w):
        return any(v[3] == w for v in eligible[idx])

    disjoint_200 = [i for i in range(len(sources)) if i not in bauto_used_idx]
    disjoint_200_all3 = [i for i in disjoint_200 if all(has_w(i, w) for w in (32, 48, 64))]
    all_320_by_w = {w: sum(1 for i in range(len(sources)) if has_w(i, w)) for w in (32, 48, 64)}
    disjoint_by_w = {w: sum(1 for i in disjoint_200 if has_w(i, w)) for w in (32, 48, 64)}
    print(json.dumps({
        "total_sources": len(sources),
        "bauto_kept_sources": len(bauto_used_idx),
        "bauto_audit_sources": len(bauto_audit_idx),
        "disjoint_from_bauto200": len(disjoint_200),
        "disjoint_from_bauto200_has_all3_sizes": len(disjoint_200_all3),
        "all_320_eligible_by_w": all_320_by_w,
        "disjoint_eligible_by_w": disjoint_by_w,
        "first_30_disjoint_all3": disjoint_200_all3[:30],
    }, indent=2))


if __name__ == "__main__":
    extract_eligible_all()
