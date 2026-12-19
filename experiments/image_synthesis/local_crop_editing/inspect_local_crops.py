import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from synthesis_utils import DATASET_ROOT, get_simplenet_env, grid, is_mag


@torch.no_grad()
def inspect_class(cls: str, out_dir: Path, min_high_frac: float = 0.375, min_kept: int = 100):
    if (out_dir / "kept.json").exists() and (out_dir / "inspect_summary.json").exists():
        print(f"INSPECT_SKIP cls={cls} kept.json already exists", flush=True)
        return

    t0 = time.monotonic()
    sources = json.loads((out_dir / "sources.json").read_text())
    kept_raw = json.loads((out_dir / "kept_raw.json").read_text())
    main_dir = out_dir / "main"
    dataset_root = DATASET_ROOT / cls / "train/good"

    if len(kept_raw) == 0:
        raise RuntimeError(f"kept_raw.json is empty for {cls}")

    env = get_simplenet_env()
    dev = env["dev"]
    tf = env["tf"]
    net = env["make_model"](seed=0)
    print(f"INSPECT_WRN50_LOADED cls={cls} n={len(kept_raw)} sec={time.monotonic() - t0:.2f}", flush=True)

    # Cache resized X images by src_i
    x_cache: dict[int, Image.Image] = {}

    kept_out = []
    cos_vals = []
    p36_vals = []
    n_pink_max = 0.0
    d_pink_max = 0.0
    n_high = 0
    by_size: dict[int, dict[str, int]] = {}
    by_type: dict[int, dict[str, int]] = {}

    for rec in kept_raw:
        src_i = int(rec["i"])
        if src_i not in x_cache:
            x_cache[src_i] = (
                Image.open(dataset_root / sources[src_i]["file"])
                .convert("RGB")
                .resize((512, 512), Image.Resampling.LANCZOS)
            )
        x_im = x_cache[src_i]
        n_im = Image.open(main_dir / f"{rec['key']}N.png").convert("RGB")
        d_im = Image.open(main_dir / f"{rec['key']}D.png").convert("RGB")
        assert x_im.size == n_im.size == d_im.size == (512, 512)

        l, t, u, v = rec["box"]
        m = np.zeros((512, 512), dtype=bool)
        m[t:v, l:u] = True

        x_arr = np.asarray(x_im, dtype=np.float64)
        n_arr = np.asarray(n_im, dtype=np.float64)
        d_arr = np.asarray(d_im, dtype=np.float64)

        # Independently re-verify gate.py criteria from saved PNGs
        orig_mag = is_mag(x_arr[m])
        n_pink = float((is_mag(n_arr[m]) & ~orig_mag).mean())
        d_pink = float((is_mag(d_arr[m]) & ~orig_mag).mean())
        assert n_pink <= 0.01 and d_pink <= 0.01, f"Pink gate violated on {cls}:{rec['key']} N={n_pink} D={d_pink}"
        n_pink_max = max(n_pink_max, n_pink)
        d_pink_max = max(d_pink_max, d_pink)

        delta = np.minimum(np.abs(d_arr - x_arr).mean(axis=2), np.abs(d_arr - n_arr).mean(axis=2))
        cov = grid(m)
        h = grid(delta * m)
        g = (cov >= 0.25) & (h >= max(8.0, 0.4 * float(h.max())))
        idx36 = np.flatnonzero(g).tolist()
        assert len(idx36) >= 1, f"Empty patch36 on {cls}:{rec['key']}"
        assert idx36 == rec["mask"]["idx"], f"patch36 mismatch on {cls}:{rec['key']}"
        p36_vals.append(len(idx36))

        # Exact cos_min over ov_idx (cov >= 0.25)
        ov_idx = np.flatnonzero(cov >= 0.25)
        if len(ov_idx) == 0:
            cos_min = None
            is_high = False
        else:
            tens = torch.stack([tf(x_im), tf(n_im)]).to(dev)
            feats = net._embed(tens, evaluation=False)[0].reshape(2, 1296, 1536)
            ov_t = torch.tensor(ov_idx, dtype=torch.long, device=dev)
            cos = F.cosine_similarity(feats[0, ov_t], feats[1, ov_t], dim=-1)
            cos_min = float(cos.min().item())
            is_high = bool(cos_min >= 0.98)
            cos_vals.append(cos_min)

        if is_high:
            n_high += 1

        w = int(rec["w"])
        typ = int(rec["typ"])
        by_size.setdefault(w, {"total": 0, "high": 0})
        by_size[w]["total"] += 1
        by_size[w]["high"] += int(is_high)
        by_type.setdefault(typ, {"total": 0, "high": 0})
        by_type[typ]["total"] += 1
        by_type[typ]["high"] += int(is_high)

        out_rec = dict(rec)
        out_rec["cos_min"] = round(cos_min, 6) if cos_min is not None else None
        out_rec["is_high"] = is_high
        out_rec["n_pink_verified"] = round(n_pink, 6)
        out_rec["d_pink_verified"] = round(d_pink, 6)
        kept_out.append(out_rec)

    n_kept = len(kept_out)
    high_frac = n_high / n_kept
    summary = {
        "cls": cls,
        "n_kept": n_kept,
        "n_high": n_high,
        "n_low": n_kept - n_high,
        "high_frac": round(high_frac, 4),
        "min_high_frac_required": min_high_frac,
        "high_frac_ok": bool(high_frac >= min_high_frac),
        "min_kept_required": min_kept,
        "kept_count_ok": bool(n_kept >= min_kept),
        "cos_min_mean": round(float(np.mean(cos_vals)), 6) if cos_vals else None,
        "cos_min_min": round(float(np.min(cos_vals)), 6) if cos_vals else None,
        "cos_min_p05": round(float(np.quantile(cos_vals, 0.05)), 6) if cos_vals else None,
        "n_patch36_mean": round(float(np.mean(p36_vals)), 3),
        "n_patch36_min": int(np.min(p36_vals)),
        "n_pink_max": round(n_pink_max, 6),
        "d_pink_max": round(d_pink_max, 6),
        "by_size": {str(k): by_size[k] for k in sorted(by_size)},
        "by_type": {str(k): by_type[k] for k in sorted(by_type)},
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    (out_dir / "inspect_summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"INSPECT_DONE cls={cls} kept={n_kept} high={n_high} ({high_frac*100:.1f}%) "
        f"cos_mean={summary['cos_min_mean']} cos_min={summary['cos_min_min']} "
        f"p36_mean={summary['n_patch36_mean']} pink_max={max(n_pink_max, d_pink_max):.4f} "
        f"wall={summary['wall_seconds']:.1f}s",
        flush=True,
    )

    if n_kept < min_kept:
        raise RuntimeError(f"QUALITY_GATE_FAIL cls={cls}: n_kept={n_kept} < min_kept={min_kept}")
    if high_frac < min_high_frac:
        raise RuntimeError(f"QUALITY_GATE_FAIL cls={cls}: high_frac={high_frac:.4f} < {min_high_frac}")

    (out_dir / "kept.json").write_text(json.dumps(kept_out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-high-frac", type=float, default=0.375)
    ap.add_argument("--min-kept", type=int, default=100)
    args = ap.parse_args()
    inspect_class(args.cls, Path(args.out), min_high_frac=args.min_high_frac, min_kept=args.min_kept)
